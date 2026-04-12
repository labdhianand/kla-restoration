#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ACTIVE_KERNEL_STATUSES = {"queued", "pending", "preparing", "running"}
SUCCESS_KERNEL_STATUSES = {"complete", "completed", "success", "succeeded"}


def find_auth_source() -> str | None:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "KAGGLE_API_TOKEN"
    for candidate in (
        Path("~/.kaggle/access_token").expanduser(),
        Path("~/.kaggle/access_token.txt").expanduser(),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def run_kaggle(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["kaggle", *args],
        text=True,
        capture_output=True,
    )
    if check and completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.strip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.strip(), file=sys.stderr)
        raise subprocess.CalledProcessError(completed.returncode, completed.args, completed.stdout, completed.stderr)
    return completed


def read_kernel_ref(kernel_dir: Path) -> str:
    metadata_path = kernel_dir / "kernel-metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    kernel_ref = metadata.get("id")
    if not kernel_ref or "INSERT_KERNEL_SLUG_HERE" in kernel_ref:
        raise ValueError(f'Invalid kernel id in "{metadata_path}"')
    return str(kernel_ref)


def parse_push_output(stdout: str) -> tuple[int, str | None]:
    version_match = re.search(r"Kernel version\s+(\d+)\s+successfully pushed", stdout, flags=re.IGNORECASE)
    url_match = re.search(r"(https://www\.kaggle\.com/\S+)", stdout)
    if version_match is None:
        raise RuntimeError(f"Could not parse kernel version from output:\n{stdout}")
    return int(version_match.group(1)), url_match.group(1) if url_match else None


def parse_status_output(stdout: str) -> tuple[str, str]:
    status_match = re.search(r'has status\s+"([^"]+)"', stdout, flags=re.IGNORECASE)
    failure_match = re.search(r'Failure message:\s+"([^"]+)"', stdout, flags=re.IGNORECASE)
    if status_match is None:
        raise RuntimeError(f"Could not parse kernel status from output:\n{stdout}")
    return status_match.group(1).strip().lower(), failure_match.group(1).strip() if failure_match else ""


def wait_for_kernel(kernel_ref: str, poll_seconds: int, timeout_seconds: int | None) -> tuple[str, str]:
    deadline = None if timeout_seconds is None else time.time() + timeout_seconds

    while True:
        completed = run_kaggle(["kernels", "status", kernel_ref], check=True)
        status, failure_message = parse_status_output(completed.stdout)
        print(f"{kernel_ref}: {status}")

        if status not in ACTIVE_KERNEL_STATUSES:
            return status, failure_message

        if deadline is not None and time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for kernel {kernel_ref} to finish")

        time.sleep(poll_seconds)


def push_kernel(kernel_dir: Path, accelerator: str | None, timeout: str | None) -> tuple[str, int, str | None]:
    kernel_ref = read_kernel_ref(kernel_dir)
    args = ["kernels", "push", "-p", str(kernel_dir)]
    if timeout:
        args.extend(["-t", str(timeout)])
    if accelerator:
        args.extend(["--accelerator", accelerator])

    completed = run_kaggle(args, check=True)
    if completed.stdout:
        print(completed.stdout.strip())
    if completed.stderr:
        print(completed.stderr.strip(), file=sys.stderr)

    version, url = parse_push_output(completed.stdout)
    return kernel_ref, version, url


def command_auth_check(_: argparse.Namespace) -> int:
    auth_source = find_auth_source()
    if auth_source is None:
        print("No Kaggle auth configured.")
        print('Set "KAGGLE_API_TOKEN" in your shell or save it to "~/.kaggle/access_token".')
        return 1

    temp_dir = Path(tempfile.mkdtemp(prefix="kaggle-auth-check-"))
    try:
        run_kaggle(["kernels", "init", "-p", str(temp_dir)], check=True)
        metadata_path = temp_dir / "kernel-metadata.json"
        with metadata_path.open() as handle:
            metadata = json.load(handle)
        username = str(metadata["id"]).split("/", 1)[0]
        print(f"Authenticated as {username} using {auth_source}")
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def command_push(args: argparse.Namespace) -> int:
    kernel_ref, version, _ = push_kernel(
        kernel_dir=Path(args.kernel_dir).resolve(),
        accelerator=args.accelerator,
        timeout=args.timeout,
    )
    if args.wait:
        status, failure_message = wait_for_kernel(kernel_ref, args.poll_seconds, args.wait_timeout)
        if status not in SUCCESS_KERNEL_STATUSES:
            print(f"Kernel did not finish successfully: {status}")
            if failure_message:
                print(f"Failure message: {failure_message}")
            return 1
        print(f"{kernel_ref} version {version} finished successfully")
    return 0


def command_wait(args: argparse.Namespace) -> int:
    status, failure_message = wait_for_kernel(args.kernel, args.poll_seconds, args.wait_timeout)
    if status not in SUCCESS_KERNEL_STATUSES:
        print(f"Kernel did not finish successfully: {status}")
        if failure_message:
            print(f"Failure message: {failure_message}")
        return 1
    print(f"{args.kernel} finished successfully")
    return 0


def command_submit_code(args: argparse.Namespace) -> int:
    if args.kernel_dir:
        kernel_ref, version, _ = push_kernel(
            kernel_dir=Path(args.kernel_dir).resolve(),
            accelerator=args.accelerator,
            timeout=args.timeout,
        )
    else:
        if not args.kernel or args.version is None:
            raise ValueError("Either --kernel-dir or both --kernel and --version are required")
        kernel_ref = args.kernel
        version = int(args.version)

    if not args.no_wait:
        status, failure_message = wait_for_kernel(kernel_ref, args.poll_seconds, args.wait_timeout)
        if status not in SUCCESS_KERNEL_STATUSES:
            print(f"Kernel did not finish successfully: {status}")
            if failure_message:
                print(f"Failure message: {failure_message}")
            return 1

    submit_args = [
        "competitions",
        "submit",
        args.competition,
        "-k",
        kernel_ref,
        "-v",
        str(version),
        "-f",
        args.output_file,
        "-m",
        args.message,
    ]
    completed = run_kaggle(submit_args, check=True)
    if completed.stdout:
        print(completed.stdout.strip())
    if completed.stderr:
        print(completed.stderr.strip(), file=sys.stderr)
    return 0


def command_submissions(args: argparse.Namespace) -> int:
    submit_args = [
        "competitions",
        "submissions",
        args.competition,
        "--page-size",
        str(args.page_size),
    ]
    if args.page_token:
        submit_args.extend(["--page-token", args.page_token])
    completed = run_kaggle(submit_args, check=True)
    if completed.stdout:
        print(completed.stdout.strip())
    if completed.stderr:
        print(completed.stderr.strip(), file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project-local helper for Kaggle code competition notebook submission workflows."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    auth_check = subparsers.add_parser("auth-check", help="Validate that Kaggle auth is configured")
    auth_check.set_defaults(func=command_auth_check)

    push = subparsers.add_parser("push", help="Push a kernel directory to Kaggle")
    push.add_argument("--kernel-dir", required=True, help="Folder containing kernel-metadata.json and notebook code")
    push.add_argument("--accelerator", help="Optional Kaggle machine shape override, e.g. nvidiaTeslaT4")
    push.add_argument("--timeout", help="Optional kernel timeout in seconds")
    push.add_argument("--wait", action="store_true", help="Wait for the pushed kernel run to finish")
    push.add_argument("--poll-seconds", type=int, default=30, help="Polling interval while waiting")
    push.add_argument("--wait-timeout", type=int, help="Maximum seconds to wait for completion")
    push.set_defaults(func=command_push)

    wait = subparsers.add_parser("wait", help="Wait for an existing kernel run to finish")
    wait.add_argument("--kernel", required=True, help="Kernel ref in the form <owner>/<slug>")
    wait.add_argument("--poll-seconds", type=int, default=30, help="Polling interval while waiting")
    wait.add_argument("--wait-timeout", type=int, help="Maximum seconds to wait for completion")
    wait.set_defaults(func=command_wait)

    submit = subparsers.add_parser(
        "submit-code",
        help="Submit a code competition result from a pushed kernel version",
    )
    kernel_group = submit.add_mutually_exclusive_group(required=True)
    kernel_group.add_argument("--kernel-dir", help="Push this kernel directory before submitting")
    kernel_group.add_argument("--kernel", help="Existing kernel ref in the form <owner>/<slug>")
    submit.add_argument("--version", type=int, help="Existing kernel version to submit when --kernel is used")
    submit.add_argument("--competition", required=True, help="Competition slug")
    submit.add_argument("--output-file", required=True, help="Kernel output file name to submit, e.g. submission.csv")
    submit.add_argument("--message", required=True, help="Submission message")
    submit.add_argument("--accelerator", help="Optional Kaggle machine shape override when pushing")
    submit.add_argument("--timeout", help="Optional kernel timeout in seconds when pushing")
    submit.add_argument("--no-wait", action="store_true", help="Do not wait for kernel completion before submitting")
    submit.add_argument("--poll-seconds", type=int, default=30, help="Polling interval while waiting")
    submit.add_argument("--wait-timeout", type=int, help="Maximum seconds to wait for completion")
    submit.set_defaults(func=command_submit_code)

    submissions = subparsers.add_parser("submissions", help="Show recent competition submissions")
    submissions.add_argument("--competition", required=True, help="Competition slug")
    submissions.add_argument("--page-size", type=int, default=20, help="Number of submissions to show")
    submissions.add_argument("--page-token", help="Optional Kaggle page token for pagination")
    submissions.set_defaults(func=command_submissions)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)

#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${HOME}/.kaggle"
chmod 700 "${HOME}/.kaggle"

if [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
  token="${KAGGLE_API_TOKEN}"
else
  read -rsp "Kaggle API token: " token
  echo
fi

if [[ -z "${token}" ]]; then
  echo "No token provided" >&2
  exit 1
fi

printf '%s\n' "${token}" > "${HOME}/.kaggle/access_token"
chmod 600 "${HOME}/.kaggle/access_token"

echo 'Saved token to ~/.kaggle/access_token'

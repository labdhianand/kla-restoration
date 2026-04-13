# Kaggle CLI Workflow

This project uses the installed Kaggle CLI and Kaggle Python client directly. No MCP server is required.

## Auth

Do not commit secrets into the repo.

Use either of these:

```bash
export KAGGLE_API_TOKEN=...
```

or:

```bash
./scripts/install_kaggle_token.sh
```

Then verify:

```bash
python scripts/kaggle_code_competition.py auth-check
```

## Notebook Folder

Put your Kaggle notebook files in a folder that contains:

- `kernel-metadata.json`
- the notebook referenced by `code_file`

Start from `kaggle/kernel-metadata.example.json`.

## Push Notebook

```bash
python scripts/kaggle_code_competition.py push \
  --kernel-dir kaggle/notebook \
  --wait
```

## Submit To Code Competition

This pushes the notebook, waits for the run to complete, then submits the named output file:

```bash
python scripts/kaggle_code_competition.py submit-code \
  --competition kla-ai-hack-x-iit-h-2026 \
  --kernel-dir kaggle/notebook \
  --output-file submission.csv \
  --message "baseline submission"
```

You can also submit an existing notebook version directly:

```bash
python scripts/kaggle_code_competition.py submit-code \
  --competition kla-ai-hack-x-iit-h-2026 \
  --kernel <owner>/<kernel-slug> \
  --version 3 \
  --output-file submission.csv \
  --message "resubmit version 3"
```

## Check Recent Submissions

```bash
python scripts/kaggle_code_competition.py submissions \
  --competition kla-ai-hack-x-iit-h-2026
```

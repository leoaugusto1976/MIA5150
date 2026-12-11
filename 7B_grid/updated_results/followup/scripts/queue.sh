#!/bin/zsh
# Runs every follow-up experiment one after another (one model on the GPU at a time).
# Safe to stop and restart: each run skips the prompts already in its results file.
cd "$(dirname "$0")"
PY=../.venv/bin/python
export TOKENIZERS_PARALLELISM=false
for exp in core7b metatool3b renamed3b metatool7b repro3b extra7b; do
  echo "===== $(date '+%F %T') start $exp"
  $PY run.py $exp 2>&1 | grep --line-buffered -v -E 'Loading weights|Fetching|Redirects are|semaphore|warnings.warn'
  echo "===== $(date '+%F %T') end $exp (exit ${pipestatus[1]})"
done
echo "===== ALL DONE $(date '+%F %T')"

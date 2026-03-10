#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COUNT="${1:-}"
CODEX_BIN="${CODEX_BIN:-codex}"
PROMPT="Read program.md and follow it exactly. Improve score by making one code revision, run exactly one scored iteration through ./scripts/run_one.sh, update state/, and then stop."
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

run_once() {
  UV_CACHE_DIR="$UV_CACHE_DIR" "$CODEX_BIN" exec \
    --cd "$ROOT_DIR" \
    --dangerously-bypass-approvals-and-sandbox \
    --skip-git-repo-check \
    "$PROMPT"
}

if ! command -v "$CODEX_BIN" >/dev/null 2>&1; then
  echo "codex CLI not found: $CODEX_BIN" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required but was not found in PATH" >&2
  exit 1
fi

if [[ -n "$COUNT" ]]; then
  for ((i = 1; i <= COUNT; i++)); do
    echo "Starting Codex experiment $i/$COUNT"
    run_once
  done
else
  i=1
  while true; do
    echo "Starting Codex experiment $i"
    run_once
    ((i += 1))
  done
fi

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COUNT="${1:-}"
CODEX_BIN="${CODEX_BIN:-codex}"
PROMPT="Read program.md and follow it exactly. Perform exactly one experiment, update state/, and then stop."

run_once() {
  "$CODEX_BIN" exec \
    --cd "$ROOT_DIR" \
    --full-auto \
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

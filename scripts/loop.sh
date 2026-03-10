#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COUNT="${1:-}"
CODEX_BIN="${CODEX_BIN:-codex}"
PROMPT="Read program.md and follow it exactly. Improve score by making one code revision, run exactly one scored iteration through ./scripts/run_one.sh, update state/, and then stop."
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
LOG_DIR="$ROOT_DIR/state/logs"

mkdir -p "$LOG_DIR"

read_next_experiment_id() {
  python3 - <<'PY'
import json
from pathlib import Path

path = Path("state/current_plan.json")
if not path.exists():
    print("")
    raise SystemExit(0)

payload = json.loads(path.read_text())
print(payload.get("next_experiment_id", ""))
PY
}

build_log_path() {
  local expected_id="$1"
  local timestamp
  timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
  if [[ -n "$expected_id" ]]; then
    echo "$LOG_DIR/experiment_${expected_id}_${timestamp}.log"
  else
    echo "$LOG_DIR/experiment_unknown_${timestamp}.log"
  fi
}

print_run_summary() {
  local run_label="$1"
  local expected_id="$2"
  local log_path="$3"
  local exit_code="$4"

  python3 - "$run_label" "$expected_id" "$log_path" "$exit_code" <<'PY'
import json
import sys
from pathlib import Path

run_label, expected_id, log_path, exit_code = sys.argv[1:]
last_result_path = Path("state/last_result.json")

print(run_label)
if not last_result_path.exists():
    print(f"Result: no state/last_result.json found")
    print(f"Codex exit: {exit_code}")
    print(f"Log: {log_path}")
    raise SystemExit(0)

payload = json.loads(last_result_path.read_text())
experiment_id = payload.get("experiment_id")
status = payload.get("status")
notes = payload.get("notes")
scoring_method = payload.get("scoring_method")
primary_metric_name = payload.get("primary_metric_name")
local_score = payload.get("local_score")
metrics = payload.get("metrics", {})
score_std = metrics.get(f"{primary_metric_name}_std")
comparison = payload.get("comparison", {})
delta_best = comparison.get("delta_vs_best_before_run")
git_decision = payload.get("git_decision") or payload.get("git", {}).get("kept")
kaggle_public = payload.get("kaggle_public_score")
kaggle = payload.get("kaggle", {})
gate_reason = kaggle.get("submission_gate_reason")

print(f"Experiment: {experiment_id} ({status})")
if expected_id and str(experiment_id) != expected_id:
    print(f"Expected id: {expected_id}")
if notes:
    print(f"Notes: {notes}")
if local_score is not None:
    if score_std is not None:
        print(f"Primary metric: {primary_metric_name}={local_score:.6f} (std={score_std:.6f}, {scoring_method})")
    else:
        print(f"Primary metric: {primary_metric_name}={local_score:.6f} ({scoring_method})")
if delta_best is not None:
    print(f"Delta vs best: {delta_best:+.6f}")
print(f"Decision: {git_decision}")
if kaggle_public is not None:
    print(f"Kaggle public: {kaggle_public}")
elif gate_reason:
    print(f"Kaggle: {gate_reason}")
print(f"Codex exit: {exit_code}")
print(f"Log: {log_path}")
PY
}

run_once() {
  local run_label="$1"
  local expected_id="$2"
  local log_path="$3"
  local exit_code

  set +e
  UV_CACHE_DIR="$UV_CACHE_DIR" "$CODEX_BIN" exec \
    --cd "$ROOT_DIR" \
    --dangerously-bypass-approvals-and-sandbox \
    --skip-git-repo-check \
    "$PROMPT" >"$log_path" 2>&1
  exit_code=$?
  set -e

  print_run_summary "$run_label" "$expected_id" "$log_path" "$exit_code"
  return "$exit_code"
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
    expected_id="$(cd "$ROOT_DIR" && read_next_experiment_id)"
    run_label="Starting Codex experiment $i/$COUNT"
    echo "$run_label"
    log_path="$(build_log_path "$expected_id")"
    run_once "$run_label" "$expected_id" "$log_path"
  done
else
  i=1
  while true; do
    expected_id="$(cd "$ROOT_DIR" && read_next_experiment_id)"
    run_label="Starting Codex experiment $i"
    echo "$run_label"
    log_path="$(build_log_path "$expected_id")"
    run_once "$run_label" "$expected_id" "$log_path"
    ((i += 1))
  done
fi

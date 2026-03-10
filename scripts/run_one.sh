#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NOTES="${*:-baseline logistic regression}"
EXPERIMENT_TIMEOUT_SECONDS="${EXPERIMENT_TIMEOUT_SECONDS:-900}"
PLAN_COMPETITION="$(
  python3 - <<'PY'
import json
from pathlib import Path

path = Path("state/current_plan.json")
if path.exists():
    with path.open() as handle:
        data = json.load(handle)
    print(data.get("kaggle", {}).get("competition", "") or "")
PY
)"
COMPETITION="${AUTOML_LOOP_KAGGLE_COMPETITION:-${KAGGLE_COMPETITION:-$PLAN_COMPETITION}}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

has_head_commit() {
  git rev-parse --verify HEAD >/dev/null 2>&1
}

has_tracked_changes() {
  ! git diff --quiet
}

bootstrap_repo_if_needed() {
  if has_head_commit; then
    return
  fi

  echo "Bootstrapping git history on main"
  git add -A .
  git commit -m "initial automl-loop scaffold"
}

stage_experiment_changes() {
  git add -A .
}

create_experiment_commit() {
  local temp_message="$1"
  stage_experiment_changes
  if git diff --cached --quiet; then
    git commit --allow-empty -m "$temp_message" >/dev/null
  else
    git commit -m "$temp_message" >/dev/null
  fi
}

build_checkpoint_message() {
  python3 - <<'PY'
import json
from pathlib import Path

path = Path("state/last_result.json")
if not path.exists():
    print("checkpoint current working tree")
    raise SystemExit(0)

payload = json.loads(path.read_text())
notes = payload.get("notes") or "checkpoint current working tree"
score = payload.get("local_score")
improved = payload.get("comparison", {}).get("improved_best")

if improved and score is not None:
    print(f"{notes} | roc_auc={score}")
else:
    print(f"checkpoint: {notes}")
PY
}

read_result_field() {
  local field_path="$1"
  python3 - "$field_path" <<'PY'
import json
import sys
from pathlib import Path

field_path = sys.argv[1].split(".")
payload = json.loads(Path("state/last_result.json").read_text())
value = payload
for key in field_path:
    if isinstance(value, dict):
        value = value.get(key)
    else:
        value = None
        break

if value is True:
    print("true")
elif value is False:
    print("false")
elif value is None:
    print("")
else:
    print(value)
PY
}

read_plan_field() {
  local field_path="$1"
  python3 - "$field_path" <<'PY'
import json
import sys
from pathlib import Path

field_path = sys.argv[1].split(".")
payload = json.loads(Path("state/current_plan.json").read_text())
value = payload
for key in field_path:
    if isinstance(value, dict):
        value = value.get(key)
    else:
        value = None
        break

if value is True:
    print("true")
elif value is False:
    print("false")
elif value is None:
    print("")
else:
    print(value)
PY
}

current_timestamp() {
  python3 - <<'PY'
from datetime import datetime, timezone

print(datetime.now(timezone.utc).isoformat(timespec="seconds"))
PY
}

update_git_decision_in_state() {
  local decision="$1"
  local kept_commit="$2"

  python3 - "$decision" "$kept_commit" <<'PY'
import json
import sys
from pathlib import Path

decision = sys.argv[1]
kept_commit = sys.argv[2] or None

def update_result(payload):
    payload["git_decision"] = decision
    git_info = payload.setdefault("git", {})
    git_info["kept_commit"] = kept_commit
    git_info["kept"] = decision == "keep"
    if decision == "keep":
        git_info["commit"] = kept_commit
        git_info["dirty"] = False
    return payload

last_result_path = Path("state/last_result.json")
history_path = Path("state/history.json")
plan_path = Path("state/current_plan.json")

if last_result_path.exists():
    payload = json.loads(last_result_path.read_text())
    last_result_path.write_text(json.dumps(update_result(payload), indent=2, sort_keys=True) + "\n")

if history_path.exists():
    history = json.loads(history_path.read_text())
    if history:
        history[-1] = update_result(history[-1])
        history_path.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n")

if plan_path.exists():
    plan = json.loads(plan_path.read_text())
    plan["last_git_decision"] = decision
    plan["last_kept_commit"] = kept_commit
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
PY
}

record_failed_run_in_state() {
  local expected_experiment_id="$1"
  local failure_status="$2"
  local failure_message="$3"
  local started_at="$4"
  local start_commit="$5"

  python3 - "$expected_experiment_id" "$failure_status" "$failure_message" "$started_at" "$start_commit" "$NOTES" "$EXPERIMENT_TIMEOUT_SECONDS" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

expected_experiment_id = int(sys.argv[1])
failure_status = sys.argv[2]
failure_message = sys.argv[3]
started_at = sys.argv[4]
start_commit = sys.argv[5]
notes = sys.argv[6]
timeout_seconds = int(sys.argv[7])

current_plan_path = Path("state/current_plan.json")
last_result_path = Path("state/last_result.json")
history_path = Path("state/history.json")

current_plan = json.loads(current_plan_path.read_text())
competition = current_plan.get("kaggle", {}).get("competition")
selection_method = current_plan.get("selection_method")
primary_metric_name = current_plan.get("primary_metric_name")
primary_metric_direction = current_plan.get("primary_metric_direction")

if last_result_path.exists():
    last_result = json.loads(last_result_path.read_text())
    if last_result.get("experiment_id") == expected_experiment_id:
        raise SystemExit(0)

error_payload = {"message": failure_message}
if failure_status == "timeout":
    error_payload["timeout_seconds"] = timeout_seconds

result = {
    "comparison": {
        "delta_vs_best_before_run": None,
        "delta_vs_last_run": None,
        "improved_best": False,
    },
    "error": error_payload,
    "experiment_id": expected_experiment_id,
    "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git": {
        "commit": start_commit,
        "dirty": False,
        "kept": False,
        "kept_commit": start_commit,
    },
    "git_decision": "discard",
    "kaggle": {
        "competition": competition,
        "submission_attempted": False,
        "submission_gate_reason": failure_status,
    },
    "kaggle_private_score": None,
    "kaggle_public_score": None,
    "local_score": None,
    "metrics": {},
    "notes": notes,
    "primary_metric_direction": primary_metric_direction,
    "primary_metric_name": primary_metric_name,
    "scoring_method": selection_method,
    "selection_method": selection_method,
    "started_at": started_at,
    "status": failure_status,
    "submission_id": None,
}

last_result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

history = []
if history_path.exists():
    history = json.loads(history_path.read_text())
history.append(result)
history_path.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n")

current_plan["last_experiment_id"] = expected_experiment_id
current_plan["last_status"] = failure_status
current_plan["last_scoring_method"] = selection_method
current_plan["next_experiment_id"] = expected_experiment_id + 1
current_plan_path.write_text(json.dumps(current_plan, indent=2, sort_keys=True) + "\n")
PY
}

checkpoint_dirty_tree_if_needed() {
  if ! has_tracked_changes; then
    return
  fi

  local checkpoint_message
  local checkpoint_commit

  checkpoint_message="$(build_checkpoint_message)"
  echo "Checkpointing dirty working tree"
  create_experiment_commit "$checkpoint_message"
  checkpoint_commit="$(git rev-parse --short HEAD)"
  update_git_decision_in_state "keep" "$checkpoint_commit"
  echo "Checkpoint commit: $checkpoint_commit"
}

sync_environment() {
  echo "Syncing environment"
  UV_CACHE_DIR="$UV_CACHE_DIR" uv sync --frozen >/dev/null
}

run_experiment_with_timeout() {
  python3 - "$EXPERIMENT_TIMEOUT_SECONDS" "$UV_CACHE_DIR" "$NOTES" <<'PY'
import os
import signal
import subprocess
import sys

timeout_seconds = int(sys.argv[1])
uv_cache_dir = sys.argv[2]
notes = sys.argv[3]

env = dict(os.environ)
env["UV_CACHE_DIR"] = uv_cache_dir

process = subprocess.Popen(
    ["uv", "run", "python", "experiment.py", "--notes", notes],
    env=env,
    preexec_fn=os.setsid,
)

try:
    raise SystemExit(process.wait(timeout=timeout_seconds))
except subprocess.TimeoutExpired:
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    raise SystemExit(124)
PY
}

if [[ -n "$COMPETITION" ]]; then
  echo "Kaggle competition: $COMPETITION"
else
  echo "Kaggle competition: <not configured>"
fi
echo "Experiment notes: $NOTES"
echo "Experiment timeout: ${EXPERIMENT_TIMEOUT_SECONDS}s"

bootstrap_repo_if_needed
checkpoint_dirty_tree_if_needed
sync_environment

EXPECTED_EXPERIMENT_ID="$(read_plan_field "next_experiment_id")"
RUN_STARTED_AT="$(current_timestamp)"
START_COMMIT="$(git rev-parse --short HEAD)"
TEMP_COMMIT_MESSAGE="experiment: $NOTES [running]"

echo "Starting from commit: $START_COMMIT"
create_experiment_commit "$TEMP_COMMIT_MESSAGE"
EXPERIMENT_COMMIT="$(git rev-parse --short HEAD)"
echo "Experiment commit: $EXPERIMENT_COMMIT"

set +e
run_experiment_with_timeout
RUN_EXIT_CODE=$?
set -e

if [[ $RUN_EXIT_CODE -ne 0 ]]; then
  if [[ $RUN_EXIT_CODE -eq 124 ]]; then
    echo "Experiment timed out after ${EXPERIMENT_TIMEOUT_SECONDS}s, resetting to $START_COMMIT"
    FAILURE_STATUS="timeout"
    FAILURE_MESSAGE="Experiment timed out after ${EXPERIMENT_TIMEOUT_SECONDS}s"
  else
    echo "Experiment crashed, resetting to $START_COMMIT"
    FAILURE_STATUS="crash"
    FAILURE_MESSAGE="Experiment process exited with code ${RUN_EXIT_CODE}"
  fi
  git reset --hard "$START_COMMIT" >/dev/null
  sync_environment
  if [[ -n "$EXPECTED_EXPERIMENT_ID" ]]; then
    record_failed_run_in_state "$EXPECTED_EXPERIMENT_ID" "$FAILURE_STATUS" "$FAILURE_MESSAGE" "$RUN_STARTED_AT" "$START_COMMIT"
  fi
  update_git_decision_in_state "discard" "$START_COMMIT"
  exit "$RUN_EXIT_CODE"
fi

IMPROVED_BEST="$(read_result_field "comparison.improved_best")"
LOCAL_SCORE="$(read_result_field "local_score")"

if [[ "$IMPROVED_BEST" == "true" ]]; then
  FINAL_MESSAGE="$NOTES | roc_auc=$LOCAL_SCORE"
  git commit --amend -m "$FINAL_MESSAGE" >/dev/null
  KEPT_COMMIT="$(git rev-parse --short HEAD)"
  update_git_decision_in_state "keep" "$KEPT_COMMIT"
  echo "Kept commit: $KEPT_COMMIT"
else
  git reset --hard "$START_COMMIT" >/dev/null
  sync_environment
  update_git_decision_in_state "discard" "$START_COMMIT"
  echo "Discarded experiment commit: $EXPERIMENT_COMMIT"
  echo "Reverted to commit: $START_COMMIT"
fi

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NOTES="${*:-baseline logistic regression}"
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

if [[ -n "$COMPETITION" ]]; then
  echo "Kaggle competition: $COMPETITION"
else
  echo "Kaggle competition: <not configured>"
fi
echo "Experiment notes: $NOTES"

bootstrap_repo_if_needed
checkpoint_dirty_tree_if_needed

START_COMMIT="$(git rev-parse --short HEAD)"
TEMP_COMMIT_MESSAGE="experiment: $NOTES [running]"

echo "Starting from commit: $START_COMMIT"
create_experiment_commit "$TEMP_COMMIT_MESSAGE"
EXPERIMENT_COMMIT="$(git rev-parse --short HEAD)"
echo "Experiment commit: $EXPERIMENT_COMMIT"

set +e
UV_CACHE_DIR="$UV_CACHE_DIR" uv run python experiment.py --notes "$NOTES"
RUN_EXIT_CODE=$?
set -e

if [[ $RUN_EXIT_CODE -ne 0 ]]; then
  echo "Experiment crashed, resetting to $START_COMMIT"
  git reset --hard "$START_COMMIT" >/dev/null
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
  update_git_decision_in_state "discard" "$START_COMMIT"
  echo "Discarded experiment commit: $EXPERIMENT_COMMIT"
  echo "Reverted to commit: $START_COMMIT"
fi

# automl-loop

Minimal autonomous ML experiment loop for a Kaggle-style tabular competition.

This first version is intentionally small:

- `experiment.py` is the stable harness for data loading, result recording, and Kaggle submission.
- `model.py` contains the score-bearing model, preprocessing, and feature logic that the agent normally edits.
- `program.md` tells a coding agent how to run exactly one experiment per session.
- `scripts/run_one.sh` owns the git experiment workflow: one commit per experiment, keep only improving commits, reset losing code changes.
- `scripts/loop.sh` starts fresh Codex sessions repeatedly so the loop can continue without chat history.

## Files

- `experiment.py` - stable harness
- `model.py` - single editable model entrypoint
- `program.md` - instructions for one Codex session
- `state/current_plan.json` - small persistent plan and experiment counter
- `state/history.json` - all recorded experiment results
- `state/last_result.json` - most recent experiment result
- `submission.csv` - latest Kaggle submission file
- `scripts/run_one.sh` - manual wrapper for one experiment
- `scripts/loop.sh` - outer Codex loop

## Setup

This repo uses `uv` for dependency management.

```bash
cd automl-loop
uv sync
```

## Kaggle authentication

This version uses the Kaggle CLI for submission and score retrieval.

Authentication is expected to already be configured through:

```bash
~/.kaggle/kaggle.json
```

Do not commit or print credentials.

## Kaggle competition configuration

Set the competition name in one of these places:

1. `state/current_plan.json` under `kaggle.competition`
2. `AUTOML_LOOP_KAGGLE_COMPETITION`
3. `KAGGLE_COMPETITION`
4. `--competition <competition-name>` when running `experiment.py`

The checked-in repo state currently uses `playground-series-s6e3`.

## Run one experiment manually

```bash
./scripts/run_one.sh "baseline logistic regression"
```

`scripts/run_one.sh` does the full minimal loop:

1. bootstraps an initial git commit on `main` if the repo has no history yet
2. creates one temporary commit for the current experiment
3. runs the experiment once
4. keeps the commit if the local score is a new best
5. otherwise resets back to the previous kept commit

Kept commit messages use the format:

```text
<notes> | roc_auc=<score>
```

Or run the Python entrypoint directly:

```bash
uv run python experiment.py --notes "baseline logistic regression"
```

Running `experiment.py` directly skips the git keep/discard workflow. Use `scripts/run_one.sh` for the full autonomous experiment loop.

Normal model changes should go in `model.py`. Keep `experiment.py` focused on the stable harness.

To force a competition name for one run:

```bash
uv run python experiment.py --competition your-competition-name --notes "baseline logistic regression"
```

The script writes:

- `state/last_result.json`
- `state/history.json`
- `state/current_plan.json`

The state files also record whether the experiment commit was kept or discarded.
Large error payloads are compacted before they are written so `state/history.json` does not grow from repeated network stack traces.

If a Kaggle competition is configured and the run is a new local best, the same run also:

1. writes `submission.csv`
2. calls:

```bash
kaggle competitions submit -c <competition-name> -f submission.csv -m "automl-loop experiment <id>"
```

3. polls:

```bash
kaggle competitions submissions -c <competition-name> -v --page-size 100
```

until a public score is available or the timeout is reached.

With the current configuration, Kaggle submission happens only when the local validation score improves the best known local result.

## Run fresh Codex sessions in a loop

This assumes the `codex` CLI is installed and authenticated.

Run three experiments:

```bash
./scripts/loop.sh 3
```

Run indefinitely:

```bash
./scripts/loop.sh
```

Each Codex session reads the repo state, makes one score-focused code revision, runs exactly one iteration through `./scripts/run_one.sh`, updates `state/`, and exits.

`scripts/loop.sh` launches nested Codex sessions fully outside the sandbox so the git-backed keep/discard workflow can modify `.git` and the Kaggle CLI can reach `api.kaggle.com`.

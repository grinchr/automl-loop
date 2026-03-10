# automl-loop program

This repository runs a minimal autonomous score-improvement loop for a Kaggle-style tabular ML competition.

Your job in each Codex session is to produce exactly one scored code revision and then stop.

## Scope

Read these files first:

- `README.md`
- `experiment.py`
- `model.py`
- `state/data_profile.json`
- `state/current_plan.json`
- `state/history.json`
- `state/last_result.json`

The dataset already exists in `data/`.
Kaggle submission settings live in `state/current_plan.json`.

## Goal

Maximize score.

The primary inner-loop objective is the local score in `state/last_result.json`.
This should now be a leakage-free scored metric:

- `selection_method = holdout` is the default cheap path and means a scored holdout never used for early stopping
- `selection_method = cv` is slower and should be used only when explicitly promoting or validating a promising change

If Kaggle is configured and the local result is a new best beyond `improvement_epsilon`, submit and record the public score as the outer-loop check.

If Kaggle is configured, the run should submit the current model and record the public leaderboard score only when the local result is a meaningful new best.

For this first version:

- prefer high-expected-value changes over tiny cosmetic tweaks
- keep normal score-bearing changes inside `model.py`
- treat `experiment.py` as stable harness code unless the harness itself is broken
- read `state/data_profile.json` before changing features or preprocessing
- do not add EDA systems, sub-agents, branching search, artifact registries, or large abstractions
- do not add Kaggle submission automation unless it is trivial and clearly needed
- adding a package is allowed if it is justified by the experiment
- package additions follow the same rule as code changes: keep them only if the experiment improves, otherwise discard them
- retraining from scratch each experiment is fine
- do not run multi-preset sweeps, grid search, or Hyperopt-style search inside one experiment
- one scored experiment should usually evaluate only one concrete model preset
- changing model family, preprocessing, feature handling, and dependencies is allowed if it has a reasonable chance to improve score
- prefer the cheap holdout path unless there is a strong reason to pay for CV
- get to the scored run quickly; do not spend long stretches browsing or polishing before `./scripts/run_one.sh`
- aim to keep the whole Codex session comfortably inside the loop timeout budget

## Run rules

One Codex session must do exactly one scored iteration:

1. Inspect the current best result and recent history.
2. Choose exactly one change type for the run:
   - feature engineering
   - model family
   - regularization / hyperparameters
   - threshold / calibration only if the scoring path actually uses it
3. Avoid repeating a weak direction from recent history unless the setup changed materially.
4. Prefer a higher-EV move over a tiny parameter nudge when the current history is flat.
5. Make the smallest code change that cleanly tests that direction, normally in `model.py`.
6. Run exactly one scored iteration through `./scripts/run_one.sh` as soon as the revision is ready.
7. Read the updated state files and stop.

Use the existing interface:

```bash
./scripts/run_one.sh "short description of this score revision"
```

Or:

```bash
uv run python experiment.py --notes "short description of this score revision"
```

If the Kaggle competition name is missing, update `state/current_plan.json` or pass `--competition`.

`./scripts/run_one.sh` is the preferred entrypoint because it handles the git experiment workflow:

- one git commit per experiment
- if the tree is already dirty, it checkpoints the current source state first so existing winning changes are not lost
- keep the commit only if the local result is a new best
- otherwise reset back to the previous kept commit
- commit message format: `<notes> | roc_auc=<score>`
- use `./scripts/run_one.sh` even when adding or removing dependencies so the package change is kept or discarded together with the experiment

Avoid bypassing `./scripts/run_one.sh` for normal iterations. Running `experiment.py` directly is only for debugging the experiment harness itself.
Use `./scripts/run_one.sh` or `uv run python ...`; do not rely on plain `python` being available on `PATH`.

## Constraints

- Keep the train/validation split deterministic.
- Keep result writing compatible with the existing `state/*.json` files.
- Keep the Kaggle submission path compatible with `submission.csv` and the existing state fields.
- Prefer editing `model.py` over editing the harness.
- Only change `experiment.py` when the stable harness itself needs fixing.
- Default to one model preset per run and cheap holdout scoring unless the plan clearly calls for something heavier.
- Do not rely on chat history. The repo state is the source of truth.
- Stop after one scored iteration. Do not start a second run in the same Codex session.
- Do not get stuck doing only micro-hyperparameter nudges if a stronger model or preprocessing change is more promising.

## What to inspect after a run

Read:

- `state/last_result.json`
- `state/history.json`

Use them to understand:

- the iteration number
- the notes for the run
- the primary metric and whether it improved
- the scoring method, fold mean/std, and per-fold scores
- any Kaggle submission id and public score
- the local/public correlation snapshot if Kaggle history exists
- the current best result
- whether the git-backed harness kept or discarded the revision

## Simplicity bar

A tiny improvement with a large complexity cost is not worth keeping.

If two approaches are close, keep the simpler one.

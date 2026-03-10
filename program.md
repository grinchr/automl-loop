# automl-loop program

This repository runs a minimal autonomous experiment loop for a Kaggle-style tabular ML competition.

Your job in each Codex session is to perform exactly one experiment and then stop.

## Scope

Read these files first:

- `README.md`
- `experiment.py`
- `state/current_plan.json`
- `state/history.json`
- `state/last_result.json`

The dataset already exists in `data/`.
Kaggle submission settings live in `state/current_plan.json`.

## Goal

Improve the primary local validation metric while keeping the project simple and stable.

If Kaggle is configured, the run should submit the current model and record the public leaderboard score only when the local result is a new best.

For this first version:

- prefer small, understandable edits
- keep the code in one main experiment entrypoint
- do not add EDA systems, sub-agents, branching search, artifact registries, or large abstractions
- do not add Kaggle submission automation unless it is trivial and clearly needed
- retraining from scratch each experiment is fine

## Experiment rules

One Codex session must do exactly one of these:

1. Run the baseline unchanged if no experiment has been recorded yet.
2. Make one small experiment change, run it once, record the result, then stop.

Use the existing interface:

```bash
./scripts/run_one.sh "short description of this experiment"
```

Or:

```bash
uv run python experiment.py --notes "short description of this experiment"
```

If the Kaggle competition name is missing, update `state/current_plan.json` or pass `--competition`.

`./scripts/run_one.sh` is the preferred entrypoint because it handles the git experiment workflow:

- one git commit per experiment
- keep the commit only if the local result is a new best
- otherwise reset back to the previous kept commit
- commit message format: `<notes> | roc_auc=<score>`

## Constraints

- Keep the train/validation split deterministic.
- Keep result writing compatible with the existing `state/*.json` files.
- Keep the Kaggle submission path compatible with `submission.csv` and the existing state fields.
- Prefer editing `experiment.py` over creating new modules unless the file becomes genuinely hard to read.
- Do not rely on chat history. The repo state is the source of truth.
- Stop after one experiment. Do not start a second run in the same Codex session.

## What to inspect after a run

Read:

- `state/last_result.json`
- `state/history.json`

Use them to understand:

- the experiment number
- the notes for the run
- the primary metric and whether it improved
- any Kaggle submission id and public score
- the current best result

## Simplicity bar

A tiny improvement with a large complexity cost is not worth keeping.

If two approaches are close, keep the simpler one.

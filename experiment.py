#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


DATA_DIR = Path("data")
STATE_DIR = Path("state")
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
SAMPLE_SUBMISSION_FILE = "sample_submission.csv"
PRIMARY_METRIC_NAME = "roc_auc"
PRIMARY_METRIC_DIRECTION = "maximize"
RANDOM_SEED = 42
VALIDATION_SIZE = 0.2
MODEL_SELECTION_VALIDATION_SIZE = 0.15
DEFAULT_NOTES = "baseline logistic regression"
DEFAULT_SUBMISSION_FILE = "submission.csv"
SERVICE_COUNT_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
ENGINEERED_FEATURES = [
    "service_yes_count",
    "avg_monthly_charge",
    "charge_delta",
    "is_month_to_month_fiber",
]
MODEL_CONFIGS = [
    {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 100,
        "l2_regularization": 1.0,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 20,
    },
    {
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 127,
        "min_samples_leaf": 60,
        "l2_regularization": 0.0,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 30,
    },
    {
        "learning_rate": 0.04,
        "max_iter": 450,
        "max_leaf_nodes": 95,
        "min_samples_leaf": 80,
        "l2_regularization": 0.1,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 25,
    },
    {
        "learning_rate": 0.06,
        "max_iter": 350,
        "max_leaf_nodes": 95,
        "min_samples_leaf": 50,
        "l2_regularization": 0.0,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 20,
    },
]
DEFAULT_MODEL_CONFIG = MODEL_CONFIGS[0]
DEFAULT_KAGGLE_CONFIG = {
    "competition": None,
    "poll_interval_seconds": 15,
    "poll_timeout_seconds": 600,
    "public_score_direction": "maximize",
    "submission_file": DEFAULT_SUBMISSION_FILE,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one local tabular ML experiment.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--notes", default=DEFAULT_NOTES)
    parser.add_argument("--competition", default=None)
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_state_dir(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def merge_current_plan_defaults(current_plan: Dict[str, Any]) -> Dict[str, Any]:
    merged_plan = {
        "goal": "Improve local validation performance without making the project more complex.",
        "notes": "Start with the logistic regression baseline and change only one thing per experiment.",
        "next_experiment_id": 1,
        "primary_metric_direction": PRIMARY_METRIC_DIRECTION,
        "primary_metric_name": PRIMARY_METRIC_NAME,
    }
    merged_plan.update(current_plan)

    kaggle_config = dict(DEFAULT_KAGGLE_CONFIG)
    kaggle_config.update(current_plan.get("kaggle", {}))
    merged_plan["kaggle"] = kaggle_config
    return merged_plan


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["", " "], keep_default_na=True)


def infer_target_column(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
) -> str:
    sample_columns = list(sample_submission_df.columns)
    if len(sample_columns) == 2:
        candidate = sample_columns[1]
        if candidate in train_df.columns:
            return candidate

    train_only = [column for column in train_df.columns if column not in test_df.columns]
    if len(train_only) == 1:
        return train_only[0]

    raise ValueError("Could not infer target column from train/test/sample_submission files.")


def infer_id_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    target_column: str,
) -> List[str]:
    sample_columns = [column for column in sample_submission_df.columns if column != target_column]
    id_like = [column for column in sample_columns if column in train_df.columns and column in test_df.columns]
    return id_like


def encode_binary_target(target_series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(target_series):
        unique_values = sorted(set(target_series.dropna().tolist()))
        if unique_values in ([0, 1], [0], [1]):
            return target_series.astype(int)

    normalized = target_series.astype(str).str.strip().str.lower()
    mapping = {
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "no": 0,
        "yes": 1,
    }
    unknown_values = sorted(set(normalized.dropna()) - set(mapping))
    if unknown_values:
        raise ValueError(f"Unsupported target labels: {unknown_values}")
    return normalized.map(mapping).astype(int)


def build_feature_frame(
    train_df: pd.DataFrame,
    id_columns: List[str],
    target_column: Optional[str] = None,
) -> pd.DataFrame:
    drop_columns = set(id_columns)
    if target_column is not None:
        drop_columns.add(target_column)
    feature_columns = [column for column in train_df.columns if column not in drop_columns]
    feature_frame = train_df[feature_columns].copy()
    return add_engineered_features(feature_frame)


def add_engineered_features(feature_frame: pd.DataFrame) -> pd.DataFrame:
    engineered_frame = feature_frame.copy()

    engineered_frame["service_yes_count"] = sum(
        (engineered_frame[column].astype("string") == "Yes").astype(int) for column in SERVICE_COUNT_COLUMNS
    )
    engineered_frame["avg_monthly_charge"] = engineered_frame["TotalCharges"] / engineered_frame["tenure"].clip(lower=1)
    engineered_frame["charge_delta"] = engineered_frame["MonthlyCharges"] - engineered_frame["avg_monthly_charge"]
    engineered_frame["is_month_to_month_fiber"] = (
        (engineered_frame["Contract"].astype("string") == "Month-to-month")
        & (engineered_frame["InternetService"].astype("string") == "Fiber optic")
    ).astype(int)
    return engineered_frame


def infer_native_categorical_columns(feature_frame: pd.DataFrame) -> List[str]:
    categorical_columns: List[str] = []
    for column in feature_frame.columns:
        series = feature_frame[column]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_bool_dtype(series):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=False) <= 2:
            categorical_columns.append(column)
    return categorical_columns


def prepare_native_categorical_features(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    prepared_train = train_features.copy()
    prepared_test = test_features.copy()

    categorical_columns = infer_native_categorical_columns(prepared_train)
    numeric_columns = [column for column in prepared_train.columns if column not in categorical_columns]

    if numeric_columns:
        imputer = SimpleImputer(strategy="median")
        prepared_train[numeric_columns] = imputer.fit_transform(prepared_train[numeric_columns])
        prepared_test[numeric_columns] = imputer.transform(prepared_test[numeric_columns])

    for column in categorical_columns:
        train_values = prepared_train[column].astype("string").fillna("__missing__")
        test_values = prepared_test[column].astype("string").fillna("__missing__")
        categories = sorted(set(train_values.tolist()) | set(test_values.tolist()))
        prepared_train[column] = pd.Categorical(train_values, categories=categories)
        prepared_test[column] = pd.Categorical(test_values, categories=categories)

    return prepared_train, prepared_test, categorical_columns, numeric_columns


def build_model(model_config: Dict[str, Any]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        early_stopping=model_config["early_stopping"],
        l2_regularization=model_config["l2_regularization"],
        learning_rate=model_config["learning_rate"],
        max_iter=model_config["max_iter"],
        max_leaf_nodes=model_config["max_leaf_nodes"],
        min_samples_leaf=model_config["min_samples_leaf"],
        n_iter_no_change=model_config["n_iter_no_change"],
        random_state=RANDOM_SEED,
        validation_fraction=model_config["validation_fraction"],
    )


def build_submission_frame(
    model: HistGradientBoostingClassifier,
    test_raw_df: pd.DataFrame,
    test_features: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, str, List[str]]:
    prediction_column = sample_submission_df.columns[-1]
    submission_id_columns = list(sample_submission_df.columns[:-1])

    submission_df = sample_submission_df.copy()
    for column in submission_id_columns:
        if column not in test_raw_df.columns:
            raise ValueError(f"Submission id column '{column}' is missing from test.csv")
        submission_df[column] = test_raw_df[column].values

    probabilities = model.predict_proba(test_features)[:, 1]
    submission_df[prediction_column] = probabilities
    return submission_df, prediction_column, submission_id_columns


def evaluate_model(
    model: HistGradientBoostingClassifier,
    features: pd.DataFrame,
    target: pd.Series,
) -> Dict[str, float]:
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities)),
        "accuracy": float(accuracy_score(target, predictions)),
    }


def select_model_config(
    train_features: pd.DataFrame,
    train_target: pd.Series,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    inner_train_features, inner_valid_features, inner_train_target, inner_valid_target = train_test_split(
        train_features,
        train_target,
        test_size=MODEL_SELECTION_VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=train_target,
    )

    best_config = DEFAULT_MODEL_CONFIG
    best_score = float("-inf")
    selection_results: List[Dict[str, Any]] = []
    for model_config in MODEL_CONFIGS:
        model = build_model(model_config)
        model.fit(inner_train_features, inner_train_target)
        inner_score = float(roc_auc_score(inner_valid_target, model.predict_proba(inner_valid_features)[:, 1]))
        selection_results.append(
            {
                "config": dict(model_config),
                "inner_roc_auc": inner_score,
            }
        )
        if inner_score > best_score:
            best_score = inner_score
            best_config = model_config

    return dict(best_config), selection_results


def get_git_metadata(repo_root: Path) -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--short"],
                cwd=repo_root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def compare_metric(metric: float, other_metric: Optional[float], direction: str) -> Optional[float]:
    if other_metric is None:
        return None
    if direction == "maximize":
        return metric - other_metric
    if direction == "minimize":
        return other_metric - metric
    raise ValueError(f"Unsupported metric direction: {direction}")


def is_better(metric: float, other_metric: Optional[float], direction: str) -> bool:
    if other_metric is None:
        return True
    if direction == "maximize":
        return metric > other_metric
    if direction == "minimize":
        return metric < other_metric
    raise ValueError(f"Unsupported metric direction: {direction}")


def prepare_state(state_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    current_plan_path = state_dir / "current_plan.json"
    history_path = state_dir / "history.json"
    last_result_path = state_dir / "last_result.json"

    current_plan = merge_current_plan_defaults(load_json(current_plan_path, {}))
    history = load_json(history_path, [])
    last_result = load_json(last_result_path, {})
    return current_plan, history, last_result


def get_best_completed_metric(history: List[Dict[str, Any]]) -> Optional[float]:
    best_completed_metrics = []
    for entry in history:
        if entry.get("status") != "completed":
            continue
        metrics = entry.get("metrics", {})
        if PRIMARY_METRIC_NAME in metrics:
            best_completed_metrics.append(metrics[PRIMARY_METRIC_NAME])

    if not best_completed_metrics:
        return None
    if PRIMARY_METRIC_DIRECTION == "maximize":
        return max(best_completed_metrics)
    return min(best_completed_metrics)


def get_best_kaggle_public_score(
    history: List[Dict[str, Any]],
    public_score_direction: str,
) -> Optional[float]:
    kaggle_scores = []
    for entry in history:
        score = entry.get("kaggle_public_score")
        if score is not None:
            kaggle_scores.append(score)

    if not kaggle_scores:
        return None
    if public_score_direction == "maximize":
        return max(kaggle_scores)
    if public_score_direction == "minimize":
        return min(kaggle_scores)
    raise ValueError(f"Unsupported Kaggle public score direction: {public_score_direction}")


def record_result(
    state_dir: Path,
    current_plan: Dict[str, Any],
    history: List[Dict[str, Any]],
    result: Dict[str, Any],
) -> None:
    history.append(result)

    updated_plan = dict(current_plan)
    updated_kaggle_config = dict(DEFAULT_KAGGLE_CONFIG)
    updated_kaggle_config.update(current_plan.get("kaggle", {}))
    updated_kaggle_config["last_submission_id"] = result.get("submission_id")
    updated_kaggle_config["last_submission_attempted"] = result.get("kaggle", {}).get("submission_attempted", False)
    updated_kaggle_config["last_public_score"] = result.get("kaggle_public_score")
    updated_kaggle_config["best_public_score"] = get_best_kaggle_public_score(
        history,
        updated_kaggle_config["public_score_direction"],
    )

    updated_plan["last_experiment_id"] = result["experiment_id"]
    updated_plan["last_status"] = result["status"]
    updated_plan["next_experiment_id"] = result["experiment_id"] + 1
    updated_plan["primary_metric_name"] = PRIMARY_METRIC_NAME
    updated_plan["primary_metric_direction"] = PRIMARY_METRIC_DIRECTION
    updated_plan["best_primary_metric"] = get_best_completed_metric(history)
    updated_plan["kaggle"] = updated_kaggle_config

    write_json(state_dir / "history.json", history)
    write_json(state_dir / "last_result.json", result)
    write_json(state_dir / "current_plan.json", updated_plan)


def parse_optional_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    stripped = str(value).strip()
    if not stripped:
        return None
    return float(stripped)


def resolve_kaggle_config(current_plan: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    kaggle_config = dict(DEFAULT_KAGGLE_CONFIG)
    kaggle_config.update(current_plan.get("kaggle", {}))

    env_competition = os.environ.get("AUTOML_LOOP_KAGGLE_COMPETITION") or os.environ.get("KAGGLE_COMPETITION")
    if env_competition:
        kaggle_config["competition"] = env_competition
    if args.competition:
        kaggle_config["competition"] = args.competition
    return kaggle_config


def should_submit_to_kaggle(
    experiment_id: int,
    kaggle_config: Dict[str, Any],
    improved_best: bool,
) -> Tuple[bool, str]:
    competition = kaggle_config.get("competition")
    if not competition:
        return False, "Kaggle competition is not configured"
    if improved_best:
        return True, "competition configured and local score improved the best known result"
    return False, "local score did not improve the best known result"


def run_command(command: List[str], cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        combined_output = (completed.stdout + "\n" + completed.stderr).strip()
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{combined_output}")
    return completed.stdout.strip()


def parse_submission_id(submit_output: str) -> Optional[int]:
    for pattern in (r"[Ss]ubmission\s*#\s*(\d+)", r"\bref\b[^\d]*(\d+)"):
        match = re.search(pattern, submit_output)
        if match:
            return int(match.group(1))
    return None


def parse_submissions_csv(csv_output: str) -> List[Dict[str, str]]:
    lines = csv_output.splitlines()
    header_index = None
    for index, line in enumerate(lines):
        if line.startswith("fileName,"):
            header_index = index
            break
    if header_index is None:
        raise ValueError("Could not parse Kaggle submissions CSV output")

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    return [dict(row) for row in reader]


def fetch_submission_rows(competition: str, cwd: Path) -> List[Dict[str, str]]:
    output = run_command(
        [
            "kaggle",
            "-W",
            "competitions",
            "submissions",
            "-c",
            competition,
            "-v",
            "--page-size",
            "100",
        ],
        cwd=cwd,
    )
    return parse_submissions_csv(output)


def find_submission_row(rows: List[Dict[str, str]], message: str) -> Optional[Dict[str, str]]:
    for row in rows:
        if row.get("description") == message:
            return row
    return None


def submit_to_kaggle(
    competition: str,
    submission_file: Path,
    message: str,
    cwd: Path,
) -> Dict[str, Any]:
    submit_output = run_command(
        [
            "kaggle",
            "-W",
            "competitions",
            "submit",
            "-c",
            competition,
            "-f",
            str(submission_file),
            "-m",
            message,
        ],
        cwd=cwd,
    )
    return {
        "message": submit_output,
        "submission_id": parse_submission_id(submit_output),
    }


def poll_kaggle_public_score(
    competition: str,
    message: str,
    cwd: Path,
    poll_interval_seconds: int,
    poll_timeout_seconds: int,
) -> Dict[str, Any]:
    deadline = time.time() + poll_timeout_seconds
    last_row = None

    while time.time() <= deadline:
        rows = fetch_submission_rows(competition, cwd)
        row = find_submission_row(rows, message)
        if row is not None:
            last_row = row
            public_score = parse_optional_float(row.get("publicScore"))
            private_score = parse_optional_float(row.get("privateScore"))
            status = row.get("status")
            if public_score is not None:
                return {
                    "kaggle_public_score": public_score,
                    "kaggle_private_score": private_score,
                    "submission_status": status,
                    "submission_row": row,
                }
        time.sleep(poll_interval_seconds)

    return {
        "kaggle_public_score": parse_optional_float((last_row or {}).get("publicScore")),
        "kaggle_private_score": parse_optional_float((last_row or {}).get("privateScore")),
        "submission_status": (last_row or {}).get("status"),
        "submission_row": last_row,
        "timed_out": True,
    }


def maybe_submit_to_kaggle(
    repo_root: Path,
    kaggle_config: Dict[str, Any],
    experiment_id: int,
    improved_best: bool,
    model: HistGradientBoostingClassifier,
    test_raw_df: pd.DataFrame,
    test_features: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
) -> Dict[str, Any]:
    should_submit, reason = should_submit_to_kaggle(experiment_id, kaggle_config, improved_best)
    submission_info: Dict[str, Any] = {
        "competition": kaggle_config.get("competition"),
        "submission_attempted": False,
        "submission_file": None,
        "submission_gate_reason": reason,
    }
    if not should_submit:
        return submission_info

    submission_file = Path(kaggle_config.get("submission_file", DEFAULT_SUBMISSION_FILE))
    if not submission_file.is_absolute():
        submission_file = repo_root / submission_file

    submission_df, prediction_column, submission_id_columns = build_submission_frame(
        model=model,
        test_raw_df=test_raw_df,
        test_features=test_features,
        sample_submission_df=sample_submission_df,
    )
    submission_df.to_csv(submission_file, index=False)

    submission_message = f"automl-loop experiment {experiment_id}"
    submission_info.update(
        {
            "prediction_column": prediction_column,
            "submission_attempted": True,
            "submission_file": str(submission_file),
            "submission_id_columns": submission_id_columns,
            "submission_message": submission_message,
            "submission_rows": int(len(submission_df)),
        }
    )

    try:
        submit_result = submit_to_kaggle(
            competition=kaggle_config["competition"],
            submission_file=submission_file,
            message=submission_message,
            cwd=repo_root,
        )
        submission_info["submit_output"] = submit_result["message"]
        submission_info["submission_id"] = submit_result["submission_id"]

        poll_result = poll_kaggle_public_score(
            competition=kaggle_config["competition"],
            message=submission_message,
            cwd=repo_root,
            poll_interval_seconds=int(kaggle_config["poll_interval_seconds"]),
            poll_timeout_seconds=int(kaggle_config["poll_timeout_seconds"]),
        )
        submission_info.update(poll_result)
    except Exception as exc:
        submission_info["submission_error"] = str(exc)

    return submission_info


def run_experiment(args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    train_path = args.data_dir / TRAIN_FILE
    test_path = args.data_dir / TEST_FILE
    sample_submission_path = args.data_dir / SAMPLE_SUBMISSION_FILE

    train_df = read_csv(train_path)
    test_df = read_csv(test_path)
    sample_submission_df = read_csv(sample_submission_path)

    target_column = infer_target_column(train_df, test_df, sample_submission_df)
    id_columns = infer_id_columns(train_df, test_df, sample_submission_df, target_column)

    feature_frame = build_feature_frame(train_df, id_columns=id_columns, target_column=target_column)
    test_feature_frame = build_feature_frame(test_df, id_columns=id_columns)
    feature_frame, test_feature_frame, categorical_columns, numeric_columns = prepare_native_categorical_features(
        train_features=feature_frame,
        test_features=test_feature_frame,
    )
    target = encode_binary_target(train_df[target_column])

    train_features, valid_features, train_target, valid_target = train_test_split(
        feature_frame,
        target,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    selected_model_config, selection_results = select_model_config(train_features, train_target)
    model = build_model(selected_model_config)
    model.fit(train_features, train_target)
    metrics = evaluate_model(model, valid_features, valid_target)

    return (
        {
            "data_summary": {
                "id_columns": id_columns,
                "num_rows": int(len(train_df)),
                "num_test_rows": int(len(test_df)),
                "num_features": int(feature_frame.shape[1]),
                "target_column": target_column,
                "validation_size": VALIDATION_SIZE,
            },
            "metrics": metrics,
            "model": {
                "name": "hist_gradient_boosting",
                "params": selected_model_config,
                "preprocessing": {
                    "categorical": "shared pandas categories with native categorical splits",
                    "numeric": "median_impute",
                },
                "engineered_features": ENGINEERED_FEATURES,
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
                "selection": {
                    "strategy": "single_inner_holdout",
                    "validation_size": MODEL_SELECTION_VALIDATION_SIZE,
                    "candidate_results": selection_results,
                },
            },
        },
        {
            "pipeline": model,
            "sample_submission_df": sample_submission_df,
            "test_features": test_feature_frame,
            "test_raw_df": test_df,
        },
    )


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    ensure_state_dir(args.state_dir)
    current_plan, history, last_result = prepare_state(args.state_dir)
    kaggle_config = resolve_kaggle_config(current_plan, args)
    experiment_id = int(current_plan.get("next_experiment_id", len(history) + 1))
    previous_metric = last_result.get("metrics", {}).get(PRIMARY_METRIC_NAME)
    previous_best_metric = current_plan.get("best_primary_metric")
    started_at = now_iso()

    try:
        experiment_payload, runtime_artifacts = run_experiment(args)
        current_metric = experiment_payload["metrics"][PRIMARY_METRIC_NAME]
        status = "completed"
        best_so_far = current_metric
        if previous_best_metric is not None:
            if PRIMARY_METRIC_DIRECTION == "maximize":
                best_so_far = max(current_metric, previous_best_metric)
            else:
                best_so_far = min(current_metric, previous_best_metric)
        improved_best = is_better(current_metric, previous_best_metric, PRIMARY_METRIC_DIRECTION)

        result = {
            "best_primary_metric_after_run": best_so_far,
            "comparison": {
                "delta_vs_best_before_run": compare_metric(
                    current_metric, previous_best_metric, PRIMARY_METRIC_DIRECTION
                ),
                "delta_vs_last_run": compare_metric(
                    current_metric, previous_metric, PRIMARY_METRIC_DIRECTION
                ),
                "improved_best": improved_best,
            },
            "experiment_id": experiment_id,
            "git": get_git_metadata(repo_root),
            "kaggle_public_score": None,
            "kaggle_private_score": None,
            "local_score": current_metric,
            "notes": args.notes,
            "primary_metric_direction": PRIMARY_METRIC_DIRECTION,
            "primary_metric_name": PRIMARY_METRIC_NAME,
            "submission_id": None,
            "started_at": started_at,
            "status": status,
        }
        result.update(experiment_payload)

        kaggle_result = maybe_submit_to_kaggle(
            repo_root=repo_root,
            kaggle_config=kaggle_config,
            experiment_id=experiment_id,
            improved_best=improved_best,
            model=runtime_artifacts["pipeline"],
            test_raw_df=runtime_artifacts["test_raw_df"],
            test_features=runtime_artifacts["test_features"],
            sample_submission_df=runtime_artifacts["sample_submission_df"],
        )
        result["kaggle"] = kaggle_result
        result["kaggle_public_score"] = kaggle_result.get("kaggle_public_score")
        result["kaggle_private_score"] = kaggle_result.get("kaggle_private_score")
        result["submission_id"] = kaggle_result.get("submission_id")

        result["finished_at"] = now_iso()
        record_result(args.state_dir, current_plan, history, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        error_result = {
            "error": {
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "experiment_id": experiment_id,
            "finished_at": now_iso(),
            "git": get_git_metadata(repo_root),
            "kaggle": {
                "competition": kaggle_config.get("competition"),
                "submission_attempted": False,
            },
            "kaggle_public_score": None,
            "kaggle_private_score": None,
            "local_score": None,
            "metrics": {},
            "notes": args.notes,
            "primary_metric_direction": PRIMARY_METRIC_DIRECTION,
            "primary_metric_name": PRIMARY_METRIC_NAME,
            "submission_id": None,
            "started_at": started_at,
            "status": "crash",
        }
        record_result(args.state_dir, current_plan, history, error_result)
        print(json.dumps(error_result, indent=2, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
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

import numpy as np
import pandas as pd

from model import run_model_iteration


DATA_DIR = Path("data")
STATE_DIR = Path("state")
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
SAMPLE_SUBMISSION_FILE = "sample_submission.csv"
PRIMARY_METRIC_NAME = "roc_auc"
PRIMARY_METRIC_DIRECTION = "maximize"
DEFAULT_NOTES = "baseline tabular model"
DEFAULT_SUBMISSION_FILE = "submission.csv"
DEFAULT_SELECTION_METHOD = "holdout"
DEFAULT_IMPROVEMENT_EPSILON = 0.0005
DEFAULT_MIN_RUNS_BEFORE_SUBMIT = 0
HISTORY_ERROR_LIMIT = 600
LAST_RESULT_ERROR_LIMIT = 4000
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
        "improvement_epsilon": DEFAULT_IMPROVEMENT_EPSILON,
        "min_runs_before_submit": DEFAULT_MIN_RUNS_BEFORE_SUBMIT,
        "notes": "Work from the current best model and only keep revisions that improve the score.",
        "next_experiment_id": 1,
        "primary_metric_direction": PRIMARY_METRIC_DIRECTION,
        "primary_metric_name": PRIMARY_METRIC_NAME,
        "selection_method": DEFAULT_SELECTION_METHOD,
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
    return [column for column in sample_columns if column in train_df.columns and column in test_df.columns]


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


def build_dataset_signature(*paths: Path) -> Dict[str, Dict[str, Any]]:
    signature: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        stats = path.stat()
        signature[path.name] = {
            "mtime_ns": int(stats.st_mtime_ns),
            "size_bytes": int(stats.st_size),
        }
    return signature


def summarize_missingness(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    row_count = max(len(df), 1)
    return {
        column: {
            "missing_count": int(df[column].isna().sum()),
            "missing_fraction": float(df[column].isna().sum() / row_count),
        }
        for column in df.columns
    }


def summarize_categorical_cardinality(df: pd.DataFrame, columns: List[str]) -> Dict[str, Dict[str, int]]:
    return {
        column: {
            "cardinality": int(df[column].nunique(dropna=True)),
            "most_common_count": int(df[column].astype("string").value_counts(dropna=False).iloc[0]),
        }
        for column in columns
    }


def summarize_numeric_ranges(df: pd.DataFrame, columns: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
    summaries: Dict[str, Dict[str, Optional[float]]] = {}
    for column in columns:
        series = pd.to_numeric(df[column], errors="coerce")
        non_null = series.dropna()
        if non_null.empty:
            summaries[column] = {
                "max": None,
                "median": None,
                "min": None,
                "p01": None,
                "p99": None,
                "suspected_outlier_fraction": None,
            }
            continue
        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0.0:
            outlier_fraction = 0.0
        else:
            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)
            outlier_fraction = float(((non_null < lower_bound) | (non_null > upper_bound)).mean())
        summaries[column] = {
            "max": float(non_null.max()),
            "median": float(non_null.median()),
            "min": float(non_null.min()),
            "p01": float(non_null.quantile(0.01)),
            "p99": float(non_null.quantile(0.99)),
            "suspected_outlier_fraction": outlier_fraction,
        }
    return summaries


def detect_suspicious_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
    id_columns: List[str],
) -> List[Dict[str, Any]]:
    suspicious_columns: List[Dict[str, Any]] = []
    row_count = max(len(train_df), 1)
    for column in train_df.columns:
        if column == target_column:
            continue
        unique_fraction = float(train_df[column].nunique(dropna=False) / row_count)
        flags: List[str] = []
        if column in id_columns:
            flags.append("declared_id_column")
        if unique_fraction >= 0.98:
            flags.append("near_unique_values")
        normalized_name = column.strip().lower()
        if "target" in normalized_name or "label" in normalized_name or normalized_name == target_column.lower():
            flags.append("target_like_name")
        if column in test_df.columns and str(train_df[column].dtype) != str(test_df[column].dtype):
            flags.append("train_test_dtype_mismatch")
        if flags:
            suspicious_columns.append(
                {
                    "column": column,
                    "flags": flags,
                    "unique_fraction": unique_fraction,
                }
            )
    return suspicious_columns


def build_data_profile(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    target_column: str,
    id_columns: List[str],
    encoded_target: pd.Series,
    dataset_signature: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    categorical_columns = [
        column
        for column in train_df.columns
        if column not in id_columns + [target_column]
        and (
            pd.api.types.is_object_dtype(train_df[column])
            or pd.api.types.is_string_dtype(train_df[column])
            or pd.api.types.is_bool_dtype(train_df[column])
        )
    ]
    numeric_columns = [
        column
        for column in train_df.columns
        if column not in id_columns + [target_column] and pd.api.types.is_numeric_dtype(train_df[column])
    ]
    train_only_columns = [column for column in train_df.columns if column not in test_df.columns]
    test_only_columns = [column for column in test_df.columns if column not in train_df.columns]
    shared_columns = [column for column in train_df.columns if column in test_df.columns]

    return {
        "categorical_cardinality": summarize_categorical_cardinality(train_df, categorical_columns),
        "dataset_signature": dataset_signature,
        "generated_at": now_iso(),
        "id_columns": id_columns,
        "missingness": {
            "test": summarize_missingness(test_df),
            "train": summarize_missingness(train_df),
        },
        "numeric_ranges": summarize_numeric_ranges(train_df, numeric_columns),
        "schema": {
            "sample_submission_columns": list(sample_submission_df.columns),
            "shared_columns_with_dtype_mismatches": [
                {
                    "column": column,
                    "test_dtype": str(test_df[column].dtype),
                    "train_dtype": str(train_df[column].dtype),
                }
                for column in shared_columns
                if str(train_df[column].dtype) != str(test_df[column].dtype)
            ],
            "target_column": target_column,
            "test_only_columns": test_only_columns,
            "train_only_columns": train_only_columns,
        },
        "suspicious_columns": detect_suspicious_columns(train_df, test_df, target_column, id_columns),
        "target_balance": {
            "negative_fraction": float(1.0 - encoded_target.mean()),
            "positive_fraction": float(encoded_target.mean()),
            "positive_rows": int(encoded_target.sum()),
            "rows": int(len(encoded_target)),
        },
    }


def maybe_write_data_profile(
    state_dir: Path,
    train_path: Path,
    test_path: Path,
    sample_submission_path: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    target_column: str,
    id_columns: List[str],
    encoded_target: pd.Series,
) -> Dict[str, Any]:
    profile_path = state_dir / "data_profile.json"
    dataset_signature = build_dataset_signature(train_path, test_path, sample_submission_path)
    existing_profile = load_json(profile_path, {})
    if existing_profile.get("dataset_signature") == dataset_signature:
        return existing_profile

    profile = build_data_profile(
        train_df=train_df,
        test_df=test_df,
        sample_submission_df=sample_submission_df,
        target_column=target_column,
        id_columns=id_columns,
        encoded_target=encoded_target,
        dataset_signature=dataset_signature,
    )
    write_json(profile_path, profile)
    return profile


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


def get_result_metric(result: Dict[str, Any], metric_name: str) -> Optional[float]:
    metrics = result.get("metrics", {})
    metric = metrics.get(metric_name)
    if metric is not None:
        return float(metric)
    local_score = result.get("local_score")
    if local_score is not None:
        return float(local_score)
    return None


def compare_metric(metric: float, other_metric: Optional[float], direction: str) -> Optional[float]:
    if other_metric is None:
        return None
    if direction == "maximize":
        return metric - other_metric
    if direction == "minimize":
        return other_metric - metric
    raise ValueError(f"Unsupported metric direction: {direction}")


def is_better(metric: float, other_metric: Optional[float], direction: str, epsilon: float) -> bool:
    if other_metric is None:
        return True
    if direction == "maximize":
        return metric > (other_metric + epsilon)
    if direction == "minimize":
        return metric < (other_metric - epsilon)
    raise ValueError(f"Unsupported metric direction: {direction}")


def prepare_state(state_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    current_plan_path = state_dir / "current_plan.json"
    history_path = state_dir / "history.json"
    last_result_path = state_dir / "last_result.json"

    current_plan = merge_current_plan_defaults(load_json(current_plan_path, {}))
    history = load_json(history_path, [])
    last_result = load_json(last_result_path, {})
    return current_plan, history, last_result


def compact_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def compact_result(result: Dict[str, Any], error_limit: int) -> Dict[str, Any]:
    compacted = copy.deepcopy(result)

    kaggle_payload = compacted.get("kaggle")
    if isinstance(kaggle_payload, dict) and isinstance(kaggle_payload.get("submission_error"), str):
        kaggle_payload["submission_error"] = compact_text(kaggle_payload["submission_error"], error_limit)

    error_payload = compacted.get("error")
    if isinstance(error_payload, dict) and isinstance(error_payload.get("traceback"), str):
        error_payload["traceback"] = compact_text(error_payload["traceback"], error_limit)

    return compacted


def get_best_completed_metric(
    history: List[Dict[str, Any]],
    metric_name: str,
    metric_direction: str,
    scoring_method: Optional[str] = None,
) -> Optional[float]:
    best_completed_metrics = []
    for entry in history:
        if entry.get("status") != "completed":
            continue
        if scoring_method is not None and entry.get("scoring_method") != scoring_method:
            continue
        metric = get_result_metric(entry, metric_name)
        if metric is not None:
            best_completed_metrics.append(metric)

    if not best_completed_metrics:
        return None
    if metric_direction == "maximize":
        return max(best_completed_metrics)
    return min(best_completed_metrics)


def count_completed_runs(history: List[Dict[str, Any]]) -> int:
    return sum(1 for entry in history if entry.get("status") == "completed")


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


def compute_local_public_score_correlation(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    points = [
        (float(entry["local_score"]), float(entry["kaggle_public_score"]))
        for entry in history
        if entry.get("status") == "completed"
        and entry.get("local_score") is not None
        and entry.get("kaggle_public_score") is not None
    ]
    if len(points) < 2:
        return {
            "is_weak": False,
            "points": len(points),
            "pearson": None,
        }

    local_scores = np.asarray([point[0] for point in points], dtype=float)
    public_scores = np.asarray([point[1] for point in points], dtype=float)
    if np.std(local_scores) == 0.0 or np.std(public_scores) == 0.0:
        pearson = None
    else:
        pearson = float(np.corrcoef(local_scores, public_scores)[0, 1])
    return {
        "is_weak": len(points) >= 3 and (pearson is None or abs(pearson) < 0.3),
        "points": len(points),
        "pearson": pearson,
    }


def record_result(
    state_dir: Path,
    current_plan: Dict[str, Any],
    history: List[Dict[str, Any]],
    result: Dict[str, Any],
) -> None:
    metric_name = result.get("primary_metric_name", PRIMARY_METRIC_NAME)
    metric_direction = result.get("primary_metric_direction", PRIMARY_METRIC_DIRECTION)

    stored_result = compact_result(result, HISTORY_ERROR_LIMIT)
    history.append(stored_result)
    kaggle_correlation = compute_local_public_score_correlation(history)
    stored_result.setdefault("kaggle", {})["local_public_score_correlation"] = kaggle_correlation
    result.setdefault("kaggle", {})["local_public_score_correlation"] = kaggle_correlation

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
    updated_kaggle_config["local_public_score_correlation"] = kaggle_correlation["pearson"]
    updated_kaggle_config["local_public_score_correlation_points"] = kaggle_correlation["points"]
    updated_kaggle_config["local_public_score_correlation_is_weak"] = kaggle_correlation["is_weak"]

    updated_plan["last_experiment_id"] = result["experiment_id"]
    updated_plan["last_scoring_method"] = result.get("scoring_method")
    updated_plan["last_status"] = result["status"]
    updated_plan["next_experiment_id"] = result["experiment_id"] + 1
    updated_plan["primary_metric_name"] = metric_name
    updated_plan["primary_metric_direction"] = metric_direction
    updated_plan["best_primary_metric"] = get_best_completed_metric(
        history,
        metric_name,
        metric_direction,
        result.get("scoring_method"),
    )
    updated_plan["best_primary_metric_scoring_method"] = result.get("scoring_method")
    updated_plan["kaggle"] = updated_kaggle_config

    write_json(state_dir / "history.json", history)
    write_json(state_dir / "last_result.json", compact_result(result, LAST_RESULT_ERROR_LIMIT))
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
    completed_runs: int,
    min_runs_before_submit: int,
) -> Tuple[bool, str]:
    del experiment_id
    competition = kaggle_config.get("competition")
    if not competition:
        return False, "Kaggle competition is not configured"
    if completed_runs < min_runs_before_submit:
        return False, "waiting for minimum completed runs before submission"
    if improved_best:
        return True, "competition configured and local score improved the best known result beyond epsilon"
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
    completed_runs: int,
    min_runs_before_submit: int,
    submission_df: pd.DataFrame,
    prediction_column: str,
    submission_id_columns: List[str],
) -> Dict[str, Any]:
    should_submit, reason = should_submit_to_kaggle(
        experiment_id,
        kaggle_config,
        improved_best,
        completed_runs,
        min_runs_before_submit,
    )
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


def emit_result_summary(result: Dict[str, Any]) -> None:
    primary_metric_name = result.get("primary_metric_name")
    local_score = result.get("local_score")
    scoring_method = result.get("scoring_method")
    kaggle_public_score = result.get("kaggle_public_score")
    status = result.get("status")
    experiment_id = result.get("experiment_id")

    summary_lines = [
        f"experiment_id={experiment_id}",
        f"status={status}",
    ]
    if primary_metric_name and local_score is not None:
        if scoring_method:
            summary_lines.append(f"{primary_metric_name}={local_score:.6f} ({scoring_method})")
        else:
            summary_lines.append(f"{primary_metric_name}={local_score:.6f}")
    if kaggle_public_score is not None:
        summary_lines.append(f"kaggle_public_score={kaggle_public_score}")

    try:
        print(" | ".join(summary_lines))
    except OSError:
        # State files are the source of truth; stdout failure should not flip a successful run to crash.
        pass


def run_experiment(
    args: argparse.Namespace,
    current_plan: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    train_path = args.data_dir / TRAIN_FILE
    test_path = args.data_dir / TEST_FILE
    sample_submission_path = args.data_dir / SAMPLE_SUBMISSION_FILE

    train_df = read_csv(train_path)
    test_df = read_csv(test_path)
    sample_submission_df = read_csv(sample_submission_path)

    target_column = infer_target_column(train_df, test_df, sample_submission_df)
    id_columns = infer_id_columns(train_df, test_df, sample_submission_df, target_column)
    encoded_target = encode_binary_target(train_df[target_column])
    data_profile = maybe_write_data_profile(
        state_dir=args.state_dir,
        train_path=train_path,
        test_path=test_path,
        sample_submission_path=sample_submission_path,
        train_df=train_df,
        test_df=test_df,
        sample_submission_df=sample_submission_df,
        target_column=target_column,
        id_columns=id_columns,
        encoded_target=encoded_target,
    )

    experiment_payload, runtime_artifacts = run_model_iteration(
        train_df=train_df,
        test_df=test_df,
        sample_submission_df=sample_submission_df,
        target_column=target_column,
        id_columns=id_columns,
        encoded_target=encoded_target,
        selection_method=str(current_plan.get("selection_method", DEFAULT_SELECTION_METHOD)),
    )
    return experiment_payload, runtime_artifacts, data_profile


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    ensure_state_dir(args.state_dir)
    current_plan, history, last_result = prepare_state(args.state_dir)
    kaggle_config = resolve_kaggle_config(current_plan, args)
    primary_metric_name = str(current_plan.get("primary_metric_name", PRIMARY_METRIC_NAME))
    primary_metric_direction = str(current_plan.get("primary_metric_direction", PRIMARY_METRIC_DIRECTION))
    improvement_epsilon = float(current_plan.get("improvement_epsilon", DEFAULT_IMPROVEMENT_EPSILON))
    min_runs_before_submit = int(current_plan.get("min_runs_before_submit", DEFAULT_MIN_RUNS_BEFORE_SUBMIT))
    selection_method = str(current_plan.get("selection_method", DEFAULT_SELECTION_METHOD))
    experiment_id = int(current_plan.get("next_experiment_id", len(history) + 1))
    previous_metric = get_result_metric(last_result, primary_metric_name) if last_result.get("scoring_method") == selection_method else None
    previous_best_metric = get_best_completed_metric(
        history,
        primary_metric_name,
        primary_metric_direction,
        selection_method,
    )
    started_at = now_iso()
    completed_runs_before = count_completed_runs(history)

    try:
        experiment_payload, runtime_artifacts, data_profile = run_experiment(args, current_plan)
        current_metric = float(experiment_payload["metrics"][primary_metric_name])
        best_so_far = current_metric
        if previous_best_metric is not None:
            if primary_metric_direction == "maximize":
                best_so_far = max(current_metric, previous_best_metric)
            else:
                best_so_far = min(current_metric, previous_best_metric)
        improved_best = is_better(
            current_metric,
            previous_best_metric,
            primary_metric_direction,
            improvement_epsilon,
        )

        result = {
            "best_primary_metric_after_run": best_so_far,
            "comparison": {
                "delta_vs_best_before_run": compare_metric(
                    current_metric, previous_best_metric, primary_metric_direction
                ),
                "delta_vs_last_run": compare_metric(
                    current_metric, previous_metric, primary_metric_direction
                ),
                "improved_best": improved_best,
            },
            "data_profile": {
                "dataset_signature": data_profile.get("dataset_signature"),
                "path": str(args.state_dir / "data_profile.json"),
            },
            "experiment_id": experiment_id,
            "git": get_git_metadata(repo_root),
            "improvement_epsilon": improvement_epsilon,
            "kaggle_public_score": None,
            "kaggle_private_score": None,
            "local_score": current_metric,
            "notes": args.notes,
            "primary_metric_direction": primary_metric_direction,
            "primary_metric_name": primary_metric_name,
            "scoring_method": experiment_payload.get("scoring_method", selection_method),
            "selection_method": selection_method,
            "submission_id": None,
            "started_at": started_at,
            "status": "completed",
        }
        result.update(experiment_payload)

        kaggle_result = maybe_submit_to_kaggle(
            repo_root=repo_root,
            kaggle_config=kaggle_config,
            experiment_id=experiment_id,
            improved_best=improved_best,
            completed_runs=completed_runs_before,
            min_runs_before_submit=min_runs_before_submit,
            submission_df=runtime_artifacts["submission_df"],
            prediction_column=runtime_artifacts["prediction_column"],
            submission_id_columns=runtime_artifacts["submission_id_columns"],
        )
        result["kaggle"] = kaggle_result
        result["kaggle_public_score"] = kaggle_result.get("kaggle_public_score")
        result["kaggle_private_score"] = kaggle_result.get("kaggle_private_score")
        result["submission_id"] = kaggle_result.get("submission_id")

        result["finished_at"] = now_iso()
        record_result(args.state_dir, current_plan, history, result)
        emit_result_summary(result)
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
            "primary_metric_direction": primary_metric_direction,
            "primary_metric_name": primary_metric_name,
            "scoring_method": selection_method,
            "selection_method": selection_method,
            "submission_id": None,
            "started_at": started_at,
            "status": "crash",
        }
        record_result(args.state_dir, current_plan, history, error_result)
        emit_result_summary(error_result)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

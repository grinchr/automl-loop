#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


RANDOM_SEED = 42
OUTER_CV_SPLITS = 3
SCORED_HOLDOUT_SIZE = 0.2
INNER_EVAL_SIZE = 0.1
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
PROTECTION_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]
STREAMING_COLUMNS = [
    "StreamingTV",
    "StreamingMovies",
]
ENGINEERED_FEATURES = [
    "service_yes_count",
    "protection_yes_count",
    "streaming_yes_count",
    "core_service_count",
    "avg_monthly_charge",
    "charge_delta",
    "monthly_charge_per_service",
    "total_charge_gap",
    "contract_payment_combo",
    "contract_internet_combo",
    "internet_payment_combo",
    "tenure_band",
    "tenure_contract_combo",
    "monthly_charge_band",
    "internet_security_gap",
    "is_month_to_month_fiber",
    "autopay_paperless_combo",
]
CATBOOST_SEARCH_PRESETS = [
    {
        "name": "catboost_balanced_depth6",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "depth": 6,
            "iterations": 1400,
            "learning_rate": 0.04,
            "l2_leaf_reg": 8.0,
            "subsample": 0.8,
        },
    },
    {
        "name": "catboost_weighted_depth6",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "depth": 6,
            "iterations": 1800,
            "learning_rate": 0.03,
            "l2_leaf_reg": 10.0,
            "random_strength": 0.75,
            "subsample": 0.85,
        },
    },
    {
        "name": "catboost_weighted_depth7",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "depth": 7,
            "iterations": 1800,
            "learning_rate": 0.03,
            "l2_leaf_reg": 11.0,
            "random_strength": 0.5,
            "subsample": 0.8,
        },
    },
    {
        "name": "catboost_ordered_depth6",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "boosting_type": "Ordered",
            "depth": 6,
            "iterations": 2000,
            "learning_rate": 0.03,
            "l2_leaf_reg": 8.0,
            "subsample": 0.8,
        },
    },
    {
        "name": "catboost_ordered_depth7",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "boosting_type": "Ordered",
            "depth": 7,
            "iterations": 2200,
            "learning_rate": 0.03,
            "l2_leaf_reg": 10.0,
            "random_strength": 0.5,
            "subsample": 0.8,
        },
    },
    {
        "name": "catboost_bayesian_depth6",
        "family": "catboost",
        "params": {
            "auto_class_weights": "Balanced",
            "bagging_temperature": 1.0,
            "bootstrap_type": "Bayesian",
            "depth": 6,
            "iterations": 1800,
            "learning_rate": 0.03,
            "l2_leaf_reg": 9.0,
            "random_strength": 0.75,
        },
    },
]
DEFAULT_SEARCH_CANDIDATE = CATBOOST_SEARCH_PRESETS[0]
SEARCH_CANDIDATES = [DEFAULT_SEARCH_CANDIDATE]


def build_feature_frame(
    raw_df: pd.DataFrame,
    id_columns: List[str],
    target_column: Optional[str] = None,
) -> pd.DataFrame:
    drop_columns = set(id_columns)
    if target_column is not None:
        drop_columns.add(target_column)
    feature_columns = [column for column in raw_df.columns if column not in drop_columns]
    feature_frame = raw_df[feature_columns].copy()
    return add_engineered_features(feature_frame)


def add_engineered_features(feature_frame: pd.DataFrame) -> pd.DataFrame:
    engineered_frame = feature_frame.copy()
    yes_indicator = lambda column: (engineered_frame[column].astype("string") == "Yes").fillna(False).astype(int)
    has_internet_service = (engineered_frame["InternetService"].astype("string") != "No").fillna(False).astype(int)
    has_phone_service = (engineered_frame["PhoneService"].astype("string") == "Yes").fillna(False).astype(int)

    engineered_frame["service_yes_count"] = sum(yes_indicator(column) for column in SERVICE_COUNT_COLUMNS)
    engineered_frame["protection_yes_count"] = sum(yes_indicator(column) for column in PROTECTION_COLUMNS)
    engineered_frame["streaming_yes_count"] = sum(yes_indicator(column) for column in STREAMING_COLUMNS)
    engineered_frame["core_service_count"] = (
        engineered_frame["service_yes_count"] + has_internet_service + has_phone_service
    )
    engineered_frame["avg_monthly_charge"] = engineered_frame["TotalCharges"] / engineered_frame["tenure"].clip(lower=1)
    engineered_frame["charge_delta"] = engineered_frame["MonthlyCharges"] - engineered_frame["avg_monthly_charge"]
    engineered_frame["monthly_charge_per_service"] = engineered_frame["MonthlyCharges"] / engineered_frame[
        "core_service_count"
    ].clip(lower=1)
    engineered_frame["total_charge_gap"] = (
        engineered_frame["TotalCharges"] - (engineered_frame["MonthlyCharges"] * engineered_frame["tenure"])
    )
    engineered_frame["contract_payment_combo"] = (
        engineered_frame["Contract"].astype("string") + "__" + engineered_frame["PaymentMethod"].astype("string")
    )
    engineered_frame["contract_internet_combo"] = (
        engineered_frame["Contract"].astype("string") + "__" + engineered_frame["InternetService"].astype("string")
    )
    engineered_frame["internet_payment_combo"] = (
        engineered_frame["InternetService"].astype("string") + "__" + engineered_frame["PaymentMethod"].astype("string")
    )
    engineered_frame["tenure_band"] = pd.cut(
        engineered_frame["tenure"],
        bins=[-1, 1, 6, 12, 24, 48, 72],
        labels=["0_1", "2_6", "7_12", "13_24", "25_48", "49_plus"],
    ).astype("string")
    engineered_frame["tenure_contract_combo"] = (
        engineered_frame["tenure_band"] + "__" + engineered_frame["Contract"].astype("string")
    )
    engineered_frame["monthly_charge_band"] = pd.cut(
        engineered_frame["MonthlyCharges"],
        bins=[-1, 35, 70, 90, 200],
        labels=["low", "mid", "high", "very_high"],
    ).astype("string")
    engineered_frame["internet_security_gap"] = (
        (engineered_frame["InternetService"].astype("string") == "Fiber optic")
        & (engineered_frame["OnlineSecurity"].astype("string") != "Yes")
    ).fillna(False).astype(int)
    engineered_frame["is_month_to_month_fiber"] = (
        (engineered_frame["Contract"].astype("string") == "Month-to-month")
        & (engineered_frame["InternetService"].astype("string") == "Fiber optic")
    ).fillna(False).astype(int)
    engineered_frame["autopay_paperless_combo"] = (
        engineered_frame["PaperlessBilling"].astype("string")
        + "__"
        + engineered_frame["PaymentMethod"].replace(
            {
                "Bank transfer (automatic)": "automatic",
                "Credit card (automatic)": "automatic",
                "Electronic check": "manual",
                "Mailed check": "manual",
            }
        ).astype("string")
    )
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


def prepare_catboost_features(
    train_features: pd.DataFrame,
    *other_feature_frames: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[pd.DataFrame], List[str], List[str]]:
    prepared_train = train_features.copy()
    prepared_others = [other_features.copy() for other_features in other_feature_frames]

    categorical_columns = infer_native_categorical_columns(prepared_train)
    numeric_columns = [column for column in prepared_train.columns if column not in categorical_columns]

    if numeric_columns:
        imputer = SimpleImputer(strategy="median")
        prepared_train[numeric_columns] = imputer.fit_transform(prepared_train[numeric_columns])
        for prepared_other in prepared_others:
            prepared_other[numeric_columns] = imputer.transform(prepared_other[numeric_columns])

    for column in categorical_columns:
        prepared_train[column] = prepared_train[column].astype("string").fillna("__missing__").astype(str)
        for prepared_other in prepared_others:
            prepared_other[column] = prepared_other[column].astype("string").fillna("__missing__").astype(str)

    return prepared_train, prepared_others, categorical_columns, numeric_columns


def build_catboost_model(params: Dict[str, Any]) -> CatBoostClassifier:
    model_params = {
        "allow_writing_files": False,
        "bootstrap_type": "Bernoulli",
        "eval_metric": "AUC",
        "loss_function": "Logloss",
        "od_type": "Iter",
        "od_wait": 80,
        "random_state": RANDOM_SEED,
        "thread_count": -1,
        "verbose": False,
    }
    model_params.update(params)
    return CatBoostClassifier(**model_params)


def evaluate_probabilities(probabilities: Sequence[float], target: pd.Series) -> Dict[str, float]:
    probability_array = np.asarray(probabilities, dtype=float)
    predictions = (probability_array >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probability_array)),
        "log_loss": float(log_loss(target, probability_array)),
        "accuracy": float(accuracy_score(target, predictions)),
    }


def build_outer_cv_splits(
    encoded_target: pd.Series,
    n_splits: int = OUTER_CV_SPLITS,
    random_seed: int = RANDOM_SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    placeholder = np.zeros(len(encoded_target))
    return [(train_idx, valid_idx) for train_idx, valid_idx in splitter.split(placeholder, encoded_target)]


def build_early_stop_split_indices(
    train_indices: np.ndarray,
    encoded_target: pd.Series,
    fold_index: int,
    validation_size: float = INNER_EVAL_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    train_target = encoded_target.iloc[train_indices]
    fit_indices, eval_indices = train_test_split(
        train_indices,
        test_size=validation_size,
        random_state=RANDOM_SEED + fold_index,
        stratify=train_target,
    )
    return np.asarray(fit_indices), np.asarray(eval_indices)


def summarize_fold_metrics(fold_results: List[Dict[str, Any]], scoring_method: str) -> Dict[str, Any]:
    roc_aucs = [fold["roc_auc"] for fold in fold_results]
    accuracies = [fold["accuracy"] for fold in fold_results]
    log_losses = [fold["log_loss"] for fold in fold_results]
    return {
        "accuracy": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies, ddof=0)),
        "fold_scores": fold_results,
        "log_loss": float(np.mean(log_losses)),
        "log_loss_std": float(np.std(log_losses, ddof=0)),
        "roc_auc": float(np.mean(roc_aucs)),
        "roc_auc_mean": float(np.mean(roc_aucs)),
        "roc_auc_std": float(np.std(roc_aucs, ddof=0)),
        "scoring_method": scoring_method,
    }


def summarize_candidate(
    candidate: Dict[str, Any],
    fold_results: List[Dict[str, Any]],
    scoring_method: str,
    feature_metadata: Dict[str, Any],
    selection_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    metrics = summarize_fold_metrics(fold_results, scoring_method)
    return {
        "family": candidate["family"],
        "feature_metadata": feature_metadata,
        "fold_scores": fold_results,
        "name": candidate["name"],
        "params": candidate["params"],
        "roc_auc_mean": metrics["roc_auc"],
        "roc_auc_std": metrics["roc_auc_std"],
        "selection_details": selection_details or {},
    }


def select_best_candidate(candidate_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(candidate_summaries, key=lambda summary: (summary["roc_auc_mean"], -summary["roc_auc_std"]))


def conservative_iteration_count(best_iteration_counts: List[int], params: Dict[str, Any]) -> int:
    if best_iteration_counts:
        return int(max(1, round(float(np.median(best_iteration_counts)))))
    return int(params.get("iterations", params.get("max_iter", 1)))


def catboost_categorical_feature_indices(feature_frame: pd.DataFrame, categorical_columns: List[str]) -> List[int]:
    return [feature_frame.columns.get_loc(column) for column in categorical_columns]


def best_iteration_from_model(model: CatBoostClassifier, params: Dict[str, Any]) -> int:
    best_iteration = int(model.get_best_iteration())
    if best_iteration >= 0:
        return best_iteration + 1
    return int(params["iterations"])


def evaluate_catboost_candidate_cv(
    candidate: Dict[str, Any],
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    fold_results: List[Dict[str, Any]] = []
    feature_metadata: Optional[Dict[str, Any]] = None
    best_iteration_counts: List[int] = []

    for fold_number, (train_indices, valid_indices) in enumerate(outer_splits, start=1):
        inner_train_indices, inner_eval_indices = build_early_stop_split_indices(
            train_indices,
            encoded_target,
            fold_number,
        )
        train_features = feature_frame.iloc[train_indices].reset_index(drop=True)
        valid_features = feature_frame.iloc[valid_indices].reset_index(drop=True)
        train_target = encoded_target.iloc[train_indices].reset_index(drop=True)
        valid_target = encoded_target.iloc[valid_indices].reset_index(drop=True)
        inner_train_features = feature_frame.iloc[inner_train_indices].reset_index(drop=True)
        inner_eval_features = feature_frame.iloc[inner_eval_indices].reset_index(drop=True)
        inner_train_target = encoded_target.iloc[inner_train_indices].reset_index(drop=True)
        inner_eval_target = encoded_target.iloc[inner_eval_indices].reset_index(drop=True)

        prepared_inner_train, prepared_frames, categorical_columns, numeric_columns = prepare_catboost_features(
            inner_train_features,
            inner_eval_features,
            valid_features,
        )
        prepared_inner_eval, prepared_valid = prepared_frames
        categorical_feature_indices = catboost_categorical_feature_indices(prepared_inner_train, categorical_columns)

        model = build_catboost_model(candidate["params"])
        model.fit(
            prepared_inner_train,
            inner_train_target,
            cat_features=categorical_feature_indices,
            eval_set=(prepared_inner_eval, inner_eval_target),
            use_best_model=True,
        )
        valid_probabilities = model.predict_proba(prepared_valid)[:, 1]

        best_iteration_count = best_iteration_from_model(model, candidate["params"])
        best_iteration_counts.append(best_iteration_count)

        if feature_metadata is None:
            feature_metadata = {
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
                "preprocessing": {
                    "categorical": "string_fill_missing_for_catboost_native_categories",
                    "numeric": "median_impute",
                },
            }

        fold_metrics = evaluate_probabilities(valid_probabilities, valid_target)
        fold_metrics.update(
            {
                "best_iteration": best_iteration_count - 1,
                "fold": fold_number,
                "scored_rows": int(len(valid_indices)),
                "train_rows": int(len(train_indices)),
            }
        )
        fold_results.append(fold_metrics)

    if feature_metadata is None:
        raise ValueError("HistGradientBoosting evaluation did not produce feature metadata")

    selection_details = {
        "conservative_iteration_count": conservative_iteration_count(best_iteration_counts, candidate["params"]),
        "fold_best_iteration_counts": best_iteration_counts,
    }
    return summarize_candidate(candidate, fold_results, "cv", feature_metadata, selection_details)


def evaluate_search_candidates_cv(
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    outer_splits = build_outer_cv_splits(encoded_target)
    candidate_summaries = [
        evaluate_catboost_candidate_cv(candidate, feature_frame, encoded_target, outer_splits)
        for candidate in SEARCH_CANDIDATES
    ]
    best_candidate = select_best_candidate(candidate_summaries)
    return best_candidate, candidate_summaries


def evaluate_search_candidates_holdout(
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    search_features, scored_features, search_target, scored_target = train_test_split(
        feature_frame,
        encoded_target,
        test_size=SCORED_HOLDOUT_SIZE,
        random_state=RANDOM_SEED,
        stratify=encoded_target,
    )
    search_features = search_features.reset_index(drop=True)
    scored_features = scored_features.reset_index(drop=True)
    search_target = search_target.reset_index(drop=True)
    scored_target = scored_target.reset_index(drop=True)

    candidate_summaries: List[Dict[str, Any]] = []
    for candidate in SEARCH_CANDIDATES:
        search_indices = np.arange(len(search_features))
        inner_search_indices, inner_eval_indices = build_early_stop_split_indices(
            search_indices,
            search_target,
            1,
        )
        inner_search_features = search_features.iloc[inner_search_indices].reset_index(drop=True)
        inner_eval_features = search_features.iloc[inner_eval_indices].reset_index(drop=True)
        inner_search_target = search_target.iloc[inner_search_indices].reset_index(drop=True)
        inner_eval_target = search_target.iloc[inner_eval_indices].reset_index(drop=True)

        prepared_search, prepared_frames, categorical_columns, numeric_columns = prepare_catboost_features(
            inner_search_features,
            inner_eval_features,
            scored_features,
        )
        prepared_eval, prepared_scored = prepared_frames
        categorical_feature_indices = catboost_categorical_feature_indices(prepared_search, categorical_columns)

        model = build_catboost_model(candidate["params"])
        model.fit(
            prepared_search,
            inner_search_target,
            cat_features=categorical_feature_indices,
            eval_set=(prepared_eval, inner_eval_target),
            use_best_model=True,
        )
        probabilities = model.predict_proba(prepared_scored)[:, 1]
        best_iteration_count = best_iteration_from_model(model, candidate["params"])
        fold_metrics = evaluate_probabilities(probabilities, scored_target)
        fold_metrics.update(
            {
                "best_iteration": best_iteration_count - 1,
                "fold": 1,
                "scored_rows": int(len(scored_features)),
                "train_rows": int(len(search_features)),
            }
        )
        candidate_summaries.append(
            summarize_candidate(
                candidate,
                [fold_metrics],
                "holdout",
                {
                    "categorical_columns": categorical_columns,
                    "numeric_columns": numeric_columns,
                    "preprocessing": {
                        "categorical": "string_fill_missing_for_catboost_native_categories",
                        "numeric": "median_impute",
                    },
                },
                {
                    "conservative_iteration_count": best_iteration_count,
                    "fold_best_iteration_counts": [best_iteration_count],
                },
            )
        )

    best_candidate = select_best_candidate(candidate_summaries)
    return best_candidate, candidate_summaries


def evaluate_candidates(
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
    selection_method: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if selection_method == "cv":
        return evaluate_search_candidates_cv(feature_frame, encoded_target)
    if selection_method == "holdout":
        return evaluate_search_candidates_holdout(feature_frame, encoded_target)
    raise ValueError(f"Unsupported selection method: {selection_method}")


def build_submission_frame(
    test_raw_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    probabilities: Sequence[float],
) -> Tuple[pd.DataFrame, str, List[str]]:
    prediction_column = sample_submission_df.columns[-1]
    submission_id_columns = list(sample_submission_df.columns[:-1])

    submission_df = sample_submission_df.copy()
    for column in submission_id_columns:
        if column not in test_raw_df.columns:
            raise ValueError(f"Submission id column '{column}' is missing from test.csv")
        submission_df[column] = test_raw_df[column].values

    submission_df[prediction_column] = np.asarray(probabilities, dtype=float)
    return submission_df, prediction_column, submission_id_columns


def train_submission_model(
    selected_candidate: Dict[str, Any],
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
    test_feature_frame: pd.DataFrame,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    prepared_train, prepared_frames, categorical_columns, _ = prepare_catboost_features(
        feature_frame,
        test_feature_frame,
    )
    prepared_test = prepared_frames[0]
    categorical_feature_indices = catboost_categorical_feature_indices(prepared_train, categorical_columns)
    submission_params = dict(selected_candidate["params"])
    submission_params["iterations"] = conservative_iteration_count(
        selected_candidate["selection_details"].get("fold_best_iteration_counts", []),
        submission_params,
    )
    model = build_catboost_model(submission_params)
    model.fit(prepared_train, encoded_target, cat_features=categorical_feature_indices)
    probabilities = model.predict_proba(prepared_test)[:, 1]
    return probabilities, {
        "family": "catboost",
        "name": selected_candidate["name"],
        "retrain_rows": int(len(feature_frame)),
        "submission_iteration_count": int(submission_params["iterations"]),
        "submission_preprocessing": {
            "categorical_columns": categorical_columns,
        },
    }


def run_model_iteration(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    target_column: str,
    id_columns: List[str],
    encoded_target: pd.Series,
    selection_method: str = "cv",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    feature_frame = build_feature_frame(train_df, id_columns=id_columns, target_column=target_column)
    test_feature_frame = build_feature_frame(test_df, id_columns=id_columns)

    selected_candidate, candidate_summaries = evaluate_candidates(feature_frame, encoded_target, selection_method)
    submission_probabilities, submission_metadata = train_submission_model(
        selected_candidate=selected_candidate,
        feature_frame=feature_frame,
        encoded_target=encoded_target,
        test_feature_frame=test_feature_frame,
    )
    submission_df, prediction_column, submission_id_columns = build_submission_frame(
        test_raw_df=test_df,
        sample_submission_df=sample_submission_df,
        probabilities=submission_probabilities,
    )

    metrics = summarize_fold_metrics(selected_candidate["fold_scores"], selection_method)
    result_payload = {
        "data_summary": {
            "id_columns": id_columns,
            "num_features": int(feature_frame.shape[1]),
            "num_rows": int(len(train_df)),
            "num_test_rows": int(len(test_df)),
            "outer_cv_splits": OUTER_CV_SPLITS if selection_method == "cv" else 1,
            "scored_holdout_size": SCORED_HOLDOUT_SIZE if selection_method == "holdout" else None,
            "target_column": target_column,
        },
        "metrics": metrics,
        "model": {
            "candidate_results": [
                {
                    "family": candidate["family"],
                    "name": candidate["name"],
                    "params": candidate["params"],
                    "roc_auc_mean": candidate["roc_auc_mean"],
                    "roc_auc_std": candidate["roc_auc_std"],
                    "selection_details": candidate["selection_details"],
                }
                for candidate in candidate_summaries
            ],
            "categorical_columns": selected_candidate["feature_metadata"]["categorical_columns"],
            "engineered_features": ENGINEERED_FEATURES,
            "family": selected_candidate["family"],
            "name": selected_candidate["name"],
            "numeric_columns": selected_candidate["feature_metadata"]["numeric_columns"],
            "params": selected_candidate["params"],
            "preprocessing": selected_candidate["feature_metadata"]["preprocessing"],
            "search": {
                "method": selection_method,
                "outer_cv_splits": OUTER_CV_SPLITS if selection_method == "cv" else 1,
                "selected_candidate": selected_candidate["name"],
                "selected_candidate_roc_auc_mean": selected_candidate["roc_auc_mean"],
                "selected_candidate_roc_auc_std": selected_candidate["roc_auc_std"],
            },
            "submission": submission_metadata,
        },
        "scoring_method": selection_method,
    }

    return (
        result_payload,
        {
            "prediction_column": prediction_column,
            "submission_df": submission_df,
            "submission_id_columns": submission_id_columns,
        },
    )

#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


RANDOM_SEED = 42
OUTER_CV_SPLITS = 3
SCORED_HOLDOUT_SIZE = 0.2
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
HIST_GRADIENT_BOOSTING_BASELINE = {
    "name": "hist_gb_baseline",
    "family": "hist_gradient_boosting",
    "params": {
        "early_stopping": True,
        "l2_regularization": 1.0,
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 100,
        "n_iter_no_change": 20,
        "validation_fraction": 0.1,
    },
}
SEARCH_CANDIDATES = [HIST_GRADIENT_BOOSTING_BASELINE]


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


def prepare_native_categorical_features(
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
        categories = sorted(
            {
                value
                for prepared_frame in [prepared_train, *prepared_others]
                for value in prepared_frame[column].astype("string").fillna("__missing__").tolist()
            }
        )
        prepared_train[column] = pd.Categorical(
            prepared_train[column].astype("string").fillna("__missing__"),
            categories=categories,
        )
        for prepared_other in prepared_others:
            prepared_other[column] = pd.Categorical(
                prepared_other[column].astype("string").fillna("__missing__"),
                categories=categories,
            )

    return prepared_train, prepared_others, categorical_columns, numeric_columns


def build_hist_gradient_boosting_model(params: Dict[str, Any]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        random_state=RANDOM_SEED,
        **params,
    )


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
    return int(params.get("max_iter", 1))


def evaluate_hist_gradient_boosting_candidate_cv(
    candidate: Dict[str, Any],
    feature_frame: pd.DataFrame,
    encoded_target: pd.Series,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    fold_results: List[Dict[str, Any]] = []
    feature_metadata: Optional[Dict[str, Any]] = None
    best_iteration_counts: List[int] = []

    for fold_number, (train_indices, valid_indices) in enumerate(outer_splits, start=1):
        train_features = feature_frame.iloc[train_indices].reset_index(drop=True)
        valid_features = feature_frame.iloc[valid_indices].reset_index(drop=True)
        train_target = encoded_target.iloc[train_indices].reset_index(drop=True)
        valid_target = encoded_target.iloc[valid_indices].reset_index(drop=True)

        prepared_train, prepared_frames, categorical_columns, numeric_columns = prepare_native_categorical_features(
            train_features,
            valid_features,
        )
        prepared_valid = prepared_frames[0]

        model = build_hist_gradient_boosting_model(candidate["params"])
        model.fit(prepared_train, train_target)
        valid_probabilities = model.predict_proba(prepared_valid)[:, 1]

        best_iteration_count = int(model.n_iter_)
        best_iteration_counts.append(best_iteration_count)

        if feature_metadata is None:
            feature_metadata = {
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
                "preprocessing": {
                    "categorical": "shared_pandas_categories_with_native_categorical_splits",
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
        evaluate_hist_gradient_boosting_candidate_cv(candidate, feature_frame, encoded_target, outer_splits)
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
        prepared_search, prepared_frames, categorical_columns, numeric_columns = prepare_native_categorical_features(
            search_features,
            scored_features,
        )
        prepared_scored = prepared_frames[0]

        model = build_hist_gradient_boosting_model(candidate["params"])
        model.fit(prepared_search, search_target)
        probabilities = model.predict_proba(prepared_scored)[:, 1]
        best_iteration_count = int(model.n_iter_)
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
                        "categorical": "shared_pandas_categories_with_native_categorical_splits",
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
    prepared_train, prepared_frames, categorical_columns, _ = prepare_native_categorical_features(
        feature_frame,
        test_feature_frame,
    )
    prepared_test = prepared_frames[0]
    submission_params = dict(selected_candidate["params"])
    submission_params["max_iter"] = conservative_iteration_count(
        selected_candidate["selection_details"].get("fold_best_iteration_counts", []),
        submission_params,
    )
    submission_params["early_stopping"] = False
    model = build_hist_gradient_boosting_model(submission_params)
    model.fit(prepared_train, encoded_target)
    probabilities = model.predict_proba(prepared_test)[:, 1]
    return probabilities, {
        "family": "hist_gradient_boosting",
        "name": selected_candidate["name"],
        "retrain_rows": int(len(feature_frame)),
        "submission_iteration_count": int(submission_params["max_iter"]),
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

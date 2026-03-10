#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
VALIDATION_SIZE = 0.2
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
    "avg_monthly_charge",
    "charge_delta",
    "contract_payment_combo",
    "tenure_band",
    "monthly_charge_band",
    "internet_security_gap",
    "is_month_to_month_fiber",
    "autopay_paperless_combo",
]
CATBOOST_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "iterations": 1500,
    "learning_rate": 0.03,
    "depth": 8,
    "l2_leaf_reg": 5.0,
    "min_data_in_leaf": 64,
    "random_strength": 0.5,
    "bagging_temperature": 0.0,
    "border_count": 254,
    "auto_class_weights": "Balanced",
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}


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

    engineered_frame["service_yes_count"] = sum(
        (engineered_frame[column].astype("string") == "Yes").astype(int) for column in SERVICE_COUNT_COLUMNS
    )
    engineered_frame["protection_yes_count"] = sum(
        (engineered_frame[column].astype("string") == "Yes").astype(int) for column in PROTECTION_COLUMNS
    )
    engineered_frame["streaming_yes_count"] = sum(
        (engineered_frame[column].astype("string") == "Yes").astype(int) for column in STREAMING_COLUMNS
    )
    engineered_frame["avg_monthly_charge"] = engineered_frame["TotalCharges"] / engineered_frame["tenure"].clip(lower=1)
    engineered_frame["charge_delta"] = engineered_frame["MonthlyCharges"] - engineered_frame["avg_monthly_charge"]
    engineered_frame["contract_payment_combo"] = (
        engineered_frame["Contract"].astype("string") + "__" + engineered_frame["PaymentMethod"].astype("string")
    )
    engineered_frame["tenure_band"] = pd.cut(
        engineered_frame["tenure"],
        bins=[-1, 1, 6, 12, 24, 48, 72],
        labels=["0_1", "2_6", "7_12", "13_24", "25_48", "49_plus"],
    ).astype("string")
    engineered_frame["monthly_charge_band"] = pd.cut(
        engineered_frame["MonthlyCharges"],
        bins=[-1, 35, 70, 90, 200],
        labels=["low", "mid", "high", "very_high"],
    ).astype("string")
    engineered_frame["internet_security_gap"] = (
        (engineered_frame["InternetService"].astype("string") == "Fiber optic")
        & (engineered_frame["OnlineSecurity"].astype("string") != "Yes")
    ).astype(int)
    engineered_frame["is_month_to_month_fiber"] = (
        (engineered_frame["Contract"].astype("string") == "Month-to-month")
        & (engineered_frame["InternetService"].astype("string") == "Fiber optic")
    ).astype(int)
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


def infer_categorical_columns(feature_frame: pd.DataFrame) -> List[str]:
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
    test_features: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    prepared_train = train_features.copy()
    prepared_test = test_features.copy()

    categorical_columns = infer_categorical_columns(prepared_train)
    numeric_columns = [column for column in prepared_train.columns if column not in categorical_columns]

    for column in categorical_columns:
        prepared_train[column] = prepared_train[column].astype("string").fillna("__missing__").astype(str)
        prepared_test[column] = prepared_test[column].astype("string").fillna("__missing__").astype(str)

    return prepared_train, prepared_test, categorical_columns, numeric_columns


def build_model() -> CatBoostClassifier:
    return CatBoostClassifier(**CATBOOST_PARAMS)


def evaluate_probabilities(
    probabilities: Any,
    target: pd.Series,
) -> Dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities)),
        "accuracy": float(accuracy_score(target, predictions)),
    }


def build_submission_frame(
    model: CatBoostClassifier,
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

    submission_df[prediction_column] = model.predict_proba(test_features)[:, 1]
    return submission_df, prediction_column, submission_id_columns


def run_model_iteration(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    target_column: str,
    id_columns: List[str],
    encoded_target: pd.Series,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    feature_frame = build_feature_frame(train_df, id_columns=id_columns, target_column=target_column)
    test_feature_frame = build_feature_frame(test_df, id_columns=id_columns)

    train_features, valid_features, train_target, valid_target = train_test_split(
        feature_frame,
        encoded_target,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=encoded_target,
    )
    train_prepared, valid_prepared, categorical_columns, numeric_columns = prepare_catboost_features(
        train_features=train_features,
        test_features=valid_features,
    )
    _, test_prepared, _, _ = prepare_catboost_features(
        train_features=train_features,
        test_features=test_feature_frame,
    )

    model = build_model()
    model.fit(
        train_prepared,
        train_target,
        cat_features=categorical_columns,
        eval_set=(valid_prepared, valid_target),
        use_best_model=True,
    )

    valid_probabilities = model.predict_proba(valid_prepared)[:, 1]
    metrics = evaluate_probabilities(valid_probabilities, valid_target)
    submission_df, prediction_column, submission_id_columns = build_submission_frame(
        model=model,
        test_raw_df=test_df,
        test_features=test_prepared,
        sample_submission_df=sample_submission_df,
    )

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
                "name": "catboost_classifier",
                "catboost": {
                    "name": "catboost_classifier",
                    "params": CATBOOST_PARAMS,
                    "best_iteration": int(model.get_best_iteration()),
                    "tree_count": int(model.tree_count_),
                },
                "preprocessing": {
                    "categorical": "string_fillna_for_native_catboost_categories",
                    "numeric": "raw_numeric_features_with_native_catboost_handling",
                },
                "engineered_features": ENGINEERED_FEATURES,
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
            },
        },
        {
            "model": model,
            "submission_df": submission_df,
            "prediction_column": prediction_column,
            "submission_id_columns": submission_id_columns,
        },
    )

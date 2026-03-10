#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
VALIDATION_SIZE = 0.2
MODEL_SELECTION_VALIDATION_SIZE = 0.15
BLEND_WEIGHTS = [1.0, 0.95, 0.9, 0.85, 0.8]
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
LOGISTIC_MODEL_PARAMS = {
    "C": 1000.0,
    "max_iter": 400,
    "solver": "saga",
}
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


def build_logistic_model(feature_frame: pd.DataFrame) -> Pipeline:
    categorical_columns = infer_native_categorical_columns(feature_frame)
    numeric_columns = [column for column in feature_frame.columns if column not in categorical_columns]

    return Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        (
                            "numeric",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            numeric_columns,
                        ),
                        (
                            "categorical",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="most_frequent")),
                                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                                ]
                            ),
                            categorical_columns,
                        ),
                    ]
                ),
            ),
            ("classifier", LogisticRegression(random_state=RANDOM_SEED, **LOGISTIC_MODEL_PARAMS)),
        ]
    )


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


def select_model_config(
    train_features: pd.DataFrame,
    train_target: pd.Series,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[Dict[str, float]]]:
    inner_train_features, inner_valid_features, inner_train_target, inner_valid_target = train_test_split(
        train_features,
        train_target,
        test_size=MODEL_SELECTION_VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=train_target,
    )
    inner_train_hist_features, inner_valid_hist_features, _, _ = prepare_native_categorical_features(
        train_features=inner_train_features,
        test_features=inner_valid_features,
    )

    best_config = DEFAULT_MODEL_CONFIG
    best_score = float("-inf")
    selection_results: List[Dict[str, Any]] = []
    for model_config in MODEL_CONFIGS:
        model = build_model(model_config)
        model.fit(inner_train_hist_features, inner_train_target)
        inner_score = float(roc_auc_score(inner_valid_target, model.predict_proba(inner_valid_hist_features)[:, 1]))
        selection_results.append(
            {
                "config": dict(model_config),
                "inner_roc_auc": inner_score,
            }
        )
        if inner_score > best_score:
            best_score = inner_score
            best_config = model_config

    selected_hist_model = build_model(best_config)
    selected_hist_model.fit(inner_train_hist_features, inner_train_target)
    hist_probabilities = selected_hist_model.predict_proba(inner_valid_hist_features)[:, 1]

    logistic_model = build_logistic_model(inner_train_features)
    logistic_model.fit(inner_train_features, inner_train_target)
    logistic_probabilities = logistic_model.predict_proba(inner_valid_features)[:, 1]

    best_blend_weight = 1.0
    best_blend_score = float("-inf")
    blend_selection_results: List[Dict[str, float]] = []
    for hist_weight in BLEND_WEIGHTS:
        blended_probabilities = (hist_weight * hist_probabilities) + (
            (1.0 - hist_weight) * logistic_probabilities
        )
        blended_score = float(roc_auc_score(inner_valid_target, blended_probabilities))
        blend_selection_results.append(
            {
                "hist_weight": hist_weight,
                "logistic_weight": 1.0 - hist_weight,
                "inner_roc_auc": blended_score,
            }
        )
        if blended_score > best_blend_score:
            best_blend_score = blended_score
            best_blend_weight = hist_weight

    return dict(best_config), selection_results, best_blend_weight, blend_selection_results


def build_submission_frame(
    hist_model: HistGradientBoostingClassifier,
    logistic_model: Pipeline,
    hist_weight: float,
    test_raw_df: pd.DataFrame,
    test_hist_features: pd.DataFrame,
    test_logistic_features: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, str, List[str]]:
    prediction_column = sample_submission_df.columns[-1]
    submission_id_columns = list(sample_submission_df.columns[:-1])

    submission_df = sample_submission_df.copy()
    for column in submission_id_columns:
        if column not in test_raw_df.columns:
            raise ValueError(f"Submission id column '{column}' is missing from test.csv")
        submission_df[column] = test_raw_df[column].values

    hist_probabilities = hist_model.predict_proba(test_hist_features)[:, 1]
    logistic_probabilities = logistic_model.predict_proba(test_logistic_features)[:, 1]
    probabilities = (hist_weight * hist_probabilities) + ((1.0 - hist_weight) * logistic_probabilities)
    submission_df[prediction_column] = probabilities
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
    train_hist_features, valid_hist_features, categorical_columns, numeric_columns = prepare_native_categorical_features(
        train_features=train_features,
        test_features=valid_features,
    )
    _, test_hist_feature_frame, _, _ = prepare_native_categorical_features(
        train_features=train_features,
        test_features=test_feature_frame,
    )

    selected_model_config, selection_results, hist_weight, blend_selection_results = select_model_config(
        train_features, train_target
    )
    hist_model = build_model(selected_model_config)
    hist_model.fit(train_hist_features, train_target)
    logistic_model = build_logistic_model(train_features)
    logistic_model.fit(train_features, train_target)
    hist_probabilities = hist_model.predict_proba(valid_hist_features)[:, 1]
    logistic_probabilities = logistic_model.predict_proba(valid_features)[:, 1]
    blended_probabilities = (hist_weight * hist_probabilities) + ((1.0 - hist_weight) * logistic_probabilities)
    metrics = evaluate_probabilities(blended_probabilities, valid_target)
    submission_df, prediction_column, submission_id_columns = build_submission_frame(
        hist_model=hist_model,
        logistic_model=logistic_model,
        hist_weight=hist_weight,
        test_raw_df=test_df,
        test_hist_features=test_hist_feature_frame,
        test_logistic_features=test_feature_frame,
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
                "name": "hist_gradient_boosting_logistic_blend",
                "blend": {
                    "hist_weight": hist_weight,
                    "logistic_weight": 1.0 - hist_weight,
                },
                "hist_gradient_boosting": {
                    "name": "hist_gradient_boosting",
                    "params": selected_model_config,
                },
                "logistic_regression": {
                    "name": "logistic_regression",
                    "params": LOGISTIC_MODEL_PARAMS,
                },
                "preprocessing": {
                    "categorical": "native categorical splits for hist gb + one_hot for logistic regression",
                    "numeric": "median_impute for hist gb + median_impute_and_standardize for logistic regression",
                },
                "engineered_features": ENGINEERED_FEATURES,
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
                "selection": {
                    "strategy": "single_inner_holdout_model_and_blend_selection",
                    "validation_size": MODEL_SELECTION_VALIDATION_SIZE,
                    "blend_candidate_results": blend_selection_results,
                    "candidate_results": selection_results,
                },
            },
        },
        {
            "hist_model": hist_model,
            "logistic_model": logistic_model,
            "hist_weight": hist_weight,
            "submission_df": submission_df,
            "prediction_column": prediction_column,
            "submission_id_columns": submission_id_columns,
        },
    )

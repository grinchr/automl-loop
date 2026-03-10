import unittest

import numpy as np
import pandas as pd

from experiment import encode_binary_target
from model import build_early_stop_split_indices, build_outer_cv_splits, run_model_iteration


def make_synthetic_telco_train(rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    indices = np.arange(rows)
    target = (indices % 2).astype(int)
    payment_methods = np.array(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
    )
    contracts = np.array(["Month-to-month", "One year", "Two year"])
    internet_services = np.array(["Fiber optic", "DSL", "No"])

    df = pd.DataFrame(
        {
            "id": indices + 1,
            "gender": np.where(indices % 3 == 0, "Female", "Male"),
            "SeniorCitizen": (indices % 5 == 0).astype(int),
            "Partner": np.where((indices + target) % 2 == 0, "Yes", "No"),
            "Dependents": np.where(indices % 4 == 0, "Yes", "No"),
            "tenure": 1 + (indices % 72),
            "PhoneService": np.where(indices % 7 == 0, "No", "Yes"),
            "MultipleLines": np.where(indices % 3 == 0, "Yes", "No"),
            "InternetService": internet_services[(indices + target) % len(internet_services)],
            "OnlineSecurity": np.where(target == 1, "No", "Yes"),
            "OnlineBackup": np.where(indices % 2 == 0, "Yes", "No"),
            "DeviceProtection": np.where(indices % 3 == 1, "Yes", "No"),
            "TechSupport": np.where(target == 1, "No", "Yes"),
            "StreamingTV": np.where(indices % 2 == 0, "Yes", "No"),
            "StreamingMovies": np.where(indices % 3 == 2, "Yes", "No"),
            "Contract": contracts[(indices + target) % len(contracts)],
            "PaperlessBilling": np.where(indices % 2 == 0, "Yes", "No"),
            "PaymentMethod": payment_methods[(indices + target) % len(payment_methods)],
            "MonthlyCharges": 25.0 + (indices % 15) * 4.5 + (target * 8.0),
            "TotalCharges": 30.0 + (1 + (indices % 72)) * (25.0 + (indices % 15) * 4.5),
            "Churn": target,
        }
    )
    df.loc[df.index[::11], "OnlineBackup"] = pd.NA
    df.loc[df.index[::13], "TotalCharges"] = np.nan
    return df


class HarnessTests(unittest.TestCase):
    def test_outer_cv_splits_are_deterministic(self) -> None:
        target = pd.Series(([0, 1] * 30))
        first = build_outer_cv_splits(target)
        second = build_outer_cv_splits(target)

        self.assertEqual(len(first), len(second))
        for (first_train, first_valid), (second_train, second_valid) in zip(first, second):
            self.assertTrue(np.array_equal(first_train, second_train))
            self.assertTrue(np.array_equal(first_valid, second_valid))

    def test_early_stop_rows_do_not_overlap_scored_rows(self) -> None:
        target = pd.Series(([0, 1] * 30))
        for fold_number, (train_indices, valid_indices) in enumerate(build_outer_cv_splits(target), start=1):
            fit_indices, early_stop_indices = build_early_stop_split_indices(train_indices, target, fold_number)

            self.assertTrue(set(fit_indices).isdisjoint(set(valid_indices)))
            self.assertTrue(set(early_stop_indices).isdisjoint(set(valid_indices)))
            self.assertTrue(set(fit_indices).isdisjoint(set(early_stop_indices)))
            self.assertEqual(sorted(np.concatenate([fit_indices, early_stop_indices]).tolist()), sorted(train_indices.tolist()))

    def test_result_schema_is_stable(self) -> None:
        train_df = make_synthetic_telco_train()
        test_df = train_df.drop(columns=["Churn"]).head(12).copy()
        sample_submission_df = pd.DataFrame({"id": test_df["id"], "Churn": np.zeros(len(test_df))})
        encoded_target = encode_binary_target(train_df["Churn"])

        payload, artifacts = run_model_iteration(
            train_df=train_df,
            test_df=test_df,
            sample_submission_df=sample_submission_df,
            target_column="Churn",
            id_columns=["id"],
            encoded_target=encoded_target,
            selection_method="cv",
        )

        self.assertIn("metrics", payload)
        self.assertIn("model", payload)
        self.assertEqual(payload["metrics"]["scoring_method"], "cv")
        self.assertEqual(len(payload["metrics"]["fold_scores"]), 5)
        self.assertIn("roc_auc_std", payload["metrics"])
        self.assertIn("candidate_results", payload["model"])
        self.assertEqual(list(artifacts["submission_df"].columns), ["id", "Churn"])
        self.assertEqual(len(artifacts["submission_df"]), len(test_df))

    def test_encode_binary_target_maps_common_labels(self) -> None:
        encoded = encode_binary_target(pd.Series(["Yes", "No", "true", "false", "1", "0"]))
        self.assertEqual(encoded.tolist(), [1, 0, 1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()

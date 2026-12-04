import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from econml.metalearners import XLearner
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    bootstrap_uplift_intervals,
    compute_decile_table,
    compute_uplift_metrics,
)
from src.history_segments import history_segment_matches_value
from src.model_bundle import MODEL_BUNDLE_VERSION
from src.model_compat import econml_lightgbm_array_compat
from src.preprocessing import encode_features

FEATURE_COLS = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
]
CONTROL_ARM = "No E-Mail"
CAMPAIGN_ARMS = {
    "mens_email": "Mens E-Mail",
    "womens_email": "Womens E-Mail",
}
VALID_SEGMENTS = {CONTROL_ARM, *CAMPAIGN_ARMS.values()}
VALID_FEATURE_CATEGORIES = {
    "history_segment": {
        "1) $0 - $100",
        "2) $100 - $200",
        "3) $200 - $350",
        "4) $350 - $500",
        "5) $500 - $750",
        "6) $750 - $1,000",
        "7) $1,000 +",
    },
    "zip_code": {"Urban", "Surburban", "Rural"},
    "channel": {"Web", "Phone", "Multichannel"},
}
HOLDOUT_SPLITS = 5
DEVELOPMENT_CV_SPLITS = 4
BOOTSTRAP_REPLICATES = 1000


def build_base_classifier() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=100,
        max_depth=3,
        num_leaves=7,
        min_child_samples=200,
        learning_rate=0.05,
        random_state=42,
        verbose=-1,
    )


def build_base_regressor() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=100,
        max_depth=3,
        num_leaves=7,
        min_child_samples=200,
        learning_rate=0.05,
        random_state=42,
        verbose=-1,
    )


def validate_training_data(df: pd.DataFrame) -> dict[str, int]:
    required = [*FEATURE_COLS, "segment", "visit"]
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if df.empty:
        raise ValueError("Dataset must contain at least one row.")
    if df[required].isna().any().any():
        missing = df[required].columns[df[required].isna().any()].tolist()
        raise ValueError(f"Required model columns contain missing values: {missing}")
    if not set(df["segment"].unique()).issubset(VALID_SEGMENTS):
        unknown = sorted(set(df["segment"].unique()) - VALID_SEGMENTS)
        raise ValueError(f"Unexpected campaign assignment labels: {unknown}")
    if set(df["segment"].unique()) != VALID_SEGMENTS:
        raise ValueError("Dataset must include control and both campaign arms.")
    if not df["visit"].isin([0, 1]).all():
        raise ValueError("The visit outcome must contain only 0 or 1.")

    for column in ("mens", "womens", "newbie"):
        if not df[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1.")
    for column in ("recency", "history"):
        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain only finite numeric values.")
    if not df["recency"].between(1, 12).all():
        raise ValueError("recency must be between 1 and 12 months.")
    if not (df["history"] >= 0).all():
        raise ValueError("history must be non-negative.")
    if not all(
        history_segment_matches_value(history, history_segment)
        for history, history_segment in zip(
            df["history"], df["history_segment"], strict=True
        )
    ):
        raise ValueError("history_segment must match the history spend band.")
    for column, valid_values in VALID_FEATURE_CATEGORIES.items():
        invalid = sorted(set(df[column].unique()) - valid_values)
        if invalid:
            raise ValueError(f"{column} contains unsupported values: {invalid}")

    return {
        "rows": int(len(df)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df[FEATURE_COLS].duplicated().sum()),
    }


def estimate_arm_effects(df: pd.DataFrame) -> list[dict[str, float | str]]:
    control = df.loc[df["segment"] == CONTROL_ARM, "visit"].to_numpy(dtype=float)
    results = []
    for arm_key, arm_label in CAMPAIGN_ARMS.items():
        treated = df.loc[df["segment"] == arm_label, "visit"].to_numpy(dtype=float)
        effect = float(treated.mean() - control.mean())
        standard_error = float(
            np.sqrt(
                treated.mean() * (1.0 - treated.mean()) / len(treated)
                + control.mean() * (1.0 - control.mean()) / len(control)
            )
        )
        results.append(
            {
                "campaign_arm": arm_key,
                "control_arm": CONTROL_ARM,
                "visit_rate": float(treated.mean()),
                "control_visit_rate": float(control.mean()),
                "absolute_effect": effect,
                "ci95_low": effect - 1.96 * standard_error,
                "ci95_high": effect + 1.96 * standard_error,
            }
        )
    return results


def _profile_group_ids(df: pd.DataFrame) -> np.ndarray:
    groups, _ = pd.MultiIndex.from_frame(df[FEATURE_COLS]).factorize(sort=True)
    return groups


def _grouped_holdout_indices(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    groups = _profile_group_ids(df)
    splitter = StratifiedGroupKFold(
        n_splits=HOLDOUT_SPLITS,
        shuffle=True,
        random_state=random_state,
    )
    return next(
        splitter.split(
            df[FEATURE_COLS],
            df["segment"].to_numpy(),
            groups=groups,
        )
    )


def _fit_pair_models(
    X: pd.DataFrame, y: np.ndarray, treatment: np.ndarray
) -> dict[str, Any]:
    control_indices = np.flatnonzero(treatment == 0)
    treated_indices = np.flatnonzero(treatment == 1)
    control_model = build_base_classifier().fit(
        X.iloc[control_indices], y[control_indices]
    )
    treated_model = build_base_classifier().fit(
        X.iloc[treated_indices], y[treated_indices]
    )

    x_learner = XLearner(
        models=build_base_regressor(),
        cate_models=build_base_regressor(),
        propensity_model=make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
    )
    with econml_lightgbm_array_compat():
        x_learner.fit(y, treatment, X=X)
    s_learner = build_base_classifier().fit(
        X.assign(treatment=treatment), y
    )
    return {
        "t_learner": {"m0": control_model, "m1": treated_model},
        "x_learner": x_learner,
        "s_learner": s_learner,
    }


def _predict_pair_models(models: dict[str, Any], X: pd.DataFrame) -> dict[str, np.ndarray]:
    t_models = models["t_learner"]
    with econml_lightgbm_array_compat():
        x_uplift = models["x_learner"].effect(X)
    s_model = models["s_learner"]
    s_uplift = (
        s_model.predict_proba(X.assign(treatment=1))[:, 1]
        - s_model.predict_proba(X.assign(treatment=0))[:, 1]
    )
    return {
        "t_learner": (
            t_models["m1"].predict_proba(X)[:, 1]
            - t_models["m0"].predict_proba(X)[:, 1]
        ),
        "x_learner": x_uplift,
        "s_learner": s_uplift,
    }


def train_pipeline(
    data_path: str = "data/hillstrom.csv",
) -> None:
    data_file = Path(data_path)
    if not data_file.is_absolute():
        data_file = PROJECT_ROOT / data_file

    df = pd.read_csv(data_file)
    data_quality = validate_training_data(df)
    X, feature_columns, column_mapping = encode_features(df[FEATURE_COLS])
    y = df["visit"].to_numpy(dtype=int)
    segment = df["segment"].to_numpy()
    profile_groups = _profile_group_ids(df)
    development_indices, holdout_indices = _grouped_holdout_indices(df)

    metric_rows: list[dict[str, Any]] = []
    holdout_metric_rows: list[dict[str, Any]] = []
    holdout_policy_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    decile_rows: list[pd.DataFrame] = []
    final_models: dict[str, Any] = {}

    for arm_key, arm_label in CAMPAIGN_ARMS.items():
        development_pair_indices = development_indices[
            np.isin(segment[development_indices], [CONTROL_ARM, arm_label])
        ]
        development_treatment = (
            segment[development_pair_indices] == arm_label
        ).astype(int)
        development_splitter = StratifiedGroupKFold(
            n_splits=DEVELOPMENT_CV_SPLITS,
            shuffle=True,
            random_state=17,
        )

        for fold, (train_local, validation_local) in enumerate(
            development_splitter.split(
                X.iloc[development_pair_indices],
                development_treatment,
                groups=profile_groups[development_pair_indices],
            ),
            start=1,
        ):
            train_indices = development_pair_indices[train_local]
            validation_indices = development_pair_indices[validation_local]
            train_treatment = (segment[train_indices] == arm_label).astype(int)
            validation_treatment = (
                segment[validation_indices] == arm_label
            ).astype(int)
            models = _fit_pair_models(
                X.iloc[train_indices],
                y[train_indices],
                train_treatment,
            )
            predictions = _predict_pair_models(
                models,
                X.iloc[validation_indices],
            )

            for model_name, scores in predictions.items():
                metrics = compute_uplift_metrics(
                    y[validation_indices], scores, validation_treatment
                )
                metric_rows.append(
                    {
                        "campaign_arm": arm_key,
                        "model": model_name,
                        "fold": fold,
                        "qini_auc": metrics["qini_auc"],
                        "auuc": metrics["auuc"],
                        "uplift_at_30": metrics["uplift_at_30"],
                    }
                )
        holdout_pair_indices = holdout_indices[
            np.isin(segment[holdout_indices], [CONTROL_ARM, arm_label])
        ]
        holdout_treatment = (segment[holdout_pair_indices] == arm_label).astype(int)
        final_models[arm_key] = _fit_pair_models(
            X.iloc[development_pair_indices],
            y[development_pair_indices],
            development_treatment,
        )
        holdout_predictions = _predict_pair_models(
            final_models[arm_key],
            X.iloc[holdout_pair_indices],
        )

        for model_name, scores in holdout_predictions.items():
            metrics = compute_uplift_metrics(
                y[holdout_pair_indices],
                scores,
                holdout_treatment,
            )
            intervals = bootstrap_uplift_intervals(
                y[holdout_pair_indices],
                scores,
                holdout_treatment,
                profile_groups[holdout_pair_indices],
                n_bootstrap=BOOTSTRAP_REPLICATES,
                random_state=42,
            )
            for policy_interval in intervals["policy_intervals"]:
                holdout_policy_rows.append(
                    {
                        "campaign_arm": arm_key,
                        "model": model_name,
                        **policy_interval,
                    }
                )
            holdout_metric_rows.append(
                {
                    "campaign_arm": arm_key,
                    "model": model_name,
                    "qini_auc": metrics["qini_auc"],
                    "auuc": metrics["auuc"],
                    "uplift_at_30": metrics["uplift_at_30"],
                    **intervals,
                }
            )
            deciles = compute_decile_table(
                y[holdout_pair_indices],
                scores,
                holdout_treatment,
            )
            deciles.insert(0, "campaign_arm", arm_key)
            deciles.insert(1, "model", model_name)
            decile_rows.append(deciles)

        output = df.iloc[holdout_pair_indices].copy()
        output["campaign_arm"] = arm_key
        output["t_binary"] = holdout_treatment
        output["t_uplift"] = holdout_predictions["t_learner"]
        output["x_uplift"] = holdout_predictions["x_learner"]
        output["s_uplift"] = holdout_predictions["s_learner"]
        prediction_rows.append(output)

    evaluation = pd.DataFrame(metric_rows)
    evaluation_summary = (
        evaluation.groupby(["campaign_arm", "model"])[
            ["qini_auc", "auuc", "uplift_at_30"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    evaluation_summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in evaluation_summary.columns
    ]
    holdout_evaluation = pd.DataFrame(holdout_metric_rows)
    arm_effects = estimate_arm_effects(df.iloc[development_indices])

    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(
        {
            "bundle_version": MODEL_BUNDLE_VERSION,
            "outcome": "visit",
            "x_learner_outcome_model": "lightgbm_regressor_binary_conditional_mean",
            "s_learner_outcome_model": "lightgbm_classifier_predict_proba",
            "feature_columns": feature_columns,
            "column_mapping": column_mapping,
            "campaign_arms": CAMPAIGN_ARMS,
            "models": final_models,
            "evaluation": evaluation.to_dict(orient="records"),
            "evaluation_summary": evaluation_summary.to_dict(orient="records"),
            "holdout_evaluation": holdout_evaluation.to_dict(orient="records"),
            "development_cv_folds": DEVELOPMENT_CV_SPLITS,
            "holdout_split_seed": 42,
            "validation_group": "exact pre-treatment feature profile",
            "arm_effects": arm_effects,
            "data_quality": data_quality,
        },
        artifacts_dir / "uplift_bundle.joblib",
    )

    pd.concat(prediction_rows).to_csv(
        artifacts_dir / "test_predictions.csv", index=False
    )
    evaluation.to_csv(artifacts_dir / "evaluation_runs.csv", index=False)
    evaluation_summary.to_csv(artifacts_dir / "evaluation_summary.csv", index=False)
    holdout_evaluation.to_csv(
        artifacts_dir / "holdout_evaluation.csv",
        columns=[
            "campaign_arm",
            "model",
            "qini_auc",
            "auuc",
            "uplift_at_30",
            "qini_auc_ci_low",
            "qini_auc_ci_high",
            "uplift_at_30_ci_low",
            "uplift_at_30_ci_high",
            "bootstrap_replicates",
        ],
        index=False,
    )
    pd.DataFrame(holdout_policy_rows).to_csv(
        artifacts_dir / "holdout_policy_intervals.csv",
        index=False,
    )
    pd.concat(decile_rows).to_csv(artifacts_dir / "decile_summary.csv", index=False)

    print("=== Development-only grouped cross-validation ===")
    print(evaluation_summary.to_string(index=False))
    print("=== Untouched grouped holdout with profile-bootstrap intervals ===")
    print(
        holdout_evaluation[
            [
                "campaign_arm",
                "model",
                "qini_auc",
                "qini_auc_ci_low",
                "qini_auc_ci_high",
                "uplift_at_30",
                "uplift_at_30_ci_low",
                "uplift_at_30_ci_high",
                "bootstrap_replicates",
            ]
        ].to_string(index=False)
    )
    print("=== Randomized campaign-arm effects on visit ===")
    print(pd.DataFrame(arm_effects).to_string(index=False))
    print(
        f"Data: {data_quality['rows']:,} rows; "
        f"{data_quality['exact_duplicate_rows']:,} exact duplicate rows retained."
    )
    print(
        f"Split: {len(development_indices):,} development rows, "
        f"{len(holdout_indices):,} final holdout rows; feature profiles do not cross."
    )
    print(f"Saved artifacts to {artifacts_dir}.")


if __name__ == "__main__":
    train_pipeline()

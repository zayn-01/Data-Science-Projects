"""
IEEE-CIS Fraud Detection — model training & calibration pipeline.

Trains an XGBoost classifier on the IEEE-CIS Fraud Detection dataset with:

* **Strict 3-way temporal split** (70% Train / 15% Validation / 15% Holdout Test)
  so early stopping, Optuna tuning, calibration, and threshold selection never
  leak into the final reported test metrics.
* **Native categorical splits** (``enable_categorical=True``) + native missingness.
* **Well-calibrated probabilities** via unweighted training (empirically better
  ROC-AUC, PR-AUC, F1, Brier, and LogLoss than ``scale_pos_weight=27.5``) plus
  Platt scaling fitted on the validation set.
* **Early stopping** (50 rounds) optimizing PR-AUC (``aucpr``).
* Comprehensive holdout test reporting: ROC-AUC, PR-AUC, Brier, LogLoss,
  confusion matrix, classification report, and gain feature importance.
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from src.features.build_features import (
    MODEL_FEATURES,
    RAW_FEATURES,
    engineer_ieee_features,
)

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths & tunables (all overridable via env vars) ──────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(ROOT_DIR / "models")))

EARLY_STOPPING_ROUNDS = int(os.getenv("EARLY_STOPPING_ROUNDS", "50"))
TRAIN_SPLIT_RATIO = float(os.getenv("TRAIN_SPLIT_RATIO", "0.70"))
VAL_SPLIT_RATIO = float(os.getenv("VAL_SPLIT_RATIO", "0.15"))
SHAP_BACKGROUND_SAMPLES = int(os.getenv("SHAP_BACKGROUND_SAMPLES", "1000"))


# ── Probability helpers ──────────────────────────────────────────────
def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities in (0, 1) cleanly to log-odds."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def apply_platt_calibration(
    probs: np.ndarray, coef: float, intercept: float
) -> np.ndarray:
    """Apply persisted Platt scaling parameters to raw predicted probabilities."""
    logits = _probs_to_logits(probs)
    scaled = coef * logits + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -50.0, 50.0)))


# ── Data loading ─────────────────────────────────────────────────────
def load_ieee_dataset(data_dir: Path) -> pd.DataFrame:
    """
    Load and merge IEEE-CIS transaction + identity tables.

    Performs a **left join** on ``TransactionID`` and sorts ascending by
    ``TransactionDT`` for leak-free temporal splitting.
    """
    tx_path = data_dir / "train_transaction.csv"
    id_path = data_dir / "train_identity.csv"

    use_tx_cols = ["TransactionID", "isFraud"] + [
        c for c in RAW_FEATURES if c != "DeviceType"
    ]
    logger.info("Loading transactions from %s", tx_path)
    tx = pd.read_csv(tx_path, usecols=use_tx_cols)

    logger.info("Loading identity records from %s", id_path)
    identity = pd.read_csv(id_path, usecols=["TransactionID", "DeviceType"])

    df = tx.merge(identity, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT").reset_index(drop=True)
    logger.info(
        "Dataset loaded: %d rows, fraud rate: %.2f%%",
        len(df),
        df["isFraud"].mean() * 100,
    )
    return df


def _default_params() -> dict:
    """Return default XGBoost parameters (unweighted for calibrated probabilities)."""
    return {
        "n_estimators": 800,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 2.0,
        "scale_pos_weight": 1.0,
        "enable_categorical": True,
        "eval_metric": "aucpr",
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "random_state": 42,
        "n_jobs": -1,
    }


def _run_optuna_tuning(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 25,
) -> dict:
    """Run Optuna hyper-parameter search optimizing validation PR-AUC."""
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.warning(
            "optuna is not installed — falling back to default parameters. "
            "Install with: pip install optuna"
        )
        return _default_params()

    logger.info("Running Optuna hyper-parameter search (%d trials)…", n_trials)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1000),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": 1.0,
            "enable_categorical": True,
            "eval_metric": "aucpr",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "random_state": 42,
            "n_jobs": -1,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=0)
        val_probs = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, val_probs)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_params
    best.update(
        {
            "scale_pos_weight": 1.0,
            "enable_categorical": True,
            "eval_metric": "aucpr",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "random_state": 42,
            "n_jobs": -1,
        }
    )
    logger.info("Best Optuna PR-AUC: %.4f", study.best_value)
    return best


def _select_optimal_f1_threshold(
    y_true: np.ndarray, probs: np.ndarray
) -> float:
    """Select the probability threshold that maximizes F1 on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / (
        precisions[:-1] + recalls[:-1] + 1e-8
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def temporal_backtest(
    data_dir: Path | None = None,
) -> dict:
    """Train on rolling earlier periods and score the next temporal window."""
    active_data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    df = load_ieee_dataset(active_data_dir)
    df = df.sort_values("TransactionDT").reset_index(drop=True)
    n_total = len(df)
    start_ratio = 0.50
    test_ratio = 0.10
    results = []

    for fold, train_ratio in enumerate(
        (start_ratio, 0.60, 0.70, 0.80),
        start=1,
    ):
        train_end = int(n_total * train_ratio)
        test_end = min(int(n_total * (train_ratio + test_ratio)), n_total)
        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]
        if len(test_df) == 0:
            continue

        X_train, mappings, stats = engineer_ieee_features(train_df)
        X_test, _, _ = engineer_ieee_features(
            test_df,
            category_mappings=mappings,
            feature_stats=stats,
        )
        y_train = train_df["isFraud"].to_numpy()
        y_test = test_df["isFraud"].to_numpy()
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        params = _default_params()
        params.pop("early_stopping_rounds", None)
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, verbose=0)
        probs = model.predict_proba(X_test)[:, 1]
        results.append(
            {
                "fold": fold,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "pr_auc": round(float(average_precision_score(y_test, probs)), 6),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 6),
            }
        )

    return {
        "strategy": "rolling_temporal_backtest",
        "folds": results,
        "mean_pr_auc": (
            round(float(np.mean([row["pr_auc"] for row in results])), 6)
            if results
            else 0.0
        ),
    }


def _bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_bootstrap: int = 200,
) -> dict:
    """Report percentile bootstrap intervals for holdout metrics."""
    rng = np.random.default_rng(42)
    metric_values = defaultdict(list)
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        sampled_y = y_true[indices]
        sampled_probs = probs[indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        sampled_preds = (sampled_probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            sampled_y, sampled_preds, labels=[0, 1]
        ).ravel()
        precision = float(tp / max(tp + fp, 1))
        recall = float(tp / max(tp + fn, 1))
        metric_values["roc_auc"].append(
            float(roc_auc_score(sampled_y, sampled_probs))
        )
        metric_values["pr_auc"].append(
            float(average_precision_score(sampled_y, sampled_probs))
        )
        metric_values["brier"].append(
            float(brier_score_loss(sampled_y, sampled_probs))
        )
        metric_values["accuracy"].append(
            float((tn + tp) / len(sampled_y))
        )
        metric_values["precision"].append(precision)
        metric_values["recall"].append(recall)
        metric_values["f1"].append(
            float((2 * precision * recall) / max(precision + recall, 1e-8))
        )

    def interval(values: list[float]) -> dict:
        if not values:
            return {"lower": 0.0, "upper": 0.0}
        lower, upper = np.percentile(values, [2.5, 97.5])
        return {"lower": round(float(lower), 6), "upper": round(float(upper), 6)}

    return {
        name: interval(values) for name, values in metric_values.items()
    }


def train(
    use_tuning: bool = False,
    data_dir: Path | None = None,
    model_dir: Path | None = None,
) -> dict:
    """
    Execute the full 3-way temporal training, calibration, and evaluation pipeline.

    Parameters
    ----------
    use_tuning : bool
        If ``True``, run Optuna hyper-parameter tuning on the validation set.
    data_dir : Path, optional
        Override ``DATA_DIR`` (useful for testing).
    model_dir : Path, optional
        Override ``MODEL_DIR`` (useful for testing).

    Returns
    -------
    dict
        Complete metadata written to ``metadata.json``.
    """
    active_data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    active_model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    if EARLY_STOPPING_ROUNDS <= 0:
        raise ValueError("EARLY_STOPPING_ROUNDS must be greater than 0")
    if (
        not np.isfinite(TRAIN_SPLIT_RATIO)
        or not np.isfinite(VAL_SPLIT_RATIO)
        or TRAIN_SPLIT_RATIO <= 0.0
        or VAL_SPLIT_RATIO <= 0.0
        or TRAIN_SPLIT_RATIO + VAL_SPLIT_RATIO >= 1.0
    ):
        raise ValueError(
            "TRAIN_SPLIT_RATIO and VAL_SPLIT_RATIO must be positive and sum to less than 1"
        )
    active_model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("IEEE-CIS Fraud Detection — Training & Calibration Pipeline")
    logger.info("=" * 60)

    df = load_ieee_dataset(active_data_dir)

    # ── 3-way temporal split (Train / Val / Holdout Test) ────────────
    n_total = len(df)
    train_end = int(n_total * TRAIN_SPLIT_RATIO)
    val_end = int(n_total * (TRAIN_SPLIT_RATIO + VAL_SPLIT_RATIO))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(
        "3-way temporal split: train=%d | val=%d | test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    X_train, cat_mappings, feature_stats = engineer_ieee_features(train_df)
    y_train = train_df["isFraud"].values

    X_val, _, _ = engineer_ieee_features(
        val_df, category_mappings=cat_mappings, feature_stats=feature_stats
    )
    y_val = val_df["isFraud"].values

    X_test, _, _ = engineer_ieee_features(
        test_df, category_mappings=cat_mappings, feature_stats=feature_stats
    )
    y_test = test_df["isFraud"].values

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    imbalance_ratio = float(neg_count / max(pos_count, 1))
    logger.info(
        "Train class balance: %d legit / %d fraud (ratio=%.1f:1)",
        neg_count,
        pos_count,
        imbalance_ratio,
    )

    # ── Fit XGBoost with early stopping on Val ───────────────────────
    params = (
        _run_optuna_tuning(X_train, y_train, X_val, y_val)
        if use_tuning
        else _default_params()
    )
    model = xgb.XGBClassifier(**params)
    logger.info(
        "Training XGBoost (early_stopping_rounds=%d, eval_metric=%s)…",
        EARLY_STOPPING_ROUNDS,
        params["eval_metric"],
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

    best_iter = int(getattr(model, "best_iteration", params["n_estimators"]))
    logger.info("Best iteration: %d / %d", best_iter, params["n_estimators"])

    # ── Platt calibration + threshold selection on Validation ────────
    val_raw_probs = model.predict_proba(X_val)[:, 1]
    val_logits = _probs_to_logits(val_raw_probs).reshape(-1, 1)

    if len(np.unique(y_val)) > 1:
        calibrator = LogisticRegression(C=1.0, max_iter=1000)
        calibrator.fit(val_logits, y_val)
        platt_coef = float(calibrator.coef_[0][0])
        platt_intercept = float(calibrator.intercept_[0])
    else:
        platt_coef = 1.0
        platt_intercept = 0.0

    val_cal_probs = apply_platt_calibration(
        val_raw_probs, platt_coef, platt_intercept
    )
    optimal_threshold = _select_optimal_f1_threshold(y_val, val_cal_probs)
    val_roc_auc = (
        float(roc_auc_score(y_val, val_cal_probs))
        if len(np.unique(y_val)) > 1
        else 0.0
    )
    logger.info(
        "Platt calibration: coef=%.4f, intercept=%.4f | Optimal F1 threshold=%.4f",
        platt_coef,
        platt_intercept,
        optimal_threshold,
    )

    # ── Unbiased Evaluation on Held-Out Test Split ───────────────────
    test_raw_probs = model.predict_proba(X_test)[:, 1]
    test_cal_probs = apply_platt_calibration(
        test_raw_probs, platt_coef, platt_intercept
    )
    test_preds = (test_cal_probs >= optimal_threshold).astype(int)

    if len(np.unique(y_test)) > 1:
        test_roc_auc = float(roc_auc_score(y_test, test_cal_probs))
        test_pr_auc = float(average_precision_score(y_test, test_cal_probs))
        test_brier = float(brier_score_loss(y_test, test_cal_probs))
        test_logloss = float(log_loss(y_test, test_cal_probs))
    else:
        test_roc_auc = test_pr_auc = test_brier = test_logloss = 0.0

    cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    test_precision = float(tp / max(tp + fp, 1))
    test_recall = float(tp / max(tp + fn, 1))
    test_f1 = float(
        (2.0 * test_precision * test_recall)
        / max(test_precision + test_recall, 1e-8)
    )
    test_accuracy = float((tn + tp) / max(tn + fp + fn + tp, 1))
    bootstrap_intervals = _bootstrap_metrics(
        y_test,
        test_cal_probs,
        optimal_threshold,
        n_bootstrap=int(os.getenv("BOOTSTRAP_SAMPLES", "200")),
    )

    logger.info("Holdout Test ROC-AUC : %.4f", test_roc_auc)
    logger.info("Holdout Test PR-AUC  : %.4f", test_pr_auc)
    logger.info("Holdout Test Brier   : %.4f", test_brier)
    logger.info("Holdout Test LogLoss : %.4f", test_logloss)
    logger.info(
        "Holdout Test Precision=%.4f | Recall=%.4f | F1=%.4f",
        test_precision,
        test_recall,
        test_f1,
    )
    logger.info("Holdout Confusion Matrix:\n%s", cm)
    logger.info(
        "Classification Report:\n%s",
        classification_report(
            y_test, test_preds, labels=[0, 1], target_names=["Legit", "Fraud"], zero_division=0
        ),
    )

    importance = dict(zip(MODEL_FEATURES, model.feature_importances_))
    importance_sorted = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)
    )
    logger.info("Top 10 Features (gain):")
    for feat, imp in list(importance_sorted.items())[:10]:
        logger.info("  %-32s %.4f", feat, imp)

    # ── Persist artifacts ────────────────────────────────────────────
    model.save_model(str(active_model_dir / "xgb_fraud.json"))

    # Optional offline SHAP explainer using tree_path_dependent (handles NaNs & categoricals)
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        joblib.dump(explainer, active_model_dir / "shap_explainer.pkl")
    except Exception as exc:
        logger.warning("Skipping shap_explainer.pkl export: %s", exc)

    metadata = {
        "dataset": "IEEE-CIS Fraud Detection",
        "model_version": "2.2.0",
        "feature_names": MODEL_FEATURES,
        "category_mappings": cat_mappings,
        "feature_stats": feature_stats,
        "calibration": {
            "method": "platt",
            "coef": round(platt_coef, 6),
            "intercept": round(platt_intercept, 6),
        },
        "optimal_threshold": round(optimal_threshold, 6),
        "validation_roc_auc": round(val_roc_auc, 4),
        "test_roc_auc": round(test_roc_auc, 4),
        "test_pr_auc": round(test_pr_auc, 4),
        "test_brier_score": round(test_brier, 4),
        "test_log_loss": round(test_logloss, 4),
        "test_precision": round(test_precision, 4),
        "test_recall": round(test_recall, 4),
        "test_f1": round(test_f1, 4),
        "test_accuracy": round(test_accuracy, 6),
        "bootstrap_95pct": bootstrap_intervals,
        "confusion_matrix": cm.tolist(),
        "feature_importance": {
            k: round(float(v), 4) for k, v in importance_sorted.items()
        },
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "best_iteration": best_iter,
    }
    with open(active_model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("All artifacts saved to %s", active_model_dir)
    logger.info("=" * 60)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train & calibrate the IEEE-CIS fraud-detection model"
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyper-parameter search before training",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run rolling temporal holdout backtests instead of a single full run",
    )
    args = parser.parse_args()
    if args.backtest:
        backtest_results = temporal_backtest()
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_DIR / "temporal_backtest.json", "w", encoding="utf-8") as f:
            json.dump(backtest_results, f, indent=2)
        print(json.dumps(backtest_results, indent=2))
    else:
        train(use_tuning=args.tune)

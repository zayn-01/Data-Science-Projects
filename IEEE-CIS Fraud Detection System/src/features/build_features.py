"""
IEEE-CIS feature engineering pipeline.

Transforms raw IEEE-CIS transaction + identity fields into model-ready features.
Supports consistent categorical vocabularies and unsupervised training-set
group statistics between training and inference via persisted artifacts.

Key design guarantees
---------------------
* **Case-normalized domain flags**: ``ProductCD`` and ``DeviceType`` are
  trimmed and lowercased *before* computing ``is_high_risk_product`` and
  ``has_device_type`` so casing differences cannot cause train/serving skew.
* **Native missingness & categoricals**: Numeric columns preserve ``np.nan``
  (instead of arbitrary ``-1`` sentinels) so XGBoost uses learned optimal
  missing-value branches; categoricals use ordered ``pd.Categorical`` dtypes
  for XGBoost native categorical splitting (``enable_categorical=True``).
* **Zero target leakage**: Card/address/email frequencies and ``card1`` amount
  mean/std statistics are computed purely from training inputs (no target
  encoding) using fast vectorized pandas operations.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Column definitions ───────────────────────────────────────────────
RAW_FEATURES = [
    "TransactionAmt",
    "TransactionDT",
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "addr1",
    "P_emaildomain",
    "DeviceType",
    "C1",
    "C13",
    "D1",
]

NUMERIC_NULLABLE_COLS = ["card1", "addr1", "C1", "C13", "D1"]

CATEGORICAL_COLS = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "DeviceType",
]

MODEL_FEATURES = [
    "TransactionAmt",
    "TransactionAmt_log",
    "TransactionAmt_decimal",
    "is_round_amount",
    "relative_hour_cycle",
    "relative_day_cycle",
    "relative_hour_sin",
    "relative_hour_cos",
    "relative_day_sin",
    "relative_day_cos",
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "addr1",
    "P_emaildomain",
    "DeviceType",
    "C1",
    "C13",
    "D1",
    "D1_missing",
    "addr1_missing",
    "is_high_risk_product",
    "has_device_type",
    "C1_to_C13_ratio",
    "Amt_per_C1",
    "Amt_per_C13",
    "card1_freq",
    "addr1_freq",
    "P_emaildomain_freq",
    "card1_amt_mean",
    "TransactionAmt_zscore_card1",
    "TransactionAmt_to_card1_mean",
]

_EMPTY_STRINGS = {"", "nan", "none", "<na>", "null"}


def _clean_cat_series(series: pd.Series) -> pd.Series:
    """Normalize a raw categorical series to lowercase strings with ``unknown``."""
    cleaned = series.fillna("unknown").astype(str).str.strip().str.lower()
    return cleaned.where(~cleaned.isin(_EMPTY_STRINGS), "unknown")


def _numeric_id_keys(series: pd.Series) -> pd.Series:
    """Vectorized conversion of numeric IDs (e.g. card1, addr1) to string keys."""
    return (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .round()
        .astype("Int64")
        .astype(str)
    )


def _fit_feature_stats(
    data: pd.DataFrame, amt: pd.Series, email_clean: pd.Series
) -> dict:
    """Compute unsupervised frequency and ``card1`` amount stats on train data."""
    n_rows = max(len(data), 1)
    global_amt_mean = float(amt.mean()) if len(amt) else 0.0
    global_amt_std = float(max(amt.std(ddof=0), 1.0)) if len(amt) else 1.0

    c1_keys = _numeric_id_keys(data["card1"])
    a1_keys = _numeric_id_keys(data["addr1"])

    c1_df = pd.DataFrame({"key": c1_keys, "amt": amt})
    c1_df = c1_df[c1_df["key"] != "<NA>"]
    c1_grp = c1_df.groupby("key")["amt"].agg(["count", "mean", "std"])
    c1_grp["std"] = c1_grp["std"].fillna(global_amt_std).clip(lower=1.0)

    a1_valid = a1_keys[a1_keys != "<NA>"]
    a1_freq = (a1_valid.value_counts() / n_rows).to_dict()
    email_freq = (email_clean.value_counts() / n_rows).to_dict()

    return {
        "global_amt_mean": round(global_amt_mean, 4),
        "global_amt_std": round(global_amt_std, 4),
        "card1_freq": {str(k): round(float(v) / n_rows, 8) for k, v in c1_grp["count"].items()},
        "card1_amt_mean": {str(k): round(float(v), 4) for k, v in c1_grp["mean"].items()},
        "card1_amt_std": {str(k): round(float(v), 4) for k, v in c1_grp["std"].items()},
        "addr1_freq": {str(k): round(float(v), 8) for k, v in a1_freq.items()},
        "P_emaildomain_freq": {str(k): round(float(v), 8) for k, v in email_freq.items()},
    }


def engineer_ieee_features(
    df: pd.DataFrame,
    category_mappings: dict | None = None,
    feature_stats: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    Transform raw IEEE-CIS fields into model-ready features.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe containing the columns listed in :pydata:`RAW_FEATURES`.
    category_mappings : dict, optional
        Pre-fitted categorical vocabularies from training. When ``None``,
        vocabularies are learned from ``df`` (training mode).
    feature_stats : dict, optional
        Pre-fitted unsupervised frequency & card-amount statistics from
        training. When ``None`` in training mode, computed from ``df``; if
        ``category_mappings`` is provided without ``feature_stats``, falls back
        to neutral defaults for backward compatibility.

    Returns
    -------
    tuple[pd.DataFrame, dict, dict]
        ``(X_features, category_mappings, feature_stats)``
    """
    data = df.copy()
    logger.debug("Engineering features for %d rows", len(data))

    # ── Normalize key strings BEFORE domain flag extraction ──────────
    prod_clean = _clean_cat_series(data["ProductCD"])
    dev_clean = _clean_cat_series(data["DeviceType"])
    email_clean = _clean_cat_series(data["P_emaildomain"])

    data["is_high_risk_product"] = prod_clean.isin(["c", "s", "h"]).astype(int)
    data["has_device_type"] = (dev_clean != "unknown").astype(int)

    # ── Numeric amount & time features ───────────────────────────────
    amt = (
        pd.to_numeric(data["TransactionAmt"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    data["TransactionAmt"] = amt
    data["TransactionAmt_log"] = np.log1p(amt)
    data["TransactionAmt_decimal"] = (amt - np.floor(amt)).round(4)
    data["is_round_amount"] = (data["TransactionAmt_decimal"] == 0).astype(int)

    dt = (
        pd.to_numeric(data["TransactionDT"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    hour = ((dt // 3600) % 24).astype(int)
    day = ((dt // 86400) % 7).astype(int)
    data["relative_hour_cycle"] = hour
    data["relative_day_cycle"] = day
    data["relative_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    data["relative_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    data["relative_day_sin"] = np.sin(2.0 * np.pi * day / 7.0)
    data["relative_day_cos"] = np.cos(2.0 * np.pi * day / 7.0)

    # ── Preserve np.nan for native XGBoost missing-value routing ─────
    for col in NUMERIC_NULLABLE_COLS:
        data[col] = (
            pd.to_numeric(data[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .astype(float)
        )

    data["D1_missing"] = data["D1"].isna().astype(int)
    data["addr1_missing"] = data["addr1"].isna().astype(int)

    # Ratios safely propagate np.nan when C1/C13 are missing
    c1_pos = data["C1"].clip(lower=0.0)
    c13_pos = data["C13"].clip(lower=0.0)
    data["C1_to_C13_ratio"] = c1_pos / (c13_pos + 1.0)
    data["Amt_per_C1"] = amt / (c1_pos + 1.0)
    data["Amt_per_C13"] = amt / (c13_pos + 1.0)

    # ── Categorical vocabularies (training vs. inference) ────────────
    is_training_mode = category_mappings is None
    if is_training_mode:
        category_mappings = {}
        for col in CATEGORICAL_COLS:
            cleaned = _clean_cat_series(data[col])
            uniques = sorted(cleaned.unique().tolist())
            if "unknown" not in uniques:
                uniques.append("unknown")
            category_mappings[col] = {val: idx for idx, val in enumerate(uniques)}

    for col in CATEGORICAL_COLS:
        cats = list(category_mappings[col].keys())
        if "unknown" not in cats:
            cats.append("unknown")
        cleaned = _clean_cat_series(data[col])
        cleaned = cleaned.where(cleaned.isin(cats), "unknown")
        data[col] = pd.Categorical(cleaned, categories=cats)

    # ── Unsupervised frequencies & card1 amount stats ────────────────
    if feature_stats is None:
        if is_training_mode:
            feature_stats = _fit_feature_stats(data, amt, email_clean)
        else:
            feature_stats = {
                "global_amt_mean": float(amt.mean()) if len(amt) else 0.0,
                "global_amt_std": 1.0,
                "card1_freq": {},
                "card1_amt_mean": {},
                "card1_amt_std": {},
                "addr1_freq": {},
                "P_emaildomain_freq": {},
            }

    card1_keys = _numeric_id_keys(data["card1"])
    addr1_keys = _numeric_id_keys(data["addr1"])

    data["card1_freq"] = (
        card1_keys.map(feature_stats.get("card1_freq", {})).fillna(0.0).astype(float)
    )
    data["addr1_freq"] = (
        addr1_keys.map(feature_stats.get("addr1_freq", {})).fillna(0.0).astype(float)
    )
    data["P_emaildomain_freq"] = (
        email_clean.map(feature_stats.get("P_emaildomain_freq", {}))
        .fillna(0.0)
        .astype(float)
    )

    g_mean = float(feature_stats.get("global_amt_mean", 0.0))
    g_std = max(float(feature_stats.get("global_amt_std", 1.0)), 1.0)
    c1_mean = (
        card1_keys.map(feature_stats.get("card1_amt_mean", {}))
        .fillna(g_mean)
        .astype(float)
    )
    c1_std = (
        card1_keys.map(feature_stats.get("card1_amt_std", {}))
        .fillna(g_std)
        .clip(lower=1.0)
        .astype(float)
    )
    data["card1_amt_mean"] = c1_mean
    data["TransactionAmt_zscore_card1"] = (amt - c1_mean) / c1_std
    data["TransactionAmt_to_card1_mean"] = amt / np.maximum(c1_mean, 1.0)

    return data[MODEL_FEATURES], category_mappings, feature_stats

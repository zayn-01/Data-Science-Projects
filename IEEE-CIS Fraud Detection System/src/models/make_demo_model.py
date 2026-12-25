"""
Train a small demo model on randomly generated data.

The real model and its metadata are derived from Kaggle competition data, so
they are not published in this repository. This script creates stand-in
artifacts so that the tests, API, and Docker build work without that data.
Its predictions and metrics are meaningless.

Usage: ``python -m src.models.make_demo_model``
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.train import MODEL_DIR, train


def make_synthetic_tables(
    n_rows: int = 4000, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return random transaction and identity tables with the expected columns."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n_rows + 1)
    product = rng.choice(["W", "C", "H", "S", "R"], size=n_rows)
    fraud_rate = np.where(product == "C", 0.25, 0.05)
    transactions = pd.DataFrame(
        {
            "TransactionID": ids,
            "isFraud": rng.binomial(1, fraud_rate),
            "TransactionAmt": rng.uniform(5.0, 600.0, size=n_rows).round(2),
            "TransactionDT": 86400 + ids * 600,
            "ProductCD": product,
            "card1": rng.integers(1000, 1200, size=n_rows),
            "card4": rng.choice(["visa", "mastercard", None], size=n_rows),
            "card6": rng.choice(["debit", "credit"], size=n_rows),
            "addr1": rng.choice([100.0, 200.0, 300.0, np.nan], size=n_rows),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n_rows),
            "C1": rng.integers(1, 10, size=n_rows).astype(float),
            "C13": rng.integers(1, 20, size=n_rows).astype(float),
            "D1": rng.choice([0.0, 10.0, 50.0, np.nan], size=n_rows),
        }
    )
    identity_ids = ids[::2]
    identity = pd.DataFrame(
        {
            "TransactionID": identity_ids,
            "DeviceType": rng.choice(["desktop", "mobile"], size=len(identity_ids)),
        }
    )
    return transactions, identity


def make_demo_model(model_dir: Path = MODEL_DIR, force: bool = False) -> dict:
    """Train on synthetic data, never replacing an existing model by accident."""
    model_dir = Path(model_dir)
    existing = [
        name
        for name in ("xgb_fraud.json", "metadata.json")
        if (model_dir / name).exists()
    ]
    if existing and not force:
        raise SystemExit(
            f"{model_dir} already contains {', '.join(existing)}. "
            "Use --force to replace the existing model with the demo model."
        )

    transactions, identity = make_synthetic_tables()
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        transactions.to_csv(data_dir / "train_transaction.csv", index=False)
        identity.to_csv(data_dir / "train_identity.csv", index=False)
        metadata = train(data_dir=data_dir, model_dir=model_dir)

    metadata["dataset"] = "SYNTHETIC DEMO DATA - metrics are not meaningful"
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing model"
    )
    make_demo_model(force=parser.parse_args().force)

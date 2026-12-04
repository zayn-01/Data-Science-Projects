from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def encode_features(
    frame: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
    column_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    if feature_columns is None:
        dummy = pd.get_dummies(frame, dtype=int)
        mapping: dict[str, str] = {}
        stable: dict[str, int] = {}

        for raw_name in dummy.columns:
            safe_name = f"feature_{len(stable)}"
            mapping[str(raw_name)] = safe_name
            stable[safe_name] = 1

        encoded = dummy.rename(columns=mapping)
        return encoded, list(encoded.columns), mapping

    mapping = column_mapping or {}
    dummy = pd.get_dummies(frame, dtype=int)
    encoded = dummy.rename(columns=mapping)
    return (
        encoded.reindex(columns=list(feature_columns), fill_value=0),
        list(feature_columns),
        mapping,
    )

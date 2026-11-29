import pandas as pd


def dataframe_to_records(dataframe: pd.DataFrame) -> list[dict]:
    """Convert dataframe rows to JSON-compatible records, preserving nulls."""
    return dataframe.astype(object).where(pd.notna(dataframe), None).to_dict(
        orient="records"
    )

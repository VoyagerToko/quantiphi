from __future__ import annotations

from pathlib import Path

import pandas as pd


def clean_employee_data(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    unnamed_columns = [column for column in cleaned.columns if column.startswith("Unnamed:")]
    if unnamed_columns:
        cleaned = cleaned.drop(columns=unnamed_columns)

    for column in cleaned.columns:
        series = cleaned[column]
        if pd.api.types.is_object_dtype(series) and "Date" in column:
            sample = series.dropna().astype(str).head(25)
            if not sample.empty:
                date_likeness = sample.str.contains(r"\d{4}[-/]\d{2}[-/]\d{2}", regex=True).mean()
                if date_likeness >= 0.5:
                    cleaned[column] = pd.to_datetime(series, errors="coerce")
                    continue

        if pd.api.types.is_object_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().mean() >= 0.9:
                cleaned[column] = numeric

    return cleaned


def load_employee_data(dataset_path: str | Path) -> pd.DataFrame:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    return clean_employee_data(frame)


def load_dataset_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "missing_cells": int(frame.isna().sum().sum()),
    }

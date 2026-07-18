from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.io import arff

from smoke_detection.config import RAW_DATA_PATH


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)

    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.decode("utf-8")
        numeric_values = pd.to_numeric(df[column], errors="coerce")
        if numeric_values.notna().all():
            df[column] = numeric_values

    return df

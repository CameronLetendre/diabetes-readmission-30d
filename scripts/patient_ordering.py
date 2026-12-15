"""Order each patient's stays by encounter_id.

The dataset has no dates, so we assume a lower encounter_id means an
earlier stay. The Stay Order section of notebooks/01_eda.ipynb checks that
assumption.

Run from the project root: python -m scripts.patient_ordering
"""
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.data import fetch_raw
from scripts.preprocess import preprocess_data

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def add_stay_order(df):
    """Sort by patient, then encounter_id. Add stay_order (1 = first stay)
    and n_stays. n_stays counts later stays too: use it for analysis only,
    never as a model feature."""
    if df["encounter_id"].duplicated().any():
        raise ValueError("encounter_id must be unique to define an order.")
    df = df.sort_values(["patient_nbr", "encounter_id"]).copy()
    df["stay_order"] = df.groupby("patient_nbr").cumcount() + 1
    df["n_stays"] = df.groupby("patient_nbr")["encounter_id"].transform("size")
    return df


def main():
    df = add_stay_order(preprocess_data(fetch_raw())[0])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = df[["encounter_id", "patient_nbr", "stay_order", "n_stays"]]
    out.to_csv(PROCESSED_DIR / "stay_order.csv", index=False)
    print(out["stay_order"].value_counts().sort_index().head(10))
    print(f"Saved {len(out):,} rows to {PROCESSED_DIR / 'stay_order.csv'}")

if __name__ == "__main__":
    main()
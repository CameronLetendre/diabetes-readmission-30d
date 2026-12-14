"""
Build features from each patient's earlier stays only.
"""
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.data import fetch_raw
from scripts.preprocess import preprocess_data
from scripts.patient_ordering import add_stay_order

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

PREVIOUS = {
    "diag_1_group": "prev_diag_group",
    "discharge_disposition": "prev_discharge",
    "time_in_hospital": "prev_time_in_hospital",
    "readmit_30": "prev_readmit_30",
}
# Not "None": pandas reads the text None back as missing.
NO_STAY = "No earlier stay"
HISTORY_COLUMNS = ["prev_stays"] + list(PREVIOUS.values())


def add_patient_history(df):
    """Return one row per stay: encounter_id plus features from earlier stays.

    Each feature comes from shift(1) within a patient after sorting by
    encounter_id, so a stay only ever sees the stay before it. First stays
    get 0 for numbers and NO_STAY for categories.
    """
    df = add_stay_order(df)
    prev = df.groupby("patient_nbr")[list(PREVIOUS)].shift(1).rename(columns=PREVIOUS)
    out = pd.concat([df[["encounter_id"]], prev], axis=1)
    out.insert(1, "prev_stays", df["stay_order"] - 1)

    first = out["prev_stays"].eq(0)
    out.loc[first, ["prev_diag_group", "prev_discharge"]] = NO_STAY
    out.loc[first, ["prev_time_in_hospital", "prev_readmit_30"]] = 0
    out = out.astype({"prev_time_in_hospital": int, "prev_readmit_30": int})

    if out[HISTORY_COLUMNS].isna().any().any():
        raise ValueError("A stay after the first is missing a previous-stay value.")
    return out.reset_index(drop=True)


def main():
    history = add_patient_history(preprocess_data(fetch_raw())[0])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(PROCESSED_DIR / "history_features.csv", index=False)
    print(history["prev_stays"].clip(upper=5).value_counts().sort_index())
    print(f"Saved {len(history):,} rows to {PROCESSED_DIR / 'history_features.csv'}")


if __name__ == "__main__":
    main()
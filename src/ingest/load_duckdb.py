"""Load the raw UCI diabetes CSV into DuckDB with the cleaning decisions
documented in the project plan.

Decisions (each is a defensible talking point):
  - '?' is the dataset's missing marker -> convert to real NULL.
  - Target `readmitted` (<30 / >30 / NO) binarized to `<30` vs rest, because
    only 30-day readmissions are penalized under CMS HRRP.
  - Encounters ending in death/hospice cannot be readmitted -> dropped, since
    they poison the negative class (leakage source #2).
  - `weight` is ~97% missing -> dropped.
  - Patient-level grouping key (`patient_nbr`) kept so downstream splits can be
    grouped by patient, not row (leakage source #1).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CSV = DATA_DIR / "diabetic_data.csv"
DB_PATH = DATA_DIR / "diabetes.duckdb"

# discharge_disposition_id values meaning expired or hospice (IDS_mapping.csv):
# 11 = Expired, 13/14 = Hospice, 19/20/21 = Expired (various locations)
EXPIRED_HOSPICE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

# Near-empty / identifier columns we drop outright.
DROP_COLUMNS = ["weight", "encounter_id"]


def load_raw() -> pd.DataFrame:
    # '?' is the missing marker throughout this dataset.
    df = pd.read_csv(RAW_CSV, na_values=["?"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)

    # Drop patients who died or went to hospice: they cannot be readmitted.
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE_DISPOSITIONS)].copy()
    n_after_disp = len(df)

    # Binary target: 1 if readmitted within 30 days, else 0.
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    print(f"  rows: {n0} -> {n_after_disp} after dropping expired/hospice "
          f"({n0 - n_after_disp} removed)")
    return df


def write_duckdb(df: pd.DataFrame) -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = duckdb.connect(str(DB_PATH))
    con.register("df", df)
    con.execute("CREATE TABLE encounters AS SELECT * FROM df")
    n = con.execute("SELECT COUNT(*) FROM encounters").fetchone()[0]
    con.close()
    print(f"  wrote {n} rows to {DB_PATH}")


def main() -> None:
    print("Loading raw CSV...")
    df = load_raw()
    print(f"  raw shape: {df.shape}")
    print("Cleaning...")
    df = clean(df)
    print("Writing to DuckDB...")
    write_duckdb(df)
    print("Done.")


if __name__ == "__main__":
    main()

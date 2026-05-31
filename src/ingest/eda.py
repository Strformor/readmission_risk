"""Exploratory data analysis: confirm the dataset characteristics that drive
the modeling decisions. Prints a readable report to stdout.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "diabetes.duckdb"


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM encounters").df()

    section("1. SHAPE")
    print(f"  encounters (rows): {len(df):,}")
    print(f"  columns: {df.shape[1]}")

    section("2. CLASS BALANCE (target = readmitted within 30 days)")
    counts = df["readmitted_30d"].value_counts().sort_index()
    pos = counts.get(1, 0)
    total = len(df)
    print(f"  negative (0): {counts.get(0, 0):,}")
    print(f"  positive (1): {pos:,}")
    print(f"  positive rate: {pos / total:.1%}")
    print(f"  implied scale_pos_weight (neg/pos): {counts.get(0,0)/pos:.2f}")

    section("3. LEAKAGE CHECK -- patients vs encounters")
    n_patients = df["patient_nbr"].nunique()
    print(f"  unique patients : {n_patients:,}")
    print(f"  total encounters: {len(df):,}")
    print(f"  encounters/patient (avg): {len(df)/n_patients:.2f}")
    multi = df["patient_nbr"].value_counts()
    print(f"  patients with >1 encounter: {(multi > 1).sum():,} "
          f"({(multi > 1).mean():.1%} of patients)")
    print("  -> random row-split would leak patients across train/test")

    section("4. MISSINGNESS (top columns by % missing)")
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    for col, pct in miss[miss > 0].head(10).items():
        print(f"  {col:<22} {pct:5.1f}%")

    section("5. KNOWN STRONG PREDICTORS (prior utilization)")
    for col in ["number_inpatient", "number_emergency", "number_outpatient"]:
        readmit_rate_high = df[df[col] > 0]["readmitted_30d"].mean()
        readmit_rate_zero = df[df[col] == 0]["readmitted_30d"].mean()
        print(f"  {col:<20} readmit rate: {readmit_rate_zero:.1%} (=0) "
              f"vs {readmit_rate_high:.1%} (>0)")

    section("6. CARDINALITY of diagnosis codes (why we must group them)")
    for col in ["diag_1", "diag_2", "diag_3"]:
        print(f"  {col}: {df[col].nunique():,} distinct ICD-9 codes")

    con.close()
    print("\nEDA complete.")


if __name__ == "__main__":
    main()

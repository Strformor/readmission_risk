"""Feature-pipeline tests: leakage-safe split and train/serve parity."""
import duckdb
import pandas as pd
from pathlib import Path

from src.features.pipeline import (GROUP_KEY, build_features,
                                   patient_level_split)

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "diabetes.duckdb"


def _load(n=3000):
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute(f"SELECT * FROM encounters USING SAMPLE {n}").df()
    con.close()
    return df


def test_patient_level_split_has_no_patient_overlap():
    df = _load()
    train, test = patient_level_split(df)
    overlap = set(train[GROUP_KEY]) & set(test[GROUP_KEY])
    assert overlap == set(), f"{len(overlap)} patients leaked across split"


def test_build_features_is_row_order_independent():
    """Engineering one row alone must match engineering it inside a batch
    (the property that guarantees train == serve)."""
    df = _load(50).reset_index(drop=True)
    batch = build_features(df).reset_index(drop=True)
    single = build_features(df.iloc[[0]]).reset_index(drop=True)
    common = [c for c in single.columns if c in batch.columns]
    pd.testing.assert_frame_equal(
        single[common], batch.loc[[0], common].reset_index(drop=True),
        check_dtype=False,
    )


def test_engineered_features_present():
    df = _load(50)
    eng = build_features(df)
    for col in ["A1C_measured", "max_glu_measured", "age_midpoint",
                "diag_1_group", "diag_2_group", "diag_3_group"]:
        assert col in eng.columns
    # diagnosis grouping collapses 700+ codes to a small set
    assert eng["diag_1_group"].nunique() <= 10

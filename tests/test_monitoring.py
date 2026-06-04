"""Monitoring tests: the drift data-prep (prediction + target columns, and the
simulated shift actually shifts the population). The HTML report generation
itself is exercised by `python -m src.monitoring.drift`, not in the unit tests."""
import duckdb
from pathlib import Path

from src.features.pipeline import build_features
from src.monitoring import drift

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "diabetes.duckdb"


def _load(n=1000):
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute(f"SELECT * FROM encounters USING SAMPLE {n}").df()
    con.close()
    return df


def test_monitor_frame_has_prediction_and_target():
    df = _load(500)
    frame = drift._monitor_frame(df, drift._load_pipeline())
    assert "prediction" in frame.columns and "target" in frame.columns
    assert frame["prediction"].between(0, 1).all()
    assert len(frame) == len(df)


def test_simulated_shift_skews_older():
    df = _load(3000)
    shifted = drift._simulate_shift(df, n=3000)
    base_age = build_features(df)["age_midpoint"].mean()
    shifted_age = build_features(shifted)["age_midpoint"].mean()
    assert shifted_age > base_age, "simulated shift should skew older"

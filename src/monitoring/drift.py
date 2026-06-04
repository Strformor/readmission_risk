"""Data + prediction drift monitoring with Evidently.

Why this exists
---------------
A model trained on one population silently degrades when the population it
*scores* shifts (older patients, more ER admissions, coding changes). Accuracy
can't catch that early -- by the time outcomes arrive, months have passed.
Drift monitoring watches the input distributions and the prediction
distribution and alarms before performance craters.

Honest framing
--------------
The UCI dataset is static historical data (1999-2008); there is no live stream
to monitor. So we compute drift between two clearly-labelled windows:

  * NATURAL  -- training split (reference) vs held-out test split (current).
               Same era, so we expect little drift. Low drift here is itself a
               real, reportable result.
  * SHIFTED  -- training split vs a SIMULATED future population that skews older
               and higher-utilisation. This is synthetic (sampled with a bias
               we apply on purpose) and labelled as such; it shows what drift
               detection looks like when the case mix actually changes.

We also write an outcome log (predicted probability vs the true 30-day
readmission label) on the current window -- the raw material for a retraining
feedback loop.

Run:  python -m src.monitoring.drift
Out:  data/monitoring/drift_natural.html
      data/monitoring/drift_shifted.html
      data/monitoring/outcomes.csv
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.features.pipeline import TARGET, build_features, patient_level_split

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "diabetes.duckdb"
MODEL_PATH = ROOT / "data" / "model.joblib"
OUT_DIR = ROOT / "data" / "monitoring"

# Interpretable columns we monitor (a focused slice, not every one-hot level).
NUMERIC_MONITOR = ["number_inpatient", "number_emergency", "number_outpatient",
                   "num_medications", "num_lab_procedures", "time_in_hospital",
                   "number_diagnoses", "age_midpoint", "prediction"]
CATEGORICAL_MONITOR = ["insulin", "A1Cresult", "change", "diabetesMed",
                       "diag_1_group", "target"]


def _load_pipeline():
    return joblib.load(MODEL_PATH)["pipeline"]


def _monitor_frame(df: pd.DataFrame, pipeline) -> pd.DataFrame:
    """Engineer the interpretable feature space the report shows, then attach
    the model's predicted probability and the true label."""
    eng = build_features(df).reset_index(drop=True)
    base = df.reset_index(drop=True)
    cols = [c for c in NUMERIC_MONITOR + CATEGORICAL_MONITOR
            if c in eng.columns and c not in ("prediction", "target")]
    frame = eng[cols].copy()
    frame["prediction"] = pipeline.predict_proba(df)[:, 1]
    frame["target"] = base[TARGET].astype(int).values
    return frame


def _simulate_shift(df: pd.DataFrame, n: int = 6000, seed: int = 7) -> pd.DataFrame:
    """SIMULATED future population: bias sampling toward older, higher-utilisation
    patients so the case mix genuinely changes. This is synthetic on purpose --
    it stands in for a real demographic/operational shift we'd see in production."""
    rng = np.random.default_rng(seed)
    age_mid = build_features(df)["age_midpoint"].to_numpy()
    util = (df["number_inpatient"].to_numpy() + df["number_emergency"].to_numpy()
            + df["number_diagnoses"].to_numpy() / 5.0)
    # Steep bias toward older + higher prior-utilisation encounters, so the case
    # mix shifts markedly (and the shift propagates into the prediction column).
    w = (age_mid / age_mid.max()) ** 3 + 2.0 * (util / (util.max() or 1)) ** 2 + 1e-3
    w = w / w.sum()
    idx = rng.choice(len(df), size=min(n, len(df)), replace=True, p=w)
    return df.iloc[idx].reset_index(drop=True)


def _definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=[c for c in NUMERIC_MONITOR],
        categorical_columns=[c for c in CATEGORICAL_MONITOR],
    )


def _build_report(ref: pd.DataFrame, cur: pd.DataFrame, out_path: Path) -> dict:
    dd = _definition()
    ref_ds = Dataset.from_pandas(ref, data_definition=dd)
    cur_ds = Dataset.from_pandas(cur, data_definition=dd)
    snap = (Report(metrics=[DataDriftPreset(), DataSummaryPreset()])
            .run(current_data=cur_ds, reference_data=ref_ds))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snap.save_html(str(out_path))
    # Pull the drifted-columns headline out of the snapshot.
    summary = {"drifted_columns": None, "drift_share": None}
    for m in snap.dict()["metrics"]:
        if str(m.get("metric_name", "")).startswith("DriftedColumnsCount"):
            val = m.get("value", {})
            summary = {"drifted_columns": val.get("count"),
                       "drift_share": val.get("share")}
            break
    return summary


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM encounters").df()
    con.close()

    pipeline = _load_pipeline()
    train, test = patient_level_split(df)

    ref = _monitor_frame(train, pipeline)
    cur_natural = _monitor_frame(test, pipeline)
    cur_shifted = _monitor_frame(_simulate_shift(train), pipeline)

    nat = _build_report(ref, cur_natural, OUT_DIR / "drift_natural.html")
    shp = _build_report(ref, cur_shifted, OUT_DIR / "drift_shifted.html")

    # Outcome log: predicted prob vs actual label on the (natural) current window.
    outcomes = cur_natural[["prediction", "target"]].copy()
    outcomes.rename(columns={"target": "readmitted_30d_actual",
                             "prediction": "predicted_risk"}, inplace=True)
    outcomes.to_csv(OUT_DIR / "outcomes.csv", index=False)

    n_cols = len(NUMERIC_MONITOR) + len(CATEGORICAL_MONITOR)
    print(f"Monitored {n_cols} columns.\n")
    print(f"NATURAL  (train vs held-out test):  "
          f"{nat['drifted_columns']:.0f} drifted (share {nat['drift_share']:.2f})")
    print(f"SHIFTED  (train vs SIMULATED older/high-util population):  "
          f"{shp['drifted_columns']:.0f} drifted (share {shp['drift_share']:.2f})")
    print(f"\nReports:  {OUT_DIR/'drift_natural.html'}")
    print(f"          {OUT_DIR/'drift_shifted.html'}")
    print(f"Outcomes: {OUT_DIR/'outcomes.csv'} ({len(outcomes)} rows)")


if __name__ == "__main__":
    main()

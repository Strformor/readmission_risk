"""Per-patient explanations via SHAP.

Turns a single encounter into the top risk drivers (feature, signed
contribution). This is the bridge between the model and the agent: the agent
reasons over *why* a patient is high-risk, not just the score.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data" / "model.joblib"

# Friendlier labels for the raw one-hot/feature names the model sees.
_PRETTY = {
    "number_inpatient": "prior inpatient visits",
    "number_emergency": "prior emergency visits",
    "number_outpatient": "prior outpatient visits",
    "num_medications": "number of medications",
    "num_lab_procedures": "lab procedures",
    "num_procedures": "procedures",
    "time_in_hospital": "length of stay",
    "number_diagnoses": "number of diagnoses",
    "age_midpoint": "age",
    "A1C_measured": "A1C test ordered",
    "max_glu_measured": "glucose test ordered",
}


def _pretty(name: str) -> str:
    if name in _PRETTY:
        return _PRETTY[name]
    return name.replace("_", " ")


class RiskExplainer:
    def __init__(self, model_path: Path = MODEL_PATH):
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.engineer = self.pipeline.named_steps["engineer"]
        self.preprocess = self.pipeline.named_steps["preprocess"]
        self.model = self.pipeline.named_steps["model"]
        self.feature_names = list(self.preprocess.get_feature_names_out())
        self.explainer = shap.TreeExplainer(self.model)

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.preprocess.transform(self.engineer.transform(df))

    def risk(self, df: pd.DataFrame) -> float:
        return float(self.pipeline.predict_proba(df)[:, 1][0])

    def top_drivers(self, df: pd.DataFrame, k: int = 6) -> list[dict]:
        """Return the k features pushing risk most, with direction + value."""
        X = self._transform(df.head(1))
        shap_values = self.explainer.shap_values(X)[0]
        order = np.argsort(np.abs(shap_values))[::-1][:k]
        drivers = []
        for i in order:
            drivers.append({
                "feature": _pretty(self.feature_names[i]),
                "raw_feature": self.feature_names[i],
                "contribution": round(float(shap_values[i]), 4),
                "direction": "increases" if shap_values[i] > 0 else "decreases",
            })
        return drivers


if __name__ == "__main__":
    import duckdb

    con = duckdb.connect(str(ROOT / "data" / "diabetes.duckdb"), read_only=True)
    # Grab a high-risk-looking encounter (prior inpatient visits) to demo.
    row = con.execute(
        "SELECT * FROM encounters WHERE number_inpatient >= 2 LIMIT 1"
    ).df()
    con.close()

    ex = RiskExplainer()
    print(f"Risk probability: {ex.risk(row):.3f}")
    print("Top drivers:")
    for d in ex.top_drivers(row):
        print(f"  {d['direction']:>9} risk  |  {d['feature']}  "
              f"(shap {d['contribution']:+.3f})")

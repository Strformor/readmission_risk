"""Feature engineering + preprocessing for the readmission model.

The whole transform is expressed as one sklearn object (FunctionTransformer ->
ColumnTransformer) so the EXACT same steps run at training and at inference.
That train/serve parity is what a heavyweight "feature store" buys you; here we
get it for free by pickling one pipeline.

Key engineered features (each a defensible choice):
  - ICD-9 diagnosis codes (700+ values) -> ~9 clinical groups.
  - `A1Cresult` / `max_glu_serum` are ~83% / ~95% missing -> add an explicit
    "was this lab measured?" flag, because *ordering* the test is itself signal.
  - `age` buckets like "[60-70)" -> numeric midpoint (65).
  - High-missing categoricals keep "Missing" as their own category (no imputing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "readmitted_30d"
GROUP_KEY = "patient_nbr"

NUMERIC_FEATURES = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "age_midpoint",
]

# Everything else that survives build_features and isn't numeric/target/group
# is treated as categorical and one-hot encoded.
DROP_AFTER_ENGINEERING = [TARGET, GROUP_KEY, "readmitted", "diag_1", "diag_2", "diag_3"]


def _icd9_group(code) -> str:
    """Map a raw ICD-9 code to a clinical category (Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):  # supplementary / external-cause codes
        return "Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 250 <= num < 251:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def _age_midpoint(age_bucket) -> float:
    # "[60-70)" -> 65
    if pd.isna(age_bucket):
        return np.nan
    lower = int(str(age_bucket).strip("[)").split("-")[0])
    return lower + 5.0


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature engineering. Pure function of the input row(s),
    so it is safe to run identically at train and inference time."""
    df = df.copy()

    # Lab "was-measured" flags (informative missingness) BEFORE filling.
    df["A1C_measured"] = df["A1Cresult"].notna().astype(int)
    df["max_glu_measured"] = df["max_glu_serum"].notna().astype(int)

    # Diagnosis grouping.
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[f"{col}_group"] = df[col].apply(_icd9_group)

    # Age bucket -> numeric midpoint.
    df["age_midpoint"] = df["age"].apply(_age_midpoint)
    df = df.drop(columns=["age"])

    # ID-coded categoricals: cast to string so they're treated as categories,
    # not magnitudes.
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[col] = df[col].astype("Int64").astype(str)

    # Fill remaining categorical NaNs with an explicit "Missing" label.
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].fillna("Missing")

    df = df.drop(columns=[c for c in ["diag_1", "diag_2", "diag_3"] if c in df.columns])
    return df


def categorical_features(engineered: pd.DataFrame) -> list[str]:
    exclude = set(NUMERIC_FEATURES) | set(DROP_AFTER_ENGINEERING)
    return [c for c in engineered.columns if c not in exclude]


def build_preprocessor(engineered: pd.DataFrame) -> ColumnTransformer:
    cat = categorical_features(engineered)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                  sparse_output=False), cat),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def full_pipeline(engineered: pd.DataFrame, estimator) -> Pipeline:
    """Compose engineering + preprocessing + estimator into one fittable object.
    `engineered` is a sample used only to discover categorical columns."""
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ("engineer", FunctionTransformer(build_features)),
        ("preprocess", build_preprocessor(engineered)),
        ("model", estimator),
    ])


def patient_level_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Split so no patient_nbr appears in both train and test (leakage-safe)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[GROUP_KEY]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

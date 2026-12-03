#--- SCRIPT 01: MRI DATA PREPROCESSING AND COHORT CONSTRUCTION ---#

# Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. Define directories
# ==========================================

# Define project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Define raw and processed data directories
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed" 
# Create output directory if it does not exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Load the original FreeSurfer MRI dataset
# ==========================================

# Load the MRI dataset
def load_mri_data(filename):
    """Load the original FreeSurfer MRI dataset"""

    file_path = RAW_DIR / filename

    mri_raw = pd.read_csv(file_path, low_memory=False)

    print("MRI dataset loaded successfully")
    print(f"Rows: {mri_raw.shape[0]}")
    print(f"Columns: {mri_raw.shape[1]}")

    return mri_raw

# ==========================================
# 3. Initial inspection of the MRI dataset
# ==========================================
def inspect_mri_data(mri_raw):
    """Initial inspection of the MRI dataset."""

    print("\n--- MRI DATA INSPECTION ---")

    #==== Shape of the dataset ====
    print("\n--- RAW DATA SHAPE ---")
    print("Number of records:", mri_raw.shape[0])
    print("Number of columns:", mri_raw.shape[1])

    #==== Data types ====
    print("\n--- DATA TYPES ---")
    print(mri_raw.dtypes.value_counts())

    #==== Unique subjects ====
    print("\n--- UNIQUE SUBJECTS ---")
    print("Unique subjects:", mri_raw["PTID"].nunique())

    #==== Unique MRI images ====
    print("Unique MRI images:", mri_raw["IMAGEUID"].nunique())

    #==== Duplicated rows ====
    print("\n--- DUPLICATED CHECK ---")
    print("Duplicated rows:", mri_raw.duplicated().sum())
    print("Duplicated image IDs:", mri_raw["IMAGEUID"].duplicated().sum())

    #==== Magnetic field strength ====
    print("\n--- MAGNETIC FIELD STRENGTH ---")
    print(mri_raw["FIELD_STRENGTH"].value_counts(dropna=False))

    #==== Study phases ====
    print("\n--- STUDY PHASES ---")
    print(mri_raw["PHASE"].value_counts(dropna=False))

    #==== Visit codes ====
    print("\n--- VISIT CODES ---")
    print(mri_raw["VISCODE2"].value_counts(dropna=False))

    #==== Quality control ====
    print("\n--- OVERALL QUALITY CONTROL ---")
    print(mri_raw["OVERALLQC"].value_counts(dropna=False))

    #==== MRI examination dates ====
    print("\n--- EXAMINATION DATE RANGE ---")
    
    exam_dates = pd.to_datetime(
        mri_raw["EXAMDATE"], errors="coerce"
    )

    print("Earliest examination:", exam_dates.min())
    print("Latest examination:", exam_dates.max())

    #==== Missing values inspection ====
    print("\n--- MISSING VALUES ---")

    missing_summary = pd.DataFrame({
        "Missing_count": mri_raw.isna().sum(),
        "Missing_pct": mri_raw.isna().mean() * 100
    })

    missing_summary = missing_summary.sort_values(
        by="Missing_pct", ascending=False
    )

    print(missing_summary.round(2).to_string())

    #==== MRI feature inspection ====
    print("\n--- ORIGINAL MRI FEATURE ---")

    # Identify all MRI features
    mri_features = [
        col for col in mri_raw.columns
        if col.upper().startswith("ST")
        and col.upper().endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Total number of MRI features
    print("Total MRI features:", len(mri_features))

    # Distribution by feature category
    suffixes = ["SV", "CV", "SA", "TA", "TS"]

    for suffix in suffixes:
        features = [
            col for col in mri_features
            if col.upper().endswith(suffix)
        ]

        print(f"{suffix}: {len(features)}")
# ==========================================
# ============ Execution block =============
# ==========================================
def main():
    mri_raw = load_mri_data("ucsf_fsx7.csv")

    inspect_mri_data(mri_raw)

if __name__ == "__main__":
    main()

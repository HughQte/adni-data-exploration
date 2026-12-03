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
# 4. Clean the dataset
# ==========================================
def clean_mri_data(mri_raw):
    """Clean the original FreeSurfer MRI dataset."""

    print("\n--- MRI DATA CLEANING ---")

    # Create a copy of the original dataset
    mri_clean = mri_raw.copy()

    # Standardize column names
    mri_clean.columns = (
        mri_clean.columns.str.strip().str.upper()
    )

    # Remove duplicate rows based on IMAGEUID
    mri_clean = mri_clean.drop_duplicates(subset="IMAGEUID")

    # Remove highly missing mri features columns (more than 90% missing values)
    mri_features = [
        col for col in mri_clean.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Calculate missing percentage for MRI features
    missing_pct = mri_clean[mri_features].isna().mean() * 100

    # Identify features with more than 90% missing values
    cols_to_drop = missing_pct[missing_pct > 90].index.tolist()

    # Remove highly missing features
    mri_clean = mri_clean.drop(columns=cols_to_drop)

    # Report cleaning results
    print("\n--- HIGH MISSINGNESS FEATURE REMOVAL ---")
    print("Original MRI features:", len(mri_features))
    print("Removed MRI features:", len(cols_to_drop))
    print("Removed columns:", cols_to_drop)
    print("Remaining MRI features:", len(mri_features) - len(cols_to_drop))

        # Identify remaining MRI features
    mri_features = [
        col for col in mri_clean.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Record number of rows before removal
    rows_before = len(mri_clean)

    # Remove rows where all MRI features are missing
    mri_clean = mri_clean.dropna(
        subset=mri_features,
        how="all"
    )

    # Report cleaning results
    print("\n--- MISSING MRI RECORD REMOVAL ---")
    print("Original records:", rows_before)
    print("Removed records:", rows_before - len(mri_clean))
    print("Remaining records:", len(mri_clean))

    return mri_clean

# ==========================================
# 5. Validate the cleaned MRI dataset
# ==========================================

def validate_mri_data(mri_clean):
    """Validate the cleaned FreeSurfer MRI dataset."""

    print("\n--- CLEANED MRI DATA VALIDATION ---")

    # Identify remaining MRI features
    mri_features = [
        col for col in mri_clean.columns
        if col.startswith("ST")
        and col.endswith(("SV", "CV", "SA", "TA", "TS"))
    ]

    # Dataset dimensions
    print("Number of records:", mri_clean.shape[0])
    print("Number of columns:", mri_clean.shape[1])
    print("Unique subjects:", mri_clean["PTID"].nunique())
    print("Unique MRI images:", mri_clean["IMAGEUID"].nunique())
    print("Remaining MRI features:", len(mri_features))

    # Check duplicated rows
    print("Duplicated rows:", mri_clean.duplicated().sum())

    # Check highly missing MRI features
    missing_pct = mri_clean[mri_features].isna().mean() * 100

    print("MRI features with >90% missingness:",
          (missing_pct > 90).sum())

    # Check records with no MRI measurements
    print("Records with all MRI features missing:",
          mri_clean[mri_features].isna().all(axis=1).sum())

    # Check magnetic field strength
    print("\n--- MAGNETIC FIELD STRENGTH ---")
    print(mri_clean["FIELD_STRENGTH"].value_counts(dropna=False))

    # Check quality control
    print("\n--- QUALITY CONTROL ---")
    print(mri_clean["OVERALLQC"].value_counts(dropna=False))

    # Validate cleaning criteria
    assert not mri_clean.empty, \
        "Cleaned dataset is empty"

    assert len(mri_features) > 0, \
        "No MRI features remain"

    assert mri_clean.columns.is_unique, \
        "Duplicated column names detected"

    assert (missing_pct > 90).sum() == 0, \
        "Highly missing MRI features still exist"

    assert mri_clean[mri_features].isna().all(axis=1).sum() == 0, \
        "Records with no MRI measurements still exist"

    print("\nAll validation checks passed successfully!")
    
# ==========================================
# ============ Execution block =============
# ==========================================
def main():
    # Load raw dataset
    mri_raw = load_mri_data("ucsf_fsx7.csv")

    # Inspect the raw dataset
    inspect_mri_data(mri_raw)

    # Clean the dataset
    mri_clean = clean_mri_data(mri_raw)

    # Validate the cleaned dataset
    validate_mri_data(mri_clean)

if __name__ == "__main__":
    main()

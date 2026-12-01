# --- Part 1: MRI Preprocessing ---
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re

# Resolve paths relative to the script's location
SCRIPT_DIR = Path(_file_).resolve().parient
DATA_DIR = SCRIPT_DIR / "data" / "raw"

def load_data(filename: str="ucsf_fsx7.csv") -> pd.DataFrame:
  path = DATA_DIR / filename
  if not path.exists():
    raise FileNotFoundError(f"Data file not found: {path}")
  mri_raw = pd.read_csv(path)
  print(f"Loaded {path.name}: {df.shape[0]} rows x {df.shape[1]} cols")
  return df

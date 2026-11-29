import sys
import pandas as pd

RAW_PATH = "tourism_project/data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

# Load the raw dataset from the repo
df = pd.read_csv(RAW_PATH)

# Validate that the expected columns are present
missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    print(f"ERROR: dataset is missing expected columns: {missing}")
    sys.exit(1)  # non-zero exit makes the GitHub Actions step fail

# Summary
print("Dataset registered successfully.")
print(f"Path: {RAW_PATH}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\nColumns:", list(df.columns))
print("\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nTarget distribution (ProdTaken):")
print(df["ProdTaken"].value_counts())

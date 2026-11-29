import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# Load the raw dataset from the repo data folder
df = pd.read_csv(RAW_PATH)

# --- Cleaning: remove unnecessary columns ---
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # leftover index column
df = df.drop(columns=["CustomerID"])                   # identifier, no predictive value

# --- Cleaning: fix inconsistent categories ---
df["Gender"] = df["Gender"].str.strip().replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Single": "Unmarried"})

# --- Encoding: ordered categories (ordinal) ---
product_order = {"Basic": 0, "Standard": 1, "Deluxe": 2, "Super Deluxe": 3, "King": 4}
designation_order = {"Executive": 0, "Manager": 1, "Senior Manager": 2, "AVP": 3, "VP": 4}
df["ProductPitched"] = df["ProductPitched"].map(product_order)
df["Designation"] = df["Designation"].map(designation_order)

# --- Encoding: unordered categories (one-hot) ---
cat_cols = df.select_dtypes(include="object").columns.tolist()
print("One-hot encoding:", cat_cols)
df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

# --- Split ---
X = df.drop(columns=[TARGET])
y = df[TARGET]

assert not X.isnull().any().any(), "Unmapped category produced NaN values"

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train.to_csv("tourism_project/data/X_train.csv", index=False)
X_test.to_csv("tourism_project/data/X_test.csv", index=False)
y_train.to_csv("tourism_project/data/y_train.csv", index=False)
y_test.to_csv("tourism_project/data/y_test.csv", index=False)

print("Final columns:", X_train.columns.tolist())
print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
print("Train target distribution:")
print(y_train.value_counts(normalize=True))

import pandas as pd
import joblib

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "data/raw/default of credit card clients.xls"
PREPROCESSOR_PATH = "artifacts/preprocessor.joblib"
MODEL_PATH = "artifacts/model_v1.joblib"

LABEL_COL = "default payment next month"
DROP_COLS = ["ID"]

# -----------------------------
# Load data (only for feature names)
# -----------------------------
df = pd.read_excel(DATA_PATH, header=1)
X = df.drop(columns=[LABEL_COL] + DROP_COLS)

# -----------------------------
# Load artifacts
# -----------------------------
preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

# -----------------------------
# Get feature names + coefficients
# -----------------------------
feature_names = preprocessor.get_feature_names_out()

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": model.coef_[0]
}).sort_values("coefficient", ascending=False)

print("\nMost RISK-INCREASING features:")
print(coef_df.head(10))

print("\nMost RISK-DECREASING features:")
print(coef_df.tail(10))

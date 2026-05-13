import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "data/raw/default of credit card clients.xls"
PREPROCESSOR_PATH = "artifacts/preprocessor.joblib"
MODEL_PATH = "artifacts/model_v1.joblib"

LABEL_COL = "default payment next month"
DROP_COLS = ["ID"]

# -----------------------------
# Load data
# -----------------------------
df = pd.read_excel(DATA_PATH, header=1)

X = df.drop(columns=[LABEL_COL] + DROP_COLS)
y = df[LABEL_COL]

# -----------------------------
# Load artifacts
# -----------------------------
preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

# -----------------------------
# Score entire dataset
# -----------------------------
scores = model.predict_proba(preprocessor.transform(X))[:, 1]

df_eval = pd.DataFrame({
    "score": scores,
    "defaulted": y.values
})

baseline_rate = df_eval["defaulted"].mean()
print(f"\nBaseline default rate: {baseline_rate:.3f}")

# -----------------------------
# Top-X% analysis
# -----------------------------
def top_x_stats(df, x):
    cutoff = np.percentile(df["score"], 100 - x)
    top = df[df["score"] >= cutoff]
    return {
        "top_percent": x,
        "count": len(top),
        "default_rate": top["defaulted"].mean()
    }

print("\nTop-X% performance:")
for x in [1, 2, 5, 10, 100]:
    stats = top_x_stats(df_eval, x)
    print(stats)

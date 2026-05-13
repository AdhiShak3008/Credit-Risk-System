import pandas as pd
import joblib
import matplotlib.pyplot as plt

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
X_t = preprocessor.transform(X)
scores = model.predict_proba(X_t)[:, 1]

# -----------------------------
# Plot distribution
# -----------------------------
plt.hist(scores, bins=50)
plt.xlabel("Predicted probability of default")
plt.ylabel("Count")
plt.title("Score distribution")
plt.show()

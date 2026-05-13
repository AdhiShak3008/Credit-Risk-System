import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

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
# Predict probabilities
# -----------------------------
scores = model.predict_proba(preprocessor.transform(X))[:, 1]

# -----------------------------
# Calibration curve
# -----------------------------
frac_pos, mean_pred = calibration_curve(
    y, scores, n_bins=10, strategy="quantile"
)

plt.plot(mean_pred, frac_pos, marker="o", label="Model")
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed default rate")
plt.title("Calibration curve")
plt.legend()
plt.show()

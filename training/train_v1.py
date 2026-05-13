import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from preprocessing import build_preprocessor


# -----------------------------
# Constants
# -----------------------------
DATA_PATH = "data/raw/default of credit card clients.xls"
LABEL_COL = "default payment next month"
DROP_COLS = ["ID"]

ARTIFACTS_DIR = "artifacts"
PREPROCESSOR_PATH = os.path.join(ARTIFACTS_DIR, "preprocessor.joblib")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model_v1.joblib")


# -----------------------------
# Load raw dataset
# -----------------------------
df = pd.read_excel(DATA_PATH, header=1)

# -----------------------------
# Separate features and label
# -----------------------------
X = df.drop(columns=[LABEL_COL] + DROP_COLS)
y = df[LABEL_COL]

print("Features shape:", X.shape)
print("Label shape:", y.shape)

print("\nRemaining feature columns:")
print(X.columns.tolist())

print("\nLabel distribution:")
print(y.value_counts(normalize=True))


# ------------------------------
# Train / validation split
# ------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ------------------------------
# Build and fit preprocessing
# ------------------------------
preprocessor = build_preprocessor()

# FIT ONLY ON TRAINING DATA
preprocessor.fit(X_train)


# ------------------------------
# Transform data
# ------------------------------
X_train_t = preprocessor.transform(X_train)
X_val_t = preprocessor.transform(X_val)


# ------------------------------
# Train model
# ------------------------------
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

model.fit(X_train_t, y_train)


# ------------------------------
# Validation check
# ------------------------------
val_probs = model.predict_proba(X_val_t)[:, 1]
auc = roc_auc_score(y_val, val_probs)

print(f"\nValidation ROC-AUC: {auc:.4f}")


# ------------------------------
# Save artifacts (JOBLIB)
# ------------------------------
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

joblib.dump(preprocessor, PREPROCESSOR_PATH)
print(f"Preprocessor saved to {PREPROCESSOR_PATH}")

joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")


df["pred"] = model.predict_proba(preprocessor.transform(X))[:, 1]

df_defaulters = df[df[LABEL_COL] == 1]
print(df_defaulters["pred"].sort_values(ascending=False).head(10))

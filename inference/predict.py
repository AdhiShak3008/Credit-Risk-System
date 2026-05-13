from pathlib import Path
import joblib
import pandas as pd

from inference.decision import risk_decision
from version import MODEL_VERSION


# -----------------------------
# Artifact paths (LOCKED)
# -----------------------------
ARTIFACTS_DIR = Path("artifacts")
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MODEL_PATH = ARTIFACTS_DIR / "model_v1.joblib"


def load_artifacts():
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(f"Missing preprocessor: {PREPROCESSOR_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    return preprocessor, model

def predict_single(df: pd.DataFrame) -> dict:
    """
    In-memory inference for a single row.
    Used by API layer.
    """
    if len(df) != 1:
        raise ValueError("predict_single expects exactly one row")

    preprocessor, model = load_artifacts()

    X = preprocessor.transform(df)
    p = model.predict_proba(X)[0, 1]

    decision = risk_decision(p)

    return {
    "probability_of_default": float(p),
    "risk_band": decision["risk_band"],
    "decision": decision["decision"],
    "model_version": MODEL_VERSION
}

def predict_batch(df: pd.DataFrame) -> list[dict]:
    results = []

    for idx, row in df.iterrows():
        single_row_df = pd.DataFrame([row])
        prediction = predict_single(single_row_df)

        results.append({
            "row_id": idx,
            **prediction
        })

    return results


def predict_from_csv(input_csv: str) -> pd.DataFrame:
    # Load raw input (NO LABELS, NO ID)
    df = pd.read_csv(input_csv)

    preprocessor, model = load_artifacts()

    # CRITICAL RULE: transform only — never fit
    X = preprocessor.transform(df)

    # Probability of default = class 1
    probs = model.predict_proba(X)[:, 1]

    results = []
    for p in probs:
        decision = risk_decision(p)
        results.append({
            "probability_of_default": float(p),
            **decision
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    INPUT_PATH = "data/processed/sample_inputs.csv"

    predictions = predict_from_csv(INPUT_PATH)
    print(predictions)




import pandas as pd
from inference.predict import predict_single

MODEL_VERSION = "v1"


def score_customer(payload: dict) -> dict:
    df = pd.DataFrame([payload])

    result = predict_single(df)

    return {
        "probability_of_default": result["probability_of_default"],
        "risk_band": result["risk_band"],
        "decision": result["decision"],
        "model_version": MODEL_VERSION
    }

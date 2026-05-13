def risk_decision(pd: float) -> dict:
    if pd < 0.20:
        return {"risk_band": "LOW", "decision": "APPROVE"}
    elif pd < 0.50:
        return {"risk_band": "MEDIUM", "decision": "REVIEW"}
    else:
        return {"risk_band": "HIGH", "decision": "REJECT"}

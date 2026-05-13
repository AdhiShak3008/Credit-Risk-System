from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
import pandas as pd
import io

from api.schema import CreditInput, CreditOutput
from api.service import score_customer
from inference.predict import predict_batch
from version import APP_VERSION, MODEL_VERSION

MAX_BATCH_ROWS = 10_000

app = FastAPI(
    title="Credit Risk Scoring API",
    version=APP_VERSION
)

# --------------------
# Single scoring
# --------------------
@app.post("/score", response_model=CreditOutput)
def score(input: CreditInput):
    return score_customer(input.dict())

# --------------------
# Health check
# --------------------
@app.get("/")
def health():
    return {"status": "ok"}

# --------------------
# Batch scoring (JSON)
# --------------------
@app.post("/score/batch")
def score_batch(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    try:
        df = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV file")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV contains no rows")

    row_count = len(df)
    if row_count > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Batch too large: {row_count} rows. Max allowed is {MAX_BATCH_ROWS}."
        )

    try:
        results = predict_batch(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "count": len(results),
        "model_version": MODEL_VERSION,
        "results": results
    }

# --------------------
# Batch scoring (CSV)
# --------------------
@app.post("/score/batch/csv")
def score_batch_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    try:
        df = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV file")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV contains no rows")

    row_count = len(df)
    if row_count > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Batch too large: {row_count} rows. Max allowed is {MAX_BATCH_ROWS}."
        )

    try:
        results = predict_batch(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    results_df = pd.DataFrame(results)
    output_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)

    buffer = io.StringIO()
    output_df.to_csv(buffer, index=False)
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=scored_batch.csv"
        }
    )

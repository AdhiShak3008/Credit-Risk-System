# Credit Risk Analysis System

## Overview

This project implements a **production-shaped credit risk scoring system**, designed to reflect how machine-learning models are **trained, versioned, and consumed in real systems** — not just how they are developed in notebooks.

The system predicts the **probability of default in the next month** for a credit card client using the UCI Credit Card Default dataset.  
The emphasis is on **correctness, reproducibility, and clean separation of concerns**, rather than model complexity or leaderboard performance.

---

## System Scope & Design Principles

This repository intentionally represents an **ML inference system**, not a decision engine or end-to-end product.

Core design principles:

- Training and inference are **strictly separated**
- All preprocessing is **fit once during training** and saved as a frozen artifact
- Inference reuses preprocessing via `.transform()` only
- The model outputs **probabilities, not decisions**
- Business policy (thresholds, approvals) is explicitly **out of scope**
- Artifacts are immutable and versioned
- Inference behavior is deterministic and reproducible
- Batch and single-record inference share identical semantics
- The container image defines the runtime environment

---

## Project Structure

```
credit-risk-system/
│
├── data/
│   ├── raw/                    # Original dataset (never modified, not tracked)
│   └── processed/
│       └── sample_inputs.csv   # Sample inference-ready records
│
├── training/
│   ├── preprocessing.py        # Feature engineering & preprocessing (fit once)
│   └── train_v1.py             # Offline model training & validation
│
├── inference/
│   ├── predict.py              # Runtime inference using frozen artifacts
│   └── decision.py
│
├── api/
│   ├── main.py                 # FastAPI app entrypoint
│   ├── schema.py               # Request/response schemas
│   └── service.py              # Inference service layer
│
├── analysis/
│   ├── plotting.py             # Score distribution analysis
│   ├── top_x.py                # Top-X% ranking evaluation
│   ├── coefficients.py         # Model interpretability (coefficients)
│   └── calibration.py          # Calibration analysis
│
├── artifacts/                  # Frozen artifacts (not tracked)
│   ├── preprocessor.joblib
│   └── model_v1.joblib
│
├── make_sample_input.py        # Generates sample_inputs.csv
├── test.py                     # Smoke tests
├── version.py                  # Version constant
├── Dockerfile
├── requirements.txt
└── README.md
```


The `training/` directory is used **only** to produce immutable artifacts.  
The `inference/` directory contains runtime code that **consumes frozen artifacts** and never fits or mutates state.

---

## Dataset

- **Source**: UCI Credit Card Default Dataset (Taiwan)
- **Rows**: ~30,000
- **Target variable**: `default payment next month` (binary)
- **Class distribution**:
  - Non-default: ~77.9%
  - Default: ~22.1%

Identifiers are removed and leakage is explicitly avoided.

---

## Modeling Approach

- **Algorithm**: Logistic Regression

### Why logistic regression?

- Strong and well-understood baseline for tabular credit data
- Stable and calibrated probability estimates
- Interpretable coefficients (important for risk use-cases)
- Simple enough to validate end-to-end system behavior

Model choice is **intentional**: the goal is to demonstrate a reliable inference system, not to maximize benchmark metrics.

---

## Preprocessing

- Numerical features: scaling
- Categorical features: one-hot encoding
- Ordinal payment status features handled explicitly

Preprocessing is **fit only on training data** and saved as a standalone artifact:

artifacts/preprocessor.joblib


Any preprocessing change is treated as a **breaking change** requiring a new model version.

---

## Model Performance

- **Validation ROC-AUC**: ~0.71

### Ranking Quality (Top-X Analysis)

| Segment         | Default Rate |
|-----------------|--------------|
| Baseline (100%) | ~22%         |
| Top 10%         | ~68%         |
| Top 5%          | ~73%         |
| Top 1%          | ~75%         |

This demonstrates strong **risk ranking**, which is more important than raw accuracy in credit decisioning contexts.

---

## Calibration

Calibration analysis shows that predicted probabilities broadly align with observed default rates, especially in the mid-to-high risk range.  
This makes the output usable as **actual probabilities**, not just relative scores.

---

## Interpretability

Model coefficients were inspected to identify drivers of risk.

**Risk-increasing signals (examples):**
- Recent payment delays (`PAY_0`, `PAY_2`, `PAY_3`)
- Certain education and marital status categories
- Higher recent bill amounts

**Risk-decreasing signals (examples):**
- Higher credit limits
- Higher recent payments
- Stable repayment behavior

Observed directions are consistent with domain expectations.

---

## Inference

The inference pipeline:

1. Loads frozen preprocessing and model artifacts
2. Applies identical transformations as training via `.transform()`
3. Outputs a **probability of default in `[0, 1]`**

The inference layer:
- Contains **no decision thresholds**
- Contains **no business rules**
- Produces deterministic outputs for identical inputs

The system is designed to be deployed as a **stateless service** (e.g., HTTP API), with the container image acting as the source of truth for runtime behavior.

---

## Out of Scope (Intentional)

The following concerns are **intentionally excluded** from this project:

- Approval / rejection decisions
- Threshold selection
- Business rules or policy logic
- Model retraining orchestration
- Online learning
- Data drift monitoring
- Fairness auditing and regulatory compliance

These are real-world concerns, but are treated as **separate systems** to keep this service focused, testable, and auditable.

---

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the dataset
Download the [UCI Credit Card Default dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) and place it at:
```
data/raw/default of credit card clients.xls
```

### 3. Train and produce artifacts
```bash
python training/train_v1.py
```
This writes `artifacts/preprocessor.joblib` and `artifacts/model_v1.joblib`.

### 4. Run the API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 5. Run with Docker
```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

---

## Summary

This repository reflects a **production-oriented ML workflow** with emphasis on:

- Separation of training and inference
- Artifact versioning and immutability
- Deterministic, reproducible predictions
- Clear system boundaries and contracts

The goal is not to build the most complex model, but to build a system that could realistically be **owned, deployed, and reasoned about** in production.

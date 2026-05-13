import pandas as pd
from pathlib import Path

# Ensure output directory exists
Path("data/processed").mkdir(parents=True, exist_ok=True)

# Load raw dataset
df = pd.read_excel(
    "data/raw/default of credit card clients.xls",
    header=1
)

print("Loaded raw data with shape:", df.shape)
print("Columns:", list(df.columns))

# Drop ID + label (CORRECT label name)
df = df.drop(columns=["ID", "default payment next month"])

# Take sample rows
sample = df.head(100)

# Save inference input
out_path = "data/processed/sample_inputs.csv"
sample.to_csv(out_path, index=False)

print("✅ sample_inputs.csv created at", out_path)
print("Shape:", sample.shape)

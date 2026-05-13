import pandas as pd
from inference.predict import predict_batch

df = pd.read_csv("data/processed/sample_inputs.csv")

results = predict_batch(df)

for r in results:
    print(r)

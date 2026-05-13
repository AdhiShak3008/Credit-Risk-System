from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_preprocessor():
    """
    Builds preprocessing pipeline.
    This object must be FIT ONLY during training
    and reused identically during inference.
    """

    # categorical (encoded as ints but NOT numeric)
    categorical_features = [
        "SEX",
        "EDUCATION",
        "MARRIAGE"
    ]

    # numeric continuous features
    numeric_features = [
        "LIMIT_BAL",
        "AGE",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]

    # ordinal-ish delinquency features (leave numeric for v1)
    ordinal_features = [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("ord", StandardScaler(), ordinal_features),
        ],
        remainder="drop"
    )

    return preprocessor

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ml.data.preprocessing import build_preprocessor


def build_logistic_regression():
    model = LogisticRegression(
        C=1.0,
        max_iter=5000,
        tol=1e-3,
        class_weight="balanced",
        solver="saga",
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("classifier", model),
    ])

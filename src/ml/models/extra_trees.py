from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

from src.ml.data.preprocessing import build_preprocessor


def build_extra_trees():
    model = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", model),
    ])

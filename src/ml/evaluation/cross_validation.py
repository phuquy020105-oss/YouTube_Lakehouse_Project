import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from src.ml.data.preprocessing import CLASS_NAMES, RANDOM_STATE


SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
}


def run_cross_validation(
    models,
    X_train,
    y_train,
    n_splits=5,
    groups=None,
):
    """Evaluate classifiers with stratified CV, optionally grouped by channel."""

    y_train = pd.Series(y_train).reset_index(drop=True)
    X_train = X_train.reset_index(drop=True)

    class_counts = y_train.value_counts()
    missing_classes = set(CLASS_NAMES) - set(class_counts.index)

    if missing_classes:
        raise ValueError(
            f"Missing classes in training data: {missing_classes}"
        )

    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} samples. "
            f"Current minimum: {class_counts.min()}"
        )

    if groups is None:
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        cv_splits = cv
        print("CV strategy: StratifiedKFold", flush=True)
    else:
        groups = pd.Series(groups).reset_index(drop=True)

        if len(groups) != len(y_train):
            raise ValueError(
                "groups and y_train must contain the same number of rows."
            )

        if groups.isna().any():
            raise ValueError("Group IDs contain NULL values.")

        if groups.nunique() < n_splits:
            raise ValueError(
                f"At least {n_splits} unique groups are required."
            )

        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        cv_splits = list(cv.split(X_train, y_train, groups=groups))

        for fold, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
            train_groups = set(groups.iloc[train_idx])
            valid_groups = set(groups.iloc[valid_idx])
            overlap = train_groups.intersection(valid_groups)

            if overlap:
                raise ValueError(
                    f"Channel overlap detected in CV fold {fold}: "
                    f"{len(overlap)} overlapping groups."
                )

            valid_classes = set(y_train.iloc[valid_idx])
            missing_valid_classes = set(CLASS_NAMES) - valid_classes

            if missing_valid_classes:
                raise ValueError(
                    f"Fold {fold} is missing validation classes: "
                    f"{missing_valid_classes}"
                )

            print(
                f"Fold {fold}: train rows={len(train_idx):,}, "
                f"validation rows={len(valid_idx):,}, "
                f"channel overlap={len(overlap)}",
                flush=True,
            )

        print("CV strategy: StratifiedGroupKFold", flush=True)

    results = {}

    for name, model in models.items():
        print(f"\nCross Validation: {name}", flush=True)

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )

        model_results = {}

        for metric in SCORING:
            fold_scores = scores[f"test_{metric}"]
            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores, ddof=1))

            model_results[metric] = {
                "mean": mean_score,
                "std": std_score,
                "fold_scores": fold_scores.tolist(),
            }

            print(
                f"{metric}: {mean_score:.4f} +/- {std_score:.4f}",
                flush=True,
            )

        results[name] = model_results

    return results

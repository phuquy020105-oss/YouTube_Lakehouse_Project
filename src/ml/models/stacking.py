"""Stacking models for random and channel-group-aware evaluation."""

import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.ml.models.random_forest import build_random_forest
from src.ml.models.logistic_regression import build_logistic_regression
from src.ml.models.extra_trees import build_extra_trees


def _make_group_splits(y_train, groups, n_splits=5, random_state=42):
    """Create leakage-safe OOF splits, with each channel in one fold only."""
    y = np.asarray(y_train)
    group_values = np.asarray(groups)

    if len(y) != len(group_values):
        raise ValueError("y_train and groups must have the same number of rows.")
    if len(y) == 0:
        raise ValueError("Cannot build group splits from an empty training set.")
    if len(np.unique(group_values)) < n_splits:
        raise ValueError(
            f"At least {n_splits} unique groups are required; "
            f"found {len(np.unique(group_values))}."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = list(splitter.split(np.zeros(len(y)), y, group_values))
    validation_counts = np.zeros(len(y), dtype=np.int8)
    all_classes = set(np.unique(y))

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        train_groups = set(group_values[train_idx])
        valid_groups = set(group_values[valid_idx])
        overlap = train_groups.intersection(valid_groups)
        if overlap:
            raise ValueError(
                f"Internal stacking fold {fold} has {len(overlap)} "
                "overlapping groups."
            )

        missing_train_classes = all_classes - set(np.unique(y[train_idx]))
        if missing_train_classes:
            raise ValueError(
                f"Internal stacking fold {fold} training data is missing "
                f"classes: {missing_train_classes}."
            )

        validation_counts[valid_idx] += 1

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Group OOF folds must assign every training row to exactly one "
            "validation fold."
        )

    return splits


def build_stacking(y_train=None, groups=None, n_splits=5):
    """Build StackingClassifier.

    Without y_train/groups, use StratifiedKFold for the legacy random-split
    experiment. For channel-generalization experiments, pass both y_train and
    groups to provide precomputed StratifiedGroupKFold OOF splits.
    """
    if (y_train is None) != (groups is None):
        raise ValueError("Pass both y_train and groups for group-aware stacking.")

    base_models = [
        ("random_forest", build_random_forest()),
        ("logistic_regression", build_logistic_regression()),
        ("extra_trees", build_extra_trees()),
    ]

    if y_train is None:
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42,
        )
    else:
        cv = _make_group_splits(
            y_train=y_train,
            groups=groups,
            n_splits=n_splits,
            random_state=42,
        )

    final_model = LogisticRegression(
        C=1.0,
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )

    return StackingClassifier(
        estimators=base_models,
        final_estimator=final_model,
        cv=cv,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )

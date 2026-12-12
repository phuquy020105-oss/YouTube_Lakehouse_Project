from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml.data.preprocessing import CLASS_NAMES


def evaluate_model(model, X_test, y_test):
    """Evaluate a fitted classifier on holdout data."""

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_test, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test, y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_test, y_pred,
                labels=CLASS_NAMES,
                average="weighted",
                zero_division=0,
            )
        ),
    }

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_NAMES,
    )

    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_names": CLASS_NAMES,
    }

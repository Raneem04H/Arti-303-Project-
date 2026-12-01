import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.dataset_hash import compute_dataset_hash
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision (Macro)": precision_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),
        "Recall (Macro)": recall_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),
        "F1-score (Macro)": f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        ),
        "F1-score (Weighted)": f1_score(
            y_test, predictions,
            average="weighted", zero_division=0
        ),
    }

    return metrics, predictions
def save_confusion_matrix(name, y_test, predictions):
    labels = sorted(y_test.unique())

    matrix = confusion_matrix(
        y_test, predictions, labels=labels
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
    )

    ax.set_title(f"{name} - Confusion Matrix")

    fig.tight_layout()

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    filename = name.lower().replace(" ", "_")

    fig.savefig(
        reports_dir / f"{filename}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Confusion matrix saved for {name}.")

def main():
    metadata_path = Path(
        "models/naive_bayes_metadata.json"
    )

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    dataset_path = Path(
        metadata["config"]["dataset_path"]
    )

    dataset_hash = compute_dataset_hash(dataset_path)

    if dataset_hash != metadata["dataset_sha256"]:
        raise ValueError("Dataset hash mismatch.")

    df = pd.read_csv(dataset_path)

    train_indices = metadata["train_row_indices"]
    test_indices = metadata["test_row_indices"]

    if (
        len(df) != 16338
        or len(train_indices) != 13070
        or len(test_indices) != 3268
        or set(train_indices) & set(test_indices)
        or set(train_indices + test_indices)
        != set(range(len(df)))
    ):
        raise ValueError("Invalid train/test split.")

    test_df = df.iloc[test_indices]

    X_test = test_df[
        metadata["config"]["input_column"]
    ]

    y_test = test_df[
        metadata["config"]["target_column"]
    ]

    models = {
        "Naive Bayes": joblib.load(
            "models/naive_bayes_pipeline.pkl"
        ),
        "Logistic Regression": joblib.load(
            "models/logistic_regression_pipeline.pkl"
        ),
    }

    results = {}

    print("Testing records:", len(X_test))

    for name, model in models.items():
        metrics, predictions = evaluate_model(
            model, X_test, y_test
        )

        results[name] = metrics
        save_confusion_matrix(
            name, y_test, predictions
        )
        print(f"\n{name} - Classification Report")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

    comparison = pd.DataFrame(results).T

    print("\nModel Comparison:")
    print(comparison.round(4).to_string())

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    comparison.to_csv(
        reports_dir / "model_comparison.csv"
    )

    print("\nComparison saved successfully.")


if __name__ == "__main__":
    main()
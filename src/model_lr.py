"""Reusable functions for the Logistic Regression model."""

import logging
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text, TFIDF_TOKEN_PATTERN


logger = logging.getLogger(__name__)


def build_lr_pipeline(C=1.0, max_iter=1000, random_state=42):
    """Build a pipeline with shared cleaning, TF-IDF, and Logistic Regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            token_pattern=TFIDF_TOKEN_PATTERN,
            lowercase=False,
            ngram_range=(1, 1),
        )),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )),
    ])


def train_model(texts, labels, C=1.0, max_iter=1000, random_state=42):
    """Train the Logistic Regression pipeline."""
    if len(texts) == 0:
        raise ValueError("Training data must not be empty.")

    if len(texts) != len(labels):
        raise ValueError("Texts and labels must have the same length.")

    pipeline = build_lr_pipeline(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
    )

    pipeline.fit(texts, labels)

    logger.info(
        "Logistic Regression trained on %d tickets.",
        len(texts),
    )

    return pipeline


def predict_ticket(text, pipeline):
    """Validate a ticket and predict its support queue."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string.")

    if not clean_text(text):
        raise ValueError("Ticket contains no usable text after cleaning.")

    return str(pipeline.predict([text.strip()])[0])


def save_model(pipeline, file_path):
    """Save a trained pipeline and return its path."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, file_path)
    logger.info("Pipeline saved to %s", file_path)

    return file_path


def load_model(file_path):
    """Load a saved pipeline."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Model file not found: {file_path}")

    pipeline = joblib.load(file_path)
    logger.info("Pipeline loaded from %s", file_path)

    return pipeline

if __name__ == "__main__":
    import json
    import hashlib
    import pandas as pd

    metadata_path = Path("models/naive_bayes_metadata.json")

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    dataset_path = Path(metadata["config"]["dataset_path"])

    dataset_hash = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    if dataset_hash != metadata["dataset_sha256"]:
        raise ValueError("Dataset does not match Naive Bayes metadata.")

    df = pd.read_csv(dataset_path)

    train_indices = metadata["train_row_indices"]
    test_indices = metadata["test_row_indices"]

    if (
        len(train_indices) != 13070
        or len(test_indices) != 3268
        or len(df) != 16338
        or set(train_indices) & set(test_indices)
        or set(train_indices + test_indices) != set(range(len(df)))
    ):
        raise ValueError("Invalid train/test split.")

    train_df = df.iloc[train_indices]
    test_df = df.iloc[test_indices]

    input_column = metadata["config"]["input_column"]
    target_column = metadata["config"]["target_column"]

    X_train = train_df[input_column]
    y_train = train_df[target_column]

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training Logistic Regression...")

    pipeline = train_model(X_train, y_train)

    model_path = save_model(
        pipeline,
        "models/logistic_regression_pipeline.pkl",
    )

    print("Training completed successfully.")
    print("Vocabulary size:", len(
        pipeline.named_steps["tfidf"].vocabulary_
    ))
    print("Classes:", len(
        pipeline.named_steps["classifier"].classes_
    ))
    print("Model saved to:", model_path)
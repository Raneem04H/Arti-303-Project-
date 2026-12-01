"""Reusable functions for the experimental Naive Bayes model."""

import logging
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from src.preprocessing import clean_text, TFIDF_TOKEN_PATTERN 


logger = logging.getLogger(__name__)


def build_nb_pipeline(alpha=1.0):
    """Build a pipeline with shared cleaning, TF-IDF, and Naive Bayes."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            token_pattern=TFIDF_TOKEN_PATTERN,
            lowercase=False,
            ngram_range=(1, 1),
        )),
        ("classifier", MultinomialNB(alpha=alpha)),
    ])

def train_model(texts, labels, alpha=1.0):
    """Train a pipeline using prepared training texts and labels."""
    if len(texts) == 0:
        raise ValueError("Training data must not be empty.")

    if len(texts) != len(labels):
        raise ValueError("Texts and labels must have the same length.")

    pipeline = build_nb_pipeline(alpha=alpha)
    pipeline.fit(texts, labels)

    logger.info("Naive Bayes trained on %d tickets.", len(texts))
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
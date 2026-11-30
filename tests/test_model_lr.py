import pytest
from sklearn.linear_model import LogisticRegression

from src.model_lr import (
    build_lr_pipeline,
    train_model,
    predict_ticket,
    save_model,
    load_model,
)
from src.preprocessing import clean_text, TFIDF_TOKEN_PATTERN


@pytest.fixture
def trained_model():
    texts = [
        "Payment failed during checkout",
        "Invoice and billing problem",
        "Laptop is not working",
        "Computer software technical error",
    ]

    labels = [
        "Billing and Payments",
        "Billing and Payments",
        "Technical Support",
        "Technical Support",
    ]

    return train_model(texts, labels)


def test_pipeline_structure():
    pipeline = build_lr_pipeline()

    assert isinstance(
        pipeline.named_steps["classifier"],
        LogisticRegression,
    )


def test_shared_preprocessing():
    pipeline = build_lr_pipeline()
    tfidf = pipeline.named_steps["tfidf"]

    assert tfidf.preprocessor is clean_text
    assert tfidf.token_pattern == TFIDF_TOKEN_PATTERN
    assert tfidf.lowercase is False
    assert tfidf.ngram_range == (1, 1)


def test_training(trained_model):
    assert len(trained_model.classes_) == 2
    assert len(
        trained_model.named_steps["tfidf"].vocabulary_
    ) > 0


def test_prediction(trained_model):
    result = predict_ticket(
        "Laptop is not working",
        trained_model,
    )

    assert result == "Technical Support"


def test_empty_training_data():
    with pytest.raises(ValueError):
        train_model([], [])


def test_mismatched_training_data():
    with pytest.raises(ValueError):
        train_model(["Payment problem"], [])


@pytest.mark.parametrize("text", ["", "   ", None, 123])
def test_invalid_ticket(text, trained_model):
    with pytest.raises(ValueError):
        predict_ticket(text, trained_model)


def test_save_and_load(trained_model, tmp_path):
    path = tmp_path / "test_lr.pkl"

    save_model(trained_model, path)
    assert path.is_file()

    loaded_model = load_model(path)

    text = "Payment failed during checkout"

    assert predict_ticket(
        text, trained_model
    ) == predict_ticket(
        text, loaded_model
    )


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pkl")
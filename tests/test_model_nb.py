import pytest

from src.model_nb import (
    train_model,
    predict_ticket,
    save_model,
    load_model,
)


@pytest.fixture
def trained_pipeline():
    """Create a small model using synthetic test data."""
    texts = [
        "Payment charged twice on my invoice",
        "Please refund the extra payment",
        "My subscription bill is incorrect",
        "The application crashes during login",
        "Cannot connect to the server",
        "Software installation fails with an error",
    ]

    labels = [
        "Billing",
        "Billing",
        "Billing",
        "Technical",
        "Technical",
        "Technical",
    ]

    return train_model(texts, labels)


def test_prediction_returns_known_label(trained_pipeline):
    prediction = predict_ticket(
        "My payment was charged twice",
        trained_pipeline,
    )

    assert isinstance(prediction, str)
    assert prediction in trained_pipeline.classes_


@pytest.mark.parametrize("text", ["", "   ", None, 123, []])
def test_invalid_ticket_is_rejected(text, trained_pipeline):
    with pytest.raises(ValueError):
        predict_ticket(text, trained_pipeline)


def test_empty_training_data_is_rejected():
    with pytest.raises(ValueError):
        train_model([], [])


def test_mismatched_training_lengths_are_rejected():
    with pytest.raises(ValueError):
        train_model(["A customer ticket"], [])


def test_save_and_load_preserve_predictions(trained_pipeline, tmp_path):
    model_path = tmp_path / "models" / "test_pipeline.pkl"
    tickets = ["Payment refund request", "Application login error"]

    expected = trained_pipeline.predict(tickets)

    save_model(trained_pipeline, model_path)
    restored_pipeline = load_model(model_path)

    actual = restored_pipeline.predict(tickets)
    assert actual.tolist() == expected.tolist()


def test_missing_model_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing_model.pkl") 
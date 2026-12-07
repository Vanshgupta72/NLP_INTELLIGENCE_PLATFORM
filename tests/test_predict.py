from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from src.predict import (
    load_artifact,
    predict_sentiment,
    predict_spam,
)


def test_sentiment_returns_valid_label():
    result = predict_sentiment("I absolutely loved this movie!")
    assert result in {"Positive", "Negative"}


def test_spam_returns_valid_label():
    result = predict_spam("Congratulations! You have won a free prize. Call now!")
    assert result in {"SPAM", "HAM"}


def test_sentiment_rejects_empty_input():
    with pytest.raises(ValueError):
        predict_sentiment("")


def test_spam_rejects_empty_input():
    with pytest.raises(ValueError):
        predict_spam("")


def test_artifact_loader_caches_loaded_objects():
    loaded_object = object()
    load_artifact.cache_clear()

    try:
        with TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "test-artifact.joblib"
            artifact_path.touch()

            with patch("src.predict.joblib.load", return_value=loaded_object) as loader:
                first = load_artifact(artifact_path)
                second = load_artifact(artifact_path)

            assert first is second
            loader.assert_called_once_with(artifact_path)
    finally:
        load_artifact.cache_clear()

import pytest
from src.predict import predict_sentiment, predict_spam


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

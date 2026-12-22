from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas import ForecastRequest


def test_forecast_request_normalizes_ticker_and_defaults_to_classification() -> None:
    request = ForecastRequest.model_validate({"ticker": " brk.b ", "date": "2024-02-29"})

    assert request.ticker == "BRK.B"
    assert request.date == date(2024, 2, 29)
    assert request.model == "classification"


@pytest.mark.parametrize("model", ["classification", "regression", "both"])
def test_forecast_request_accepts_model_selection(model: str) -> None:
    request = ForecastRequest.model_validate({"ticker": "C", "date": "2024-01-02", "model": model})
    assert request.model == model


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ticker", "   "),
        ("ticker", "ABCDEFGHIJK"),
        ("ticker", "abcdefghi\u00df"),  # Uppercase expands the last character to SS.
        ("ticker", 123),
        ("date", "2023-02-29"),
        ("date", "2024-1-2"),
        ("date", "2024-01-02T00:00:00"),
        ("date", 1704153600),
        ("date", "1704153600"),
        ("model", "unknown"),
        ("unexpected", True),
    ],
)
def test_forecast_request_rejects_invalid_fields(field: str, value: object) -> None:
    payload: dict[str, object] = {"ticker": "AAPL", "date": "2024-01-02"}
    payload[field] = value
    with pytest.raises(ValidationError) as error:
        ForecastRequest.model_validate(payload)
    assert error.value.errors()[0]["loc"] == (field,)

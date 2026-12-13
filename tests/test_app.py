import pandas as pd
import pytest

from app import NUMBERS, app, read_form
from churn.components.data_transformation import prepare
from churn.config import FEATURES


def valid_form():
    return {"tenure": "12", "MonthlyCharges": "70", "TotalCharges": "840",
            "Contract": "Month-to-month", "InternetService": "DSL",
            "PaymentMethod": "Mailed check", "TechSupport": "No",
            "OnlineSecurity": "No", "PaperlessBilling": "Yes"}


def test_blank_total_charges_becomes_missing():
    row = {**valid_form(), "TotalCharges": " "}
    assert pd.isna(prepare(pd.DataFrame([row], columns=FEATURES))["TotalCharges"][0])


def test_valid_form_is_parsed():
    assert read_form(valid_form())["tenure"] == 12.0


@pytest.mark.parametrize("field,value", [("tenure", "-1"), ("tenure", "nan"),
                                         ("MonthlyCharges", "abc"), ("Contract", "Forever")])
def test_bad_input_is_rejected(field, value):
    with pytest.raises(ValueError):
        read_form({**valid_form(), field: value})


def test_pages_load():
    client = app.test_client()
    assert client.get("/health").json == {"status": "ok"}
    assert client.get("/").status_code == 200
    assert client.get("/?lang=en").status_code == 200
    assert client.post("/", data={}).status_code == 400

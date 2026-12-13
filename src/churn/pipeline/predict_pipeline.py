"""Load the saved model and score one customer."""
from functools import lru_cache

import joblib
import pandas as pd

from ..components.data_transformation import prepare
from ..config import ARTIFACTS, FEATURES


@lru_cache(maxsize=1)
def load_model() -> dict:
    path = ARTIFACTS / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("No model yet. Run: python -m churn.pipeline.train_pipeline")
    return joblib.load(path)


def predict(customer: dict) -> tuple[float, bool]:
    saved = load_model()
    row = prepare(pd.DataFrame([customer], columns=FEATURES))
    score = float(saved["model"].predict_proba(row)[0, 1])
    return score, score >= saved["threshold"]

"""Stage 2: turn raw columns into numbers a model can read."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import CATEGORICAL, FEATURES, NUMERIC


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """TotalCharges arrives as text and is blank for brand-new customers."""
    out = df[FEATURES].copy()
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])

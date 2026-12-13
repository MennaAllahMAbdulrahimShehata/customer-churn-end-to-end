"""Stage 1: fetch the raw data and split it."""
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import ARTIFACTS, DATA_URL, SEED, TARGET
from ..logger import get_logger

log = get_logger(__name__)


def ingest() -> tuple[pd.DataFrame, pd.DataFrame]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    raw_path = ARTIFACTS / "raw.csv"
    if not raw_path.exists():
        log.info("Downloading data")
        pd.read_csv(DATA_URL).to_csv(raw_path, index=False)
    df = pd.read_csv(raw_path)
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    log.info("Loaded %d rows: %d train, %d test", len(df), len(train), len(test))
    return train, test

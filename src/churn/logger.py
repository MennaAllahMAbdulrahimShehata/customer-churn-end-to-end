import logging

from .config import LOGS


def get_logger(name: str) -> logging.Logger:
    """Log to the screen and to logs/pipeline.log."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        LOGS.mkdir(parents=True, exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(LOGS / "pipeline.log")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

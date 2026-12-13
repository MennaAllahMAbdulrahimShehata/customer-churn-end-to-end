"""Run all stages:  python -m churn.pipeline.train_pipeline"""
import json

import joblib
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict

from ..components.data_ingestion import ingest
from ..components.data_transformation import prepare
from ..components.model_trainer import train_best
from ..config import ARTIFACTS, TARGET
from ..exception import PipelineError
from ..logger import get_logger

log = get_logger(__name__)


def run() -> dict:
    stage = "data ingestion"
    try:
        train, test = ingest()
        stage = "data transformation"
        X_train, X_test = prepare(train), prepare(test)
        y_train, y_test = train[TARGET].eq("Yes"), test[TARGET].eq("Yes")
        stage = "model training"
        name, model, cv_scores = train_best(X_train, y_train)
        # Pick the decision threshold from out-of-fold predictions, never from the test set.
        oof = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_train, oof)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        threshold = float(thresholds[f1[:-1].argmax()])
        stage = "evaluation"
        probability = model.predict_proba(X_test)[:, 1]
        pred = probability >= threshold
        report = {
            "best_model": name, "cv_roc_auc": cv_scores, "threshold": threshold,
            "test_size": len(test),
            "test": {"roc_auc": roc_auc_score(y_test, probability),
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred)},
            "baseline_accuracy": float((~y_test).mean()),
        }
        joblib.dump({"model": model, "threshold": threshold}, ARTIFACTS / "model.joblib")
        (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
        log.info("Test: %s", report["test"])
        return report
    except Exception as error:
        log.exception("Pipeline failed at %s", stage)
        raise PipelineError(stage, error) from error


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

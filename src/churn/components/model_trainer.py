"""Stage 3: tune several models with grid search and keep the best."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ..config import SEED
from ..logger import get_logger
from .data_transformation import preprocessor

log = get_logger(__name__)

SEARCH = {
    "logistic_regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(random_state=SEED),
                      {"model__n_estimators": [200], "model__min_samples_leaf": [5, 15]}),
    "gradient_boosting": (GradientBoostingClassifier(random_state=SEED),
                          {"model__n_estimators": [100, 200], "model__max_depth": [2, 3],
                           "model__learning_rate": [0.05]}),
}


def train_best(X, y) -> tuple:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, (model, grid) in SEARCH.items():
        search = GridSearchCV(Pipeline([("prepare", preprocessor()), ("model", model)]),
                              grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X, y)
        results[name] = search
        log.info("%s: CV ROC AUC %.4f %s", name, search.best_score_, search.best_params_)
    best = max(results, key=lambda n: results[n].best_score_)
    return best, results[best].best_estimator_, {n: s.best_score_ for n, s in results.items()}

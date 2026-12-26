"""The models and the settings tried for each. Every model gets the same number of tries."""

from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.ordered_logit import OrderedLogit

TRIES = 24
ROLLING_WINDOWS = [(5,), (10,), (5, 10)]  # also tuned, for every model
ALPHAS = [1, 10, 30, 100, 300, 1000, 3000, 10000]

SPACES = {
    "random_forest": {
        "max_depth": [4, 6, 8, 10, 14, None], "min_samples_leaf": [5, 10, 20, 40, 80],
        "max_features": ["sqrt", 0.2, 0.4]},
    "xgboost": {
        "n_estimators": [100, 200, 300, 500], "learning_rate": [0.01, 0.02, 0.03, 0.05],
        "max_depth": [2, 3, 4, 5], "min_child_weight": [1, 5, 20, 50], "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.4, 0.7, 1.0], "reg_lambda": [1, 5, 20, 50]},
    "catboost": {
        "iterations": [200, 300, 500, 800], "learning_rate": [0.01, 0.02, 0.03, 0.05],
        "depth": [3, 4, 5, 6], "l2_leaf_reg": [1, 3, 10, 30], "rsm": [0.5, 1.0]},
    "logistic_regression": {"alpha": ALPHAS},
    "ordered_logit": {"alpha": ALPHAS},
}
SEEDED = {"random_forest", "xgboost", "catboost"}  # results depend on a random seed


def settings_to_try(name):
    """The same settings are tried with and without xG."""
    space = {**SPACES[name], "windows": ROLLING_WINDOWS}
    return list(ParameterSampler(space, n_iter=TRIES, random_state=0))


def make_model(name, setting, seed=0, threads=2):
    setting = {k: v for k, v in setting.items() if k != "windows"}
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=threads, **setting)
    if name == "xgboost":
        return XGBClassifier(objective="multi:softprob", tree_method="hist", random_state=seed,
                             n_jobs=threads, **setting)
    if name == "catboost":
        return CatBoostClassifier(loss_function="MultiClass", random_seed=seed, thread_count=threads,
                                  verbose=False, allow_writing_files=False, **setting)
    # linear models: the scaler is part of the model, so it is fitted on training data only
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **setting))
    if name == "ordered_logit":
        return make_pipeline(StandardScaler(), OrderedLogit(**setting))
    raise ValueError(f"unknown model {name}")

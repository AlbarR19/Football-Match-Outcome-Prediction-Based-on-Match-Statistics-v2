"""Tune and train every model, with and without xG. Never uses the test season.

Tuning: for each setting, train on the seasons before and predict the next one, for 2020/21 to
2023/24. The best setting (lowest average log loss) is then trained on 2018/19 to 2023/24 and
predicts the validation season, 2024/25.

    python -m src.train                          # all models
    python -m src.train --models xgboost
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.build_dataset import TABLE_CSV, feature_columns, load_table
from src.data import TRAIN_SEASONS, VALIDATION_SEASON
from src.models import SEEDED, SPACES, make_model, settings_to_try
from src.tune_elo import TUNING_SEASONS

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = TABLE_CSV.parents[1] / "predictions"
FEATURE_SETS = {"without_xg": False, "with_xg": True}
PROBABILITIES = ["p_away", "p_draw", "p_home"]
SEEDS = range(10)


def development_rows(table):
    """Training and validation seasons only."""
    return table[table["season"] <= VALIDATION_SEASON]


def predict(name, setting, xg, train, test, seed=0, threads=2):
    columns = feature_columns(xg, setting["windows"])
    model = make_model(name, setting, seed, threads).fit(train[columns], train["result"])
    return model, model.predict_proba(test[columns])


def tune(name, xg, table, threads):
    if table["season"].max() >= VALIDATION_SEASON:
        raise ValueError("tuning must only see seasons before validation")
    rows = []
    for setting in settings_to_try(name):
        losses = {}
        for season in TUNING_SEASONS:
            train, test = table[table["season"] < season], table[table["season"] == season]
            losses[season] = log_loss(test["result"], predict(name, setting, xg, train, test, 0, threads)[1])
        rows.append({"setting": setting, **losses, "log_loss": np.mean(list(losses.values()))})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def run(name, table, threads):
    table = development_rows(table)
    train = table[table["season"].isin(TRAIN_SEASONS)]
    validation = table[table["season"] == VALIDATION_SEASON]
    tuning, predictions = [], []
    for label, xg in FEATURE_SETS.items():
        results = tune(name, xg, train, threads)
        tuning.append(results.assign(features=label))
        best = results.loc[0, "setting"]
        for seed in SEEDS if name in SEEDED else [0]:
            model, probs = predict(name, best, xg, train, validation, seed, threads)
            predictions.append(pd.DataFrame(probs, columns=PROBABILITIES, index=validation.index)
                               .assign(features=label, seed=seed))
            if seed == 0:
                joblib.dump(model, ROOT / "models" / f"{name}_{label}.pkl")
        print(f"{name} {label}: tuning log loss {results.loc[0, 'log_loss']:.4f}, best {best}", flush=True)
    pd.concat(tuning).to_csv(ROOT / "results" / f"tuning_{name}.csv", index=False, float_format="%.5f")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).rename_axis("row").to_csv(PREDICTIONS / f"validation_{name}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(SPACES), choices=list(SPACES))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    table = load_table()
    for name in args.models:
        run(name, table, args.threads)


if __name__ == "__main__":
    main()

"""Score every model on the validation season, and measure what the xG features add.

    python -m src.evaluate
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from src.build_dataset import RESULTS, load_table
from src.data import TRAIN_SEASONS, VALIDATION_SEASON
from src.models import SPACES
from src.train import PREDICTIONS, PROBABILITIES

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DRAW = RESULTS.index("D")


def match_losses(actual, probs):
    """Log loss and Brier score of each match (Brier: 0 is perfect, 2 is worst)."""
    actual = np.asarray(actual)
    log = -np.log(np.clip(probs[np.arange(len(actual)), actual], 1e-15, 1))
    brier = ((probs - np.eye(3)[actual]) ** 2).sum(axis=1)
    return log, brier


def score(actual, probs):
    actual = np.asarray(actual)
    log, brier = match_losses(actual, probs)
    picked = probs.argmax(axis=1)
    return {"accuracy": (picked == actual).mean(),
            "macro_f1": f1_score(actual, picked, average="macro", zero_division=0),
            "log_loss": log.mean(), "brier": brier.mean(),
            "draw_recall": (picked[actual == DRAW] == DRAW).mean()}


def baselines(train, test):
    """Always-home (with past result rates as its probabilities), Elo only, and Dixon-Coles alone."""
    rates = np.bincount(train["result"], minlength=3) / len(train)
    elo = LogisticRegression(alpha=1e-6).fit(train[["elo_diff"]] / 100, train["result"])
    return {"always_home": np.tile(rates, (len(test), 1)),
            "elo_only": elo.predict_proba(test[["elo_diff"]] / 100),
            "dixon_coles": test[["dc_p_away", "dc_p_draw", "dc_p_home"]].to_numpy()}


def bootstrap_interval(differences, draws=5000):
    """95% interval of the average difference, resampling matches."""
    rng = np.random.default_rng(0)
    n = len(differences)
    means = [differences[rng.integers(0, n, n)].mean() for _ in range(draws)]
    return np.percentile(means, [2.5, 97.5])


def load_predictions(name):
    """{(feature set, seed): probabilities}, in the row order of the validation season."""
    frame = pd.read_csv(PREDICTIONS / f"validation_{name}.csv")
    return {key: part.sort_values("row")[PROBABILITIES].to_numpy()
            for key, part in frame.groupby(["features", "seed"])}


def compare(train, test, predictions):
    """Score baselines and models on `test`.

    `predictions` maps a model name to {(feature set, seed): probabilities}. Returns the metrics,
    the effect of xG, the confusion matrices, and each match's change in log loss with xG
    (one row per model).
    """
    actual = test["result"].to_numpy()
    rows, effects, final, changes = [], [], {}, []
    for name, probs in baselines(train, test).items():
        rows.append({"model": name, "features": "-", **score(actual, probs)})
        final[name, "-"] = probs
    for name, by_run in predictions.items():
        losses = {}
        for features in ("without_xg", "with_xg"):
            runs = [p for (f, _), p in by_run.items() if f == features]
            scores = pd.DataFrame([score(actual, p) for p in runs])
            rows.append({"model": name, "features": features, **scores.mean(),
                         "log_loss_seed_sd": scores["log_loss"].std() if len(runs) > 1 else 0.0,
                         "accuracy_seed_sd": scores["accuracy"].std() if len(runs) > 1 else 0.0})
            losses[features] = np.array([match_losses(actual, p)[0] for p in runs])
            final[name, features] = np.mean(runs, axis=0)
        difference = losses["with_xg"] - losses["without_xg"]
        changes.append(difference.mean(axis=0))
        by_seed = difference.mean(axis=1)
        effects.append({"model": name, **effect(changes[-1]),
                        "seeds_better_with_xg": f"{(by_seed < 0).sum()}/{len(by_seed)}"})
    changes = np.array(changes)
    effects.append({"model": "average of all models", **effect(changes.mean(axis=0))})
    matrices = pd.DataFrame([
        {"model": name, "features": features, "actual": RESULTS[k],
         **{f"predicted_{r}": n for r, n in zip(RESULTS, row)}}
        for (name, features), probs in final.items()
        for k, row in enumerate(confusion_matrix(actual, probs.argmax(axis=1), labels=[0, 1, 2]))])
    return pd.DataFrame(rows), pd.DataFrame(effects), matrices, changes


def effect(changes):
    low, high = bootstrap_interval(changes)
    return {"log_loss_change_with_xg": changes.mean(), "low_95": low, "high_95": high}


def report(title, metrics, effects, matrices, prefix):
    for name, frame in (("metrics", metrics), ("xg_effect", effects), ("confusion", matrices)):
        frame.round(5).to_csv(RESULTS_DIR / f"{prefix}_{name}.csv", index=False)
    print(f"{title}\n\n{metrics.round(4).to_string(index=False, na_rep='')}")
    print("\nWhat xG adds (negative = better with xG)")
    print(effects.round(4).to_string(index=False, na_rep=""))


def main():
    table = load_table()
    train = table[table["season"].isin(TRAIN_SEASONS)]
    test = table[table["season"] == VALIDATION_SEASON]
    metrics, effects, matrices, _ = compare(train, test, {n: load_predictions(n) for n in SPACES})
    report(f"Validation season 2024/25, {len(test)} matches", metrics, effects, matrices, "validation")


if __name__ == "__main__":
    main()

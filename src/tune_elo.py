"""Choose the Elo settings. Never uses the test season.

Each setting is scored by an Elo-only logistic regression: train on the seasons before,
predict the next one, for 2020/21 to 2023/24. The validation season (2024/25) is not used
to choose; it only checks the choice.

Home advantage is not tuned, because log loss barely reacts to it (0.0003 between 20 and 140).
It is set to the value that matches average home results in the training seasons.

    python -m src.tune_elo
"""

from itertools import product
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.data import TEST_SEASON, TRAIN_SEASONS, VALIDATION_SEASON, WARMUP_SEASON, load_matches
from src.features.elo import EloParams, add_elo, expected_score

RESULTS_CSV = Path(__file__).resolve().parents[1] / "results" / "elo_tuning.csv"
TUNING_SEASONS = [2020, 2021, 2022, 2023]
GRID = {"k": [5, 7.5, 10, 12.5, 15, 20, 25, 30, 35], "goal_margin": [False, True]}
CLASSES = ["A", "D", "H"]


def predict_season(rated, season, features=("elo_diff",)):
    """Train on every season after warm-up and before `season`; return its probabilities."""
    train = rated[(rated["season"] > WARMUP_SEASON) & (rated["season"] < season)]
    test = rated[rated["season"] == season]
    model = LogisticRegression(alpha=1e-6, max_iter=1000)  # practically no regularisation
    x = list(features)
    model.fit(train[x] / 100, train["FTR"])
    return test["FTR"], model.predict_proba(test[x] / 100)


def season_log_loss(rated, season):
    actual, probs = predict_season(rated, season)
    return log_loss(actual, probs, labels=CLASSES)


def estimate_home_advantage(rated):
    """Rating points at which expected home results equal the actual ones on average."""
    train = rated[rated["season"].isin(TRAIN_SEASONS)]
    actual = train["FTR"].map({"H": 1, "D": 0.5, "A": 0}).mean()
    return min(range(0, 201), key=lambda h: abs(expected_score(train["elo_diff"] + h).mean() - actual))


def score_setting(matches, setting):
    rated = add_elo(matches, EloParams(**setting))
    losses = {s: season_log_loss(rated, s) for s in TUNING_SEASONS}
    return {**setting, **losses, "log_loss": sum(losses.values()) / len(losses)}


def tune(matches):
    if matches["season"].max() >= VALIDATION_SEASON:
        raise ValueError("tuning must only see seasons before validation")
    settings = [dict(zip(GRID, values)) for values in product(*GRID.values())]
    rows = Parallel(n_jobs=4)(delayed(score_setting)(matches, s) for s in settings)
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def main():
    matches = load_matches()
    matches = matches[matches["season"] < TEST_SEASON]
    table = tune(matches[matches["season"] < VALIDATION_SEASON])
    table.round(5).to_csv(RESULTS_CSV, index=False)
    print(table.head(10).round(4).to_string(index=False))
    print("...\n" + table.tail(3).round(4).to_string(index=False))
    print(f"\nHome advantage in the training seasons: {estimate_home_advantage(add_elo(matches))} points")
    # Elo uses win/draw/loss only (goals belong to Dixon-Coles); goal margin is for comparison
    for margin in (False, True):
        row = table[table["goal_margin"] == margin].iloc[0]
        best = EloParams(**{name: row[name] for name in GRID})
        loss = season_log_loss(add_elo(matches, best), VALIDATION_SEASON)
        print(f"\nBest with goal_margin={margin}: k={best.k}, "
              f"log loss {row['log_loss']:.4f}, validation 2024/25 {loss:.4f}")


if __name__ == "__main__":
    main()

"""Choose the Dixon-Coles settings. Never uses the test season.

Each setting is scored on the model's own win/draw/loss probabilities for 2020/21 to 2023/24.
The validation season (2024/25) is not used to choose; it only checks the choice.

    python -m src.tune_dixon_coles
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import VALIDATION_SEASON, load_matches
from src.features.dixon_coles import PROBABILITIES, DixonColesParams, add_dixon_coles
from src.tune_elo import TUNING_SEASONS

RESULTS_CSV = Path(__file__).resolve().parents[1] / "results" / "dixon_coles_tuning.csv"
GRID = {"half_life": [180, 270, 365, 540], "spread": [0.2, 0.3, 0.4, 0.5, 0.7, 1.0]}


def season_log_loss(rated, season):
    games = rated[rated["season"] == season]
    column = games["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    chosen = games[PROBABILITIES].to_numpy()[np.arange(len(games)), column]
    return -np.log(chosen).mean()


def score_setting(matches, setting):
    rated = add_dixon_coles(matches, DixonColesParams(**setting), seasons=TUNING_SEASONS, n_jobs=1)
    losses = {s: season_log_loss(rated, s) for s in TUNING_SEASONS}
    return {**setting, **losses, "log_loss": sum(losses.values()) / len(losses)}


def tune(matches):
    if matches["season"].max() >= VALIDATION_SEASON:
        raise ValueError("tuning must only see seasons before validation")
    settings = [dict(zip(GRID, values)) for values in product(*GRID.values())]
    rows = Parallel(n_jobs=5)(delayed(score_setting)(matches, s) for s in settings)
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def main():
    matches = load_matches()
    matches = matches[matches["season"] <= VALIDATION_SEASON]
    table = tune(matches[matches["season"] < VALIDATION_SEASON])
    table.round(5).to_csv(RESULTS_CSV, index=False)
    print(table.pivot(index="half_life", columns="spread", values="log_loss").round(4).to_string())
    best = DixonColesParams(**{name: float(table.loc[0, name]) for name in GRID})
    rated = add_dixon_coles(matches, best, seasons=[VALIDATION_SEASON])
    print(f"\nBest: {best}, log loss {table.loc[0, 'log_loss']:.4f}, "
          f"validation 2024/25 {season_log_loss(rated, VALIDATION_SEASON):.4f}")


if __name__ == "__main__":
    main()

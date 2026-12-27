"""Split the saved validation and test predictions by league. Nothing is retrained.

    python -m src.per_league

The split was added after the final test, so it describes the result and is not a new test.
"""

import pandas as pd

from src.build_dataset import load_table
from src.data import TEST_SEASON, VALIDATION_SEASON
from src.evaluate import RESULTS_DIR, compare, effect
from src.models import SPACES
from src.train import PREDICTIONS, PROBABILITIES


def load_saved(prefix):
    """Saved predictions of all models in one frame, indexed by table row."""
    if prefix == "test":
        frame = pd.read_csv(PREDICTIONS / "test.csv")
    else:
        frame = pd.concat(pd.read_csv(PREDICTIONS / f"validation_{n}.csv").assign(model=n) for n in SPACES)
    return frame.set_index("row")


def split_by_league(train, test, saved):
    """One row per league: average scores of the models, the baselines, and the effect of xG."""
    runs = {}
    for (name, features, seed), part in saved.groupby(["model", "features", "seed"], sort=False):
        runs.setdefault(name, {})[features, seed] = part[PROBABILITIES].reindex(test.index)
    rows = []
    for league, matches in test.groupby("league"):
        subset = {n: {key: p.loc[matches.index].to_numpy() for key, p in by_run.items()}
                  for n, by_run in runs.items()}
        metrics, _, _, changes = compare(train, matches, subset)
        row = {"league": league, "matches": len(matches)}
        for features in ("without_xg", "with_xg"):
            models = metrics[metrics["features"] == features]
            row[f"accuracy_{features}"] = models["accuracy"].mean()
            row[f"log_loss_{features}"] = models["log_loss"].mean()
        for _, baseline in metrics[metrics["features"] == "-"].iterrows():
            row[f"accuracy_{baseline['model']}"] = baseline["accuracy"]
            row[f"log_loss_{baseline['model']}"] = baseline["log_loss"]
        rows.append({**row, **effect(changes.mean(axis=0))})
    return pd.DataFrame(rows)


def main():
    table = load_table()
    for prefix, season in (("validation", VALIDATION_SEASON), ("test", TEST_SEASON)):
        train, test = table[table["season"] < season], table[table["season"] == season]
        leagues = split_by_league(train, test, load_saved(prefix))
        leagues.round(5).to_csv(RESULTS_DIR / f"{prefix}_per_league.csv", index=False)
        print(f"\n{prefix}, {len(test)} matches\n{leagues.round(4).T.to_string(header=False)}")


if __name__ == "__main__":
    main()

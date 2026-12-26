"""Build one pre-match table: a row per match with its result and every feature.

Only the columns listed here are kept, so the match's own stats (goals, half-time score,
shots, corners, cards, xG) can never reach a model.

    python -m src.build_dataset
"""

import pandas as pd

from src.data import MATCHES_CSV, WARMUP_SEASON, load_matches
from src.features.dixon_coles import DC_COLUMNS, add_dixon_coles
from src.features.elo import add_elo
from src.features.rolling import WINDOWS, add_rolling, rolling_columns

TABLE_CSV = MATCHES_CSV.parents[1] / "features" / "pre_match.csv"
ID_COLUMNS = ["league", "season", "Date", "HomeTeam", "AwayTeam"]
ELO_COLUMNS = ["home_elo", "away_elo", "elo_diff"]
RESULTS = ["A", "D", "H"]  # in order: away win < draw < home win; models use 0, 1, 2


def feature_columns(xg=True, windows=WINDOWS):
    """Model inputs. The two versions differ only in the xG rolling columns."""
    return ELO_COLUMNS + DC_COLUMNS + rolling_columns(windows, xg=xg)


def build_table(matches):
    """Features and result for every match after the warm-up season."""
    table = add_dixon_coles(add_rolling(add_elo(matches)))
    table["result"] = table["FTR"].map({r: i for i, r in enumerate(RESULTS)})
    table = table.loc[table["season"] > WARMUP_SEASON, ID_COLUMNS + ["result"] + feature_columns()]
    if table.isna().any().any():
        raise ValueError("the table has missing values")
    return table


def load_table(path=TABLE_CSV):
    return pd.read_csv(path, parse_dates=["Date"])


def main():
    table = build_table(load_matches())
    TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_CSV, index=False)
    print(f"{len(table)} matches, {len(feature_columns())} features with xG, "
          f"{len(feature_columns(xg=False))} without -> {TABLE_CSV}")


if __name__ == "__main__":
    main()

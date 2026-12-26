"""Load the merged match data."""

from pathlib import Path

import pandas as pd

MATCHES_CSV = Path(__file__).resolve().parents[1] / "data" / "merged" / "all_matches.csv"

WARMUP_SEASON = 2017
TRAIN_SEASONS = list(range(2018, 2024))
VALIDATION_SEASON = 2024
TEST_SEASON = 2025  # final evaluation only

# Matches awarded by a sports court. We use the score on the pitch, because ratings
# should reflect how the teams played: (league, season, home, away) -> (home goals, away goals)
PLAYED_SCORES = {
    ("Bundesliga", 2024, "Union Berlin", "Bochum"): (1, 1),  # awarded 0-2 to Bochum
}


def load_matches(path=MATCHES_CSV):
    """All matches in date order, with awarded results replaced by the score on the pitch."""
    df = pd.read_csv(path, parse_dates=["Date"])
    for (league, season, home, away), (hg, ag) in PLAYED_SCORES.items():
        row = ((df["league"] == league) & (df["season"] == season)
               & (df["HomeTeam"] == home) & (df["AwayTeam"] == away))
        df.loc[row, ["FTHG", "FTAG"]] = [hg, ag]
        df.loc[row, "FTR"] = "H" if hg > ag else "A" if hg < ag else "D"
    return df.sort_values(["Date", "league", "HomeTeam"]).reset_index(drop=True)

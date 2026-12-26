"""Pre-match Elo ratings, computed separately for each league.

1500 is always the average team of the league. The ratings given for a match use only
matches from earlier dates.
"""

from dataclasses import dataclass

import pandas as pd

MEAN = 1500.0


@dataclass(frozen=True)
class EloParams:
    """The default k and home_advantage come from src/tune_elo.py."""

    k: float = 12.5               # how far one result moves a rating
    home_advantage: float = 45.0  # rating points added to the home team
    goal_margin: bool = False     # bigger wins move ratings more
    season_pull: float = 1 / 3    # share of the gap to the mean removed each summer


def expected_score(rating_diff):
    """Expected result (win 1, draw 0.5, loss 0) for a team rated `rating_diff` higher."""
    return 1 / (1 + 10 ** (-rating_diff / 400))


def margin_multiplier(goal_diff):
    """World Football Elo weights: 1, 1.5, 1.75, then +1/8 per extra goal."""
    margin = abs(goal_diff)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return 1.75 + (margin - 3) / 8


def start_season(ratings, teams, season_pull):
    """Ratings for a new season's `teams`, given last season's final ratings.

    Promoted teams take the average rating of the relegated teams. Then every team is
    pulled toward the league average, which is reset to 1500.
    """
    if not ratings:
        return {team: MEAN for team in teams}
    relegated = [r for team, r in ratings.items() if team not in teams]
    promoted_rating = sum(relegated) / len(relegated) if relegated else MEAN
    new = {team: ratings.get(team, promoted_rating) for team in teams}
    average = sum(new.values()) / len(new)
    return {team: MEAN + (1 - season_pull) * (r - average) for team, r in new.items()}


def _league_elo(matches, params):
    rows = {}
    ratings = {}
    for _, season in matches.groupby("season", sort=True):
        # the list of teams is known before a season starts, so this is not leakage
        ratings = start_season(ratings, sorted(set(season["HomeTeam"]) | set(season["AwayTeam"])),
                               params.season_pull)
        for _, day in season.groupby("Date", sort=True):
            games = list(zip(day.index, day["HomeTeam"], day["AwayTeam"], day["FTHG"], day["FTAG"]))
            # rate every match of the day first, and only then use the day's results
            for idx, home, away, _, _ in games:
                rows[idx] = (ratings[home], ratings[away])
            for idx, home, away, home_goals, away_goals in games:
                home_elo, away_elo = rows[idx]
                actual = 1.0 if home_goals > away_goals else 0.0 if home_goals < away_goals else 0.5
                change = params.k * (actual - expected_score(
                    home_elo + params.home_advantage - away_elo))
                if params.goal_margin:
                    change *= margin_multiplier(home_goals - away_goals)
                ratings[home] += change
                ratings[away] -= change
    return rows


def add_elo(matches, params=EloParams()):
    """Return `matches` with home_elo, away_elo and elo_diff as they stood before each match."""
    if not matches.index.is_unique:
        raise ValueError("matches needs a unique index")
    rows = {}
    for _, league in matches.groupby("league"):
        rows.update(_league_elo(league, params))
    elo = pd.DataFrame.from_dict(rows, orient="index", columns=["home_elo", "away_elo"])
    out = matches.join(elo)
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out

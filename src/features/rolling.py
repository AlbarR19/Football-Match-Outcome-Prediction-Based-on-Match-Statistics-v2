"""Rolling form: each team's average stats over its last N league matches.

Goals are left out on purpose; they belong to Dixon-Coles. The averages for a match use
only matches from earlier dates, and they carry over from one season to the next.
"""

import pandas as pd

# stat -> (home column, away column) in the merged data
STATS = {"xg": ("HxG", "AxG"), "shots": ("HS", "AS"), "sot": ("HST", "AST"), "corners": ("HC", "AC")}
SIDES = ("for", "against")
WINDOWS = (5, 10)


def rolling_columns(windows=WINDOWS, xg=True, prefixes=("home", "away", "diff")):
    """Names of the rolling features, with or without the xG ones."""
    return [f"{p}_{stat}_{side}_{n}" for n in windows for stat in STATS if xg or stat != "xg"
            for side in SIDES for p in prefixes]


def team_matches(matches):
    """Two rows per match, one from each team's point of view."""
    m = matches.copy()
    if "xg_unreliable" in m:
        m.loc[m["xg_unreliable"].astype(bool), list(STATS["xg"])] = float("nan")
    parts = []
    for venue, team, own, other in (("home", "HomeTeam", 0, 1), ("away", "AwayTeam", 1, 0)):
        part = m[["league", "season", "Date"]].assign(match=m.index, venue=venue, team=m[team])
        for stat, columns in STATS.items():
            part[f"{stat}_for"] = m[columns[own]].astype(float)
            part[f"{stat}_against"] = m[columns[other]].astype(float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def promoted_starters(rows, values, length):
    """Stand-in matches for promoted teams: last season's average of the relegated teams.

    They fill the window until the team has played enough real matches.
    """
    starters = []
    for league, games in rows.groupby("league"):
        teams = games.groupby("season")["team"].agg(set)
        for last, season in zip(teams.index, teams.index[1:]):
            relegated = games[(games["season"] == last) & games["team"].isin(teams[last] - teams[season])]
            average = relegated[values].mean()
            for team in sorted(teams[season] - teams[last]):
                row = {"league": league, "season": season, "team": team, "Date": pd.Timestamp.min,
                       **average}
                starters += [row] * length
    return pd.DataFrame(starters)


def add_rolling(matches, windows=WINDOWS):
    """Return `matches` with home_, away_ and diff_ (home minus away) rolling averages.

    A missing stat is skipped, so that average uses fewer matches. In the very first season
    a team has no history before its first match, so those values are empty (warm-up only).
    """
    if not matches.index.is_unique:
        raise ValueError("matches needs a unique index")
    rows = team_matches(matches)
    values = [f"{stat}_{side}" for stat in STATS for side in SIDES]
    rows = pd.concat([promoted_starters(rows, values, max(windows)), rows], ignore_index=True)

    # a spell is an unbroken run of seasons in the league; form from an old spell is too old to use
    seasons = rows[["league", "team", "season"]].drop_duplicates().sort_values(["league", "team", "season"])
    new_spell = seasons.groupby(["league", "team"])["season"].diff() != 1
    seasons["spell"] = new_spell.cumsum()
    rows = rows.merge(seasons, on=["league", "team", "season"])
    rows = rows.sort_values(["spell", "season", "Date"], kind="stable").reset_index(drop=True)

    out = matches.copy()
    real = rows["match"].notna()
    features = {}
    for n in windows:
        # shift(1) leaves the current match out of its own average
        average = rows.groupby("spell")[values].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean())
        for venue in ("home", "away"):
            pick = real & (rows["venue"] == venue)
            part = average[pick].set_index(rows.loc[pick, "match"].astype(matches.index.dtype))
            for value in values:
                features[f"{venue}_{value}_{n}"] = part[value]
        for value in values:
            features[f"diff_{value}_{n}"] = features[f"home_{value}_{n}"] - features[f"away_{value}_{n}"]
    return out.join(pd.DataFrame(features)[rolling_columns(windows)])

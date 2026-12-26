import numpy as np
import pandas as pd
import pytest

from src.data import MATCHES_CSV, load_matches
from src.features.rolling import STATS, add_rolling, rolling_columns

RAW = [c for pair in STATS.values() for c in pair]
needs_data = pytest.mark.skipif(not MATCHES_CSV.exists(), reason="private dataset not available")


def make_league(seasons, seed=0):
    """Each team meets every other home and away, one match a day, with random stats."""
    rng = np.random.default_rng(seed)
    rows = []
    for season, teams in seasons.items():
        pairs = [(h, a) for h in teams for a in teams if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            rows.append(("L", season, pd.Timestamp(season, 8, 1) + pd.Timedelta(days=i), h, a,
                         *rng.integers(1, 20, len(RAW)).astype(float)))
    return pd.DataFrame(rows, columns=["league", "season", "Date", "HomeTeam", "AwayTeam", *RAW])


def history(df, team, before):
    """The team's own values and its opponents', match by match, before a date."""
    games = df[((df["HomeTeam"] == team) | (df["AwayTeam"] == team)) & (df["Date"] < before)].sort_values("Date")
    home = games["HomeTeam"] == team
    return {stat: (games[h].where(home, games[a]), games[a].where(home, games[h]))
            for stat, (h, a) in STATS.items()}


def assert_matches_history(df, out, idx, n):
    row = out.loc[idx]
    for venue, team in (("home", row["HomeTeam"]), ("away", row["AwayTeam"])):
        for stat, (own, other) in history(df, team, row["Date"]).items():
            for side, series in (("for", own), ("against", other)):
                assert row[f"{venue}_{stat}_{side}_{n}"] == pytest.approx(series.tail(n).mean(), nan_ok=True)


def assert_no_leakage(df, date):
    """Changing every stat from `date` on must not change features up to and including `date`."""
    changed = df.copy()
    changed.loc[changed["Date"] >= date, RAW] += 100
    before, after = add_rolling(df)[rolling_columns()], add_rolling(changed)[rolling_columns()]
    known = df["Date"] <= date
    pd.testing.assert_frame_equal(before[known], after[known])
    if (df["Date"] > date).any():  # and the change must show up afterwards
        assert not np.allclose(before[~known], after[~known], equal_nan=True)


def test_averages_match_a_direct_calculation_across_seasons():
    df = make_league({2017: "ABCD", 2018: "ABCD"})
    out = add_rolling(df)
    for idx in df.index:
        assert_matches_history(df, out, idx, 5)
        assert_matches_history(df, out, idx, 10)


def test_differences_are_home_minus_away():
    out = add_rolling(make_league({2017: "ABCD"}))
    expected = out["home_xg_for_5"] - out["away_xg_for_5"]
    pd.testing.assert_series_equal(out["diff_xg_for_5"], expected, check_names=False)


def test_missing_and_unreliable_values_are_skipped():
    df = make_league({2017: "AB"}).assign(xg_unreliable=False)
    df = pd.concat([df, df.assign(Date=df["Date"] + pd.Timedelta(days=9))], ignore_index=True)
    df.loc[1, "xg_unreliable"] = True
    df.loc[1, ["HS", "AS"]] = np.nan
    last = add_rolling(df).loc[3]
    clean = df.drop(index=1)
    for stat in ("xg", "shots"):
        own, _ = history(clean, last["HomeTeam"], last["Date"])[stat]
        assert last[f"home_{stat}_for_5"] == pytest.approx(own.mean())
    assert last["home_corners_for_5"] == pytest.approx(
        history(df, last["HomeTeam"], last["Date"])["corners"][0].mean())


def test_promoted_team_starts_on_the_relegated_average():
    # C was in the league in 2017, went down, and came back in 2019: its 2017 form is not used
    df = make_league({2017: "ABC", 2018: "ABD", 2019: "ABC"})
    out = add_rolling(df)
    d_2018 = history(df[df["season"] == 2018], "D", pd.Timestamp.max)["xg"][0].mean()
    games = out[(out["season"] == 2019) & ((out["HomeTeam"] == "C") | (out["AwayTeam"] == "C"))].sort_values("Date")
    form = games["home_xg_for_5"].where(games["HomeTeam"] == "C", games["away_xg_for_5"]).tolist()
    scored = games["HxG"].where(games["HomeTeam"] == "C", games["AxG"]).tolist()
    assert form[0] == pytest.approx(d_2018)
    assert form[1] == pytest.approx((4 * d_2018 + scored[0]) / 5)


def test_no_leakage():
    df = make_league({2017: "ABCDE", 2018: "ABCDF", 2019: "ABCDE"})
    for date in df["Date"].iloc[[0, 7, 19, 20, 21, 45, -1]]:
        assert_no_leakage(df, date)


def test_row_order_and_other_leagues_do_not_matter():
    df = make_league({2017: "ABCD", 2018: "ABCE"})
    other = make_league({2017: "ABCD", 2018: "ABCE"}, seed=1).assign(league="M")
    both = add_rolling(pd.concat([df, other], ignore_index=True).sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(both[both["league"] == "L"].sort_index()[rolling_columns()],
                                  add_rolling(df)[rolling_columns()])


def test_columns_without_xg_and_without_goals():
    assert not [c for c in rolling_columns(xg=False) if "xg" in c]
    assert len(rolling_columns()) == 48 and len(rolling_columns(xg=False)) == 36
    df = make_league({2017: "ABCD"})
    assert set(add_rolling(df).columns) - set(df.columns) == set(rolling_columns())


@pytest.fixture(scope="module")
def real():
    df = load_matches()
    return df, add_rolling(df)


@needs_data
@pytest.mark.parametrize("date", ["2019-12-21", "2022-08-05", "2024-12-14"])
def test_no_leakage_on_real_matches(date):
    assert_no_leakage(load_matches(), pd.Timestamp(date))


@needs_data
def test_real_features_are_complete_after_warm_up(real):
    _, out = real
    assert not out.loc[out["season"] > 2017, rolling_columns()].isna().any().any()


@needs_data
def test_real_averages_match_a_direct_calculation(real):
    df, out = real
    df = df.copy()
    df.loc[df["xg_unreliable"], ["HxG", "AxG"]] = np.nan
    always = {lg: set.intersection(*g.groupby("season")["HomeTeam"].agg(set)) for lg, g in df.groupby("league")}
    ok = [i for i, r in df[df["season"] > 2017].iterrows()
          if {r["HomeTeam"], r["AwayTeam"]} <= always[r["league"]]]
    for idx in np.random.default_rng(0).choice(ok, 60, replace=False):
        league = df[df["league"] == df.loc[idx, "league"]]
        assert_matches_history(league, out, idx, 5)
        assert_matches_history(league, out, idx, 10)

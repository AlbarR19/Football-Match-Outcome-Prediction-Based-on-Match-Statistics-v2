import numpy as np
import pandas as pd
import pytest

from src.data import MATCHES_CSV, load_matches
from src.features.elo import EloParams, add_elo, expected_score, margin_multiplier, start_season

ELO = ["home_elo", "away_elo", "elo_diff"]
needs_data = pytest.mark.skipif(not MATCHES_CSV.exists(), reason="private dataset not available")


def make_matches(rows, league="L"):
    df = pd.DataFrame(rows, columns=["season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df.assign(league=league)


def random_league(seed=0, teams="ABCDEF", seasons=(2017, 2018, 2019)):
    """Double round robin with random scores; one team is swapped each season."""
    rng = np.random.default_rng(seed)
    rows = []
    for n, season in enumerate(seasons):
        current = list(teams[:-1]) + [f"new{n}"]
        pairs = [(h, a) for h in current for a in current if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            date = pd.Timestamp(season, 8, 1) + pd.Timedelta(days=7 * i)
            rows.append((season, date, h, a, *rng.poisson(1.4, 2)))
    return make_matches(rows)


def test_expected_score():
    assert expected_score(0) == 0.5
    assert expected_score(400) == pytest.approx(10 / 11)
    assert expected_score(120) + expected_score(-120) == pytest.approx(1)


def test_margin_multiplier():
    assert [margin_multiplier(m) for m in (0, 1, -2, 3, 5)] == [1, 1, 1.5, 1.75, 2.0]


def test_ratings_by_hand():
    df = make_matches([(2017, "2017-08-01", "A", "B", 2, 0), (2017, "2017-08-08", "B", "A", 1, 1)])
    out = add_elo(df, EloParams(k=20, home_advantage=0))
    assert out.loc[0, ELO].tolist() == [1500, 1500, 0]
    assert out.loc[1, ELO].tolist() == [1490, 1510, -20]  # A won: +10, B: -10
    margin = add_elo(df, EloParams(k=20, home_advantage=0, goal_margin=True))
    assert margin.loc[1, "away_elo"] == 1515  # a two-goal win counts 1.5 times


def test_home_advantage_makes_a_home_win_worth_less():
    df = make_matches([(2017, "2017-08-01", "A", "B", 1, 0), (2017, "2017-08-08", "A", "B", 1, 0)])
    gain = lambda ha: add_elo(df, EloParams(home_advantage=ha)).loc[1, "home_elo"] - 1500
    assert 0 < gain(100) < gain(0)


def test_new_season_promotes_and_pulls_to_the_mean():
    new = start_season({"A": 1700, "B": 1500, "C": 1450, "D": 1350}, ["A", "B", "E", "F"], 1 / 3)
    # E and F take the average of relegated C and D (1400); the league average is then 1500
    assert new["E"] == new["F"] == pytest.approx(1500 - 100 * 2 / 3)
    assert new["A"] == pytest.approx(1500 + 200 * 2 / 3)
    assert sum(new.values()) / 4 == pytest.approx(1500)


def test_average_stays_1500_when_the_league_shrinks():
    new = start_season({"A": 1600, "B": 1550, "C": 1450, "D": 1400}, ["A", "B", "E"], 1 / 3)
    assert sum(new.values()) / 3 == pytest.approx(1500)


def test_leagues_are_independent():
    one, two = random_league(1), random_league(2).assign(league="M")
    both = add_elo(pd.concat([one, two], ignore_index=True))
    pd.testing.assert_frame_equal(both[both["league"] == "L"][ELO], add_elo(one)[ELO])


def test_row_order_does_not_matter():
    df = random_league()
    shuffled = add_elo(df.sample(frac=1, random_state=1)).sort_index()
    pd.testing.assert_frame_equal(shuffled[ELO], add_elo(df)[ELO])


def assert_no_leakage(df, date):
    """Flipping every result from `date` on must not change ratings up to and including `date`."""
    changed = df.copy()
    later = changed["Date"] >= date
    changed.loc[later, ["FTHG", "FTAG"]] = np.where(
        changed.loc[later, ["FTHG"]] > changed.loc[later, ["FTAG"]].to_numpy(), [0, 5], [5, 0])
    before, after = add_elo(df), add_elo(changed)
    known = df["Date"] <= date
    pd.testing.assert_frame_equal(before.loc[known, ELO], after.loc[known, ELO])
    if (df["Date"] > date).any():  # and the change must show up afterwards
        assert not np.allclose(before.loc[~known, ELO], after.loc[~known, ELO])


def test_no_leakage():
    df = random_league()
    for date in df["Date"].iloc[[0, 10, 29, 30, 31, 75, -1]]:
        assert_no_leakage(df, date)


@needs_data
@pytest.mark.parametrize("date", ["2017-08-11", "2019-12-21", "2021-05-23", "2022-08-05", "2024-12-14"])
def test_no_leakage_on_real_matches(date):
    df = load_matches()
    assert (df["Date"] == date).any()
    assert_no_leakage(df, pd.Timestamp(date))


@needs_data
def test_real_ratings_are_complete_and_centred():
    out = add_elo(load_matches())
    assert not out[ELO].isna().any().any()
    first = out[out["season"] == 2017].groupby("league").first()
    assert (first["home_elo"] == 1500).all()
    assert out["home_elo"].between(1000, 2100).all()


@needs_data
def test_awarded_match_uses_the_played_score():
    df = load_matches()
    row = df[(df["HomeTeam"] == "Union Berlin") & (df["AwayTeam"] == "Bochum") & (df["season"] == 2024)]
    assert row[["FTHG", "FTAG", "FTR"]].values.tolist() == [[1, 1, "D"]]
    raw = pd.read_csv(MATCHES_CSV)
    same = raw.merge(df, on=["league", "season", "HomeTeam", "AwayTeam"])
    assert ((same["FTHG_x"] != same["FTHG_y"]) | (same["FTAG_x"] != same["FTAG_y"])).sum() == 1

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from src.data import MATCHES_CSV, load_matches
from src.features.dixon_coles import (DC_COLUMNS, PROBABILITIES, DixonColesParams, add_dixon_coles,
                                      fit, objective, outcome_probabilities)

needs_data = pytest.mark.skipif(not MATCHES_CSV.exists(), reason="private dataset not available")


def add(df, **kwargs):
    return add_dixon_coles(df, n_jobs=1, **kwargs)


def make_league(seasons, seed=0, strength=None):
    rng = np.random.default_rng(seed)
    strength = strength or {}
    rows = []
    for season, teams in seasons.items():
        pairs = [(h, a) for h in teams for a in teams if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            gap = strength.get(h, 0) - strength.get(a, 0)
            rows.append(("L", season, pd.Timestamp(season, 8, 1) + pd.Timedelta(days=3 * i), h, a,
                         rng.poisson(np.exp(0.3 + gap)), rng.poisson(np.exp(0.1 - gap))))
    df = pd.DataFrame(rows, columns=["league", "season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["FTR"] = np.where(df["FTHG"] > df["FTAG"], "H", np.where(df["FTHG"] < df["FTAG"], "A", "D"))
    return df


def test_gradient_is_correct():
    rng = np.random.default_rng(0)
    n, m = 5, 80
    h = rng.integers(0, n, m)
    a = (h + rng.integers(1, n, m)) % n
    args = (h, a, rng.poisson(1.2, m).astype(float), rng.poisson(1.0, m).astype(float),
            rng.uniform(0.1, 1, m), rng.normal(0, 0.1, n), rng.normal(0, 0.1, n), 0.3)
    theta = np.concatenate([[0.1, 0.2, -0.08], rng.normal(0, 0.2, 2 * n)])
    numeric = approx_fprime(theta, lambda t: objective(t, *args)[0], 1e-6)
    np.testing.assert_allclose(objective(theta, *args)[1], numeric, atol=1e-3)


def test_fit_recovers_known_values():
    rng = np.random.default_rng(1)
    teams = np.array(list("ABCDEF"))
    attack, defence = np.array([.4, .2, 0, 0, -.2, -.4]), np.array([.3, 0, .1, -.1, 0, -.3])
    h = rng.integers(0, 6, 40000)
    a = (h + rng.integers(1, 6, 40000)) % 6
    x = rng.poisson(np.exp(0.1 + 0.25 + attack[h] - defence[a]))
    y = rng.poisson(np.exp(0.1 + attack[a] - defence[h]))
    model = fit(teams[h], teams[a], x, y, np.ones(40000), spread=10)
    assert model.home == pytest.approx(0.25, abs=0.03)
    assert model.rho == pytest.approx(0, abs=0.03)
    np.testing.assert_allclose(model.attack - model.attack.mean(), attack, atol=0.04)
    np.testing.assert_allclose(model.defence - model.defence.mean(), defence, atol=0.04)


def test_outcome_probabilities():
    even = outcome_probabilities(np.array([1.3]), np.array([1.3]), 0.0)[0]
    assert even.sum() == pytest.approx(1)
    assert even[0] == pytest.approx(even[2])
    corrected = outcome_probabilities(np.array([1.3]), np.array([1.3]), -0.1)[0]
    assert corrected[1] > even[1]  # a negative rho means more low-scoring draws
    strong = outcome_probabilities(np.array([2.5]), np.array([0.6]), -0.1)[0]
    assert strong[0] > 0.7 > strong[2]


def test_recent_matches_count_more():
    teams = ["A", "B"] * 2
    x, y = [3, 0, 0, 3], [0, 3, 3, 0]  # A won the first two 3-0, then lost the last two 0-3
    even = fit(teams, teams[::-1], x, y, [1, 1, 1, 1], 0.3)
    recent = fit(teams, teams[::-1], x, y, [.1, .1, 1, 1], 0.3)
    assert even.attack[0] == pytest.approx(even.attack[1], abs=1e-3)
    assert recent.attack[0] < recent.attack[1]


def test_promoted_team_starts_at_the_relegated_teams_level():
    strength = {"A": .3, "weak": -.5}
    df = make_league({2017: ["A", "B", "C", "D", "weak"], 2018: ["A", "B", "C", "D", "new"]}, strength=strength)
    out = add(df)
    first = out[(out["season"] == 2018) & ((out["HomeTeam"] == "new") | (out["AwayTeam"] == "new"))]
    first = first.sort_values("Date").iloc[0]
    venue = "home" if first["HomeTeam"] == "new" else "away"

    past = df[df["season"] == 2017]
    week = df.loc[df["season"] == 2018, "Date"].dt.to_period("W-MON").dt.start_time.min()
    params = DixonColesParams()
    weights = 0.5 ** ((week - past["Date"]).dt.days / params.half_life)
    old = fit(past["HomeTeam"], past["AwayTeam"], past["FTHG"], past["FTAG"], weights, params.spread)
    weak = old.teams.index("weak")
    assert old.defence[weak] < -0.1  # clearly below average, so the rule matters here
    assert first[f"{venue}_dc_attack"] == pytest.approx(old.attack[weak], abs=0.03)
    assert first[f"{venue}_dc_defence"] == pytest.approx(old.defence[weak], abs=0.03)


def assert_no_leakage(df, date):
    """Changing every score from `date` on must not change features up to and including `date`."""
    changed = df.copy()
    later = changed["Date"] >= date
    changed.loc[later, "FTHG"] = (changed.loc[later, "FTHG"] + 3) % 5
    before, after = add(df)[DC_COLUMNS], add(changed)[DC_COLUMNS]
    known = df["Date"] <= date
    pd.testing.assert_frame_equal(before[known], after[known], check_exact=True)
    if (df["Date"] > date + pd.Timedelta(days=7)).any():  # and the change must show up afterwards
        assert not np.allclose(before[~known], after[~known], equal_nan=True)


def test_no_leakage():
    df = make_league({2017: "ABCD", 2018: "ABCE"})
    for date in df["Date"].iloc[[0, 5, 11, 12, 13, -1]]:
        assert_no_leakage(df, date)


def test_leagues_are_independent_and_row_order_does_not_matter():
    df = make_league({2017: "ABCD", 2018: "ABCE"})
    other = make_league({2017: "ABCD", 2018: "ABCE"}, seed=1).assign(league="M")
    both = add(pd.concat([df, other], ignore_index=True).sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(both[both["league"] == "L"].sort_index()[DC_COLUMNS],
                                  add(df)[DC_COLUMNS], atol=1e-3)


@needs_data
@pytest.mark.parametrize("date", ["2019-12-21", "2024-12-14"])
def test_no_leakage_on_real_matches(date):
    df = load_matches()
    date = pd.Timestamp(date)
    df = df[(df["league"] == "Bundesliga") & df["season"].isin([date.year - 1, date.year])]
    assert_no_leakage(df, date)


@needs_data
def test_real_features_are_complete_and_sensible():
    out = add_dixon_coles(load_matches())
    after = out[out["season"] > 2017]
    assert not after[DC_COLUMNS].isna().any().any()
    assert np.allclose(after[PROBABILITIES].sum(axis=1), 1)
    assert after[PROBABILITIES].gt(0).all().all()
    train = after[after["season"] < 2024]
    for column, result in zip(PROBABILITIES, "HDA"):
        assert train[column].mean() == pytest.approx((train["FTR"] == result).mean(), abs=0.02)

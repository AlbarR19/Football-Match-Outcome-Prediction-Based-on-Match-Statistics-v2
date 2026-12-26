"""Pre-match Dixon-Coles strengths and result probabilities, fitted separately for each league.

Goals follow two Poisson distributions:

    log(home goals) = base + home advantage + attack(home) - defence(away)
    log(away goals) = base + attack(away) - defence(home)

plus the Dixon-Coles correction `rho` for 0-0, 1-0, 0-1 and 1-1. Recent matches count more.
The model is refitted every Tuesday on earlier matches only and used until the next Monday,
so a normal Friday-to-Monday round shares one fit.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import poisson

STRENGTHS = ["home_dc_attack", "home_dc_defence", "away_dc_attack", "away_dc_defence"]
PROBABILITIES = ["dc_p_home", "dc_p_draw", "dc_p_away"]
DC_COLUMNS = STRENGTHS + PROBABILITIES
MAX_GOALS = 12


@dataclass(frozen=True)
class DixonColesParams:
    """The defaults come from src/tune_dixon_coles.py."""

    half_life: float = 270.0  # days until a match counts half as much
    spread: float = 0.4       # typical size of strengths; smaller pulls teams closer to average


@dataclass
class Fit:
    teams: list
    base: float
    home: float
    rho: float
    attack: np.ndarray
    defence: np.ndarray

    def vector(self):
        return np.concatenate([[self.base, self.home, self.rho], self.attack, self.defence])


def objective(theta, h, a, x, y, w, prior_attack, prior_defence, spread):
    """Weighted negative log-likelihood plus the pull toward the priors, and its gradient."""
    n = len(prior_attack)
    base, home, rho = theta[:3]
    attack, defence = theta[3:3 + n], theta[3 + n:]
    lam = np.exp(base + home + attack[h] - defence[a])
    mu = np.exp(base + attack[a] - defence[h])

    tau = np.ones_like(lam)
    d_lam, d_mu, d_rho = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
    s = (x == 0) & (y == 0)
    tau[s], d_lam[s], d_mu[s], d_rho[s] = 1 - lam[s] * mu[s] * rho, -mu[s] * rho, -lam[s] * rho, -lam[s] * mu[s]
    s = (x == 0) & (y == 1)
    tau[s], d_lam[s], d_rho[s] = 1 + lam[s] * rho, rho, lam[s]
    s = (x == 1) & (y == 0)
    tau[s], d_mu[s], d_rho[s] = 1 + mu[s] * rho, rho, mu[s]
    s = (x == 1) & (y == 1)
    tau[s], d_rho[s] = 1 - rho, -1
    tau = np.maximum(tau, 1e-10)

    gap_attack, gap_defence = attack - prior_attack, defence - prior_defence
    value = -np.sum(w * (np.log(tau) + x * np.log(lam) - lam + y * np.log(mu) - mu))
    value += (gap_attack @ gap_attack + gap_defence @ gap_defence) / (2 * spread ** 2)

    g_lam = w * (x - lam + d_lam / tau * lam)  # derivative with respect to log(lam)
    g_mu = w * (y - mu + d_mu / tau * mu)
    grad = np.concatenate([
        [-(g_lam.sum() + g_mu.sum()), -g_lam.sum(), -np.sum(w * d_rho / tau)],
        -np.bincount(h, g_lam, n) - np.bincount(a, g_mu, n) + gap_attack / spread ** 2,
        np.bincount(a, g_lam, n) + np.bincount(h, g_mu, n) + gap_defence / spread ** 2,
    ])
    return value, grad


def fit(home_teams, away_teams, home_goals, away_goals, weights, spread, priors=None, start=None):
    """Fit one league. `priors` maps a team to its expected (attack, defence); others expect 0."""
    priors = priors or {}
    teams = sorted(set(home_teams) | set(away_teams) | set(priors))
    index = {team: i for i, team in enumerate(teams)}
    prior = np.array([priors.get(team, (0.0, 0.0)) for team in teams])
    first = np.concatenate([[0.2, 0.2, -0.05], prior[:, 0], prior[:, 1]])
    if start is not None:  # begin from last week's fit, which is faster
        first[:3] = start.base, start.home, start.rho
        for i, team in enumerate(start.teams):
            if team in index:
                first[3 + index[team]] = start.attack[i]
                first[3 + len(teams) + index[team]] = start.defence[i]
    args = (np.array([index[t] for t in home_teams]), np.array([index[t] for t in away_teams]),
            np.asarray(home_goals, float), np.asarray(away_goals, float), np.asarray(weights, float),
            prior[:, 0], prior[:, 1], spread)
    bounds = [(None, None), (None, None), (-0.2, 0.2)] + [(-3, 3)] * (2 * len(teams))
    result = minimize(objective, first, args=args, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500})
    if not result.success:
        raise RuntimeError(f"Dixon-Coles fit failed: {result.message}")
    n = len(teams)
    return Fit(teams, *result.x[:3], result.x[3:3 + n], result.x[3 + n:])


def outcome_probabilities(lam, mu, rho):
    """Home win, draw and away win probabilities for arrays of expected goals."""
    goals = np.arange(MAX_GOALS + 1)
    grid = poisson.pmf(goals[None, :, None], lam[:, None, None]) * poisson.pmf(goals[None, None, :], mu[:, None, None])
    grid[:, 0, 0] *= 1 - lam * mu * rho
    grid[:, 0, 1] *= 1 + lam * rho
    grid[:, 1, 0] *= 1 + mu * rho
    grid[:, 1, 1] *= 1 - rho
    grid = np.maximum(grid, 0)
    grid /= grid.sum(axis=(1, 2), keepdims=True)
    draw = np.trace(grid, axis1=1, axis2=2)
    home = np.tril(grid, -1).sum(axis=(1, 2))
    return np.column_stack([home, draw, 1 - home - draw])


def _rate(model, current_teams, week):
    """Features for one week's matches. Strengths are relative to the average current team."""
    index = {team: i for i, team in enumerate(model.teams)}
    now = [index[t] for t in current_teams]
    h, a = week["HomeTeam"].map(index).to_numpy(), week["AwayTeam"].map(index).to_numpy()
    attack, defence = model.attack, model.defence
    probs = outcome_probabilities(np.exp(model.base + model.home + attack[h] - defence[a]),
                                  np.exp(model.base + attack[a] - defence[h]), model.rho)
    attack, defence = attack - attack[now].mean(), defence - defence[now].mean()
    return pd.DataFrame(np.column_stack([attack[h], defence[h], attack[a], defence[a], probs]),
                        index=week.index, columns=DC_COLUMNS)


def _league_features(matches, params, seasons):
    matches = matches.sort_values("Date", kind="stable")
    # the list of teams is known before a season starts, so this is not leakage
    teams = {s: set(g["HomeTeam"]) | set(g["AwayTeam"]) for s, g in matches.groupby("season")}
    out = []
    model = None

    def fit_before(date, priors):
        past = matches[matches["Date"] < date]
        weights = 0.5 ** ((date - past["Date"]).dt.days.to_numpy() / params.half_life)
        recent = weights > 0.01
        past = past[recent]
        if past.empty:
            return None
        return fit(past["HomeTeam"], past["AwayTeam"], past["FTHG"], past["FTAG"], weights[recent],
                   params.spread, priors, model)

    for season in sorted(teams):
        if seasons is not None and season not in seasons:
            continue
        games = matches[matches["season"] == season]
        week_start = games["Date"].dt.to_period("W-MON").dt.start_time  # weeks run Tuesday to Monday
        priors = {team: (0.0, 0.0) for team in teams[season]}
        if season - 1 in teams:
            # promoted teams are expected to be about as strong as the teams they replaced
            before = fit_before(week_start.min(), None)
            gone = [before.teams.index(t) for t in sorted(teams[season - 1] - teams[season])]
            if gone:
                level = (before.attack[gone].mean(), before.defence[gone].mean())
                priors.update({t: level for t in teams[season] - teams[season - 1]})
            model = before
        for start, week in games.groupby(week_start):
            model = fit_before(start, priors)
            if model is not None:
                out.append(_rate(model, sorted(teams[season]), week))
    return pd.concat(out) if out else pd.DataFrame(columns=DC_COLUMNS, dtype=float)


def add_dixon_coles(matches, params=DixonColesParams(), seasons=None, n_jobs=4):
    """Return `matches` with the DC_COLUMNS as they stood before each match.

    Matches in the very first week have no history, so their values are empty (warm-up only).
    `seasons` limits which seasons get features; earlier matches are still used for fitting.
    """
    if not matches.index.is_unique:
        raise ValueError("matches needs a unique index")
    parts = Parallel(n_jobs=n_jobs)(delayed(_league_features)(league, params, seasons)
                                    for _, league in matches.groupby("league"))
    return matches.join(pd.concat(parts))

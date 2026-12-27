import numpy as np
import pandas as pd
import pytest

from src.evaluate import compare
from src.per_league import split_by_league
from src.train import PROBABILITIES


def test_leagues_add_up_to_the_whole_season():
    rng = np.random.default_rng(0)
    n = 90
    dc = rng.dirichlet([2, 2, 2], n)
    table = pd.DataFrame({"league": np.repeat(["A", "B", "C"], [20, 30, 40]), "result": np.arange(n) % 3,
                          "elo_diff": rng.normal(0, 100, n), "dc_p_away": dc[:, 0], "dc_p_draw": dc[:, 1],
                          "dc_p_home": dc[:, 2]}, index=np.arange(500, 500 + n))
    probs = {(f, s): rng.dirichlet([2, 2, 2], n) for f in ("without_xg", "with_xg") for s in (0, 1)}
    saved = pd.concat([pd.DataFrame(p, columns=PROBABILITIES, index=table.index)
                       .assign(model="m", features=f, seed=s) for (f, s), p in probs.items()])
    shuffled = saved.sample(frac=1, random_state=0)  # rows must be matched by index, not by position

    leagues = split_by_league(table, table, shuffled)
    metrics, effects, _, _ = compare(table, table, {"m": probs})

    assert leagues["matches"].tolist() == [20, 30, 40]
    whole = metrics.set_index("features")
    for column in ("accuracy", "log_loss"):
        for features in ("without_xg", "with_xg"):
            assert np.average(leagues[f"{column}_{features}"], weights=leagues["matches"]) == pytest.approx(
                whole.loc[features, column])
    assert np.average(leagues["log_loss_change_with_xg"], weights=leagues["matches"]) == pytest.approx(
        effects["log_loss_change_with_xg"].iloc[0])

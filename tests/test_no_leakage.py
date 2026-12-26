"""The finished table must not contain, or depend on, anything from the match itself or later."""

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import ID_COLUMNS, build_table, feature_columns
from src.data import MATCHES_CSV, TEST_SEASON, load_matches
from src.train import development_rows, tune

pytestmark = pytest.mark.skipif(not MATCHES_CSV.exists(), reason="private dataset not available")
OWN_STATS = ["FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC",
             "HY", "AY", "HR", "AR", "HxG", "AxG"]


@pytest.fixture(scope="module")
def matches():
    return load_matches()


@pytest.fixture(scope="module")
def table(matches):
    return build_table(matches)


def test_only_approved_columns(table):
    assert list(table.columns) == ID_COLUMNS + ["result"] + feature_columns()
    assert not set(table.columns) & {*OWN_STATS, "FTR", "HTR", "xg_unreliable"}


def test_xg_is_the_only_difference_between_the_feature_sets():
    extra = set(feature_columns(xg=True)) - set(feature_columns(xg=False))
    assert extra and all("_xg_" in c for c in extra)
    assert not any("xg" in c for c in feature_columns(xg=False))


def test_table_covers_every_match_after_warm_up(matches, table):
    assert len(table) == (matches["season"] > 2017).sum() == 14285


@pytest.mark.parametrize("date", ["2020-10-17", "2024-12-14", "2025-08-16"])
def test_features_ignore_the_match_day_and_everything_after(matches, table, date):
    changed = matches.copy()
    later = changed["Date"] >= date
    rng = np.random.default_rng(0)
    for column in OWN_STATS:
        changed.loc[later, column] = rng.permutation(changed.loc[later, column].to_numpy()) + 1
    other = build_table(changed)
    known = table["Date"] <= date
    pd.testing.assert_frame_equal(table.loc[known, feature_columns()], other.loc[known, feature_columns()],
                                  check_exact=True)
    assert not np.allclose(table.loc[~known, feature_columns()], other.loc[~known, feature_columns()])


def test_training_never_sees_the_test_season(table):
    assert TEST_SEASON not in set(development_rows(table)["season"])
    with pytest.raises(ValueError):
        tune("logistic_regression", True, table, 1)

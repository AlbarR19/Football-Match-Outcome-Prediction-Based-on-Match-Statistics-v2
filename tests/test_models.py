import numpy as np
import pytest
from scipy.optimize import approx_fprime

from src.models import SPACES, TRIES, make_model, settings_to_try
from src.ordered_logit import OrderedLogit, objective


def simulate(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    hidden = x @ np.array([1.0, -0.5]) + rng.logistic(size=n)
    return x, (hidden > -0.6).astype(int) + (hidden > 0.5)


def test_ordered_logit_gradient_is_correct():
    x, y = simulate(200)
    theta = np.array([-0.3, 0.1, 0.4, -0.2])
    numeric = approx_fprime(theta, lambda t: objective(t, x, y, 3.0)[0], 1e-6)
    np.testing.assert_allclose(objective(theta, x, y, 3.0)[1], numeric, rtol=1e-3)


def test_ordered_logit_recovers_known_values():
    model = OrderedLogit(alpha=1e-6).fit(*simulate())
    np.testing.assert_allclose(model.coef_, [1.0, -0.5], atol=0.06)
    np.testing.assert_allclose(model.cuts_, [-0.6, 0.5], atol=0.06)


def test_every_model_gets_the_same_number_of_tries():
    for name in SPACES:
        settings = settings_to_try(name)
        assert len(settings) == TRIES
        assert len({str(sorted(s.items(), key=str)) for s in settings}) == TRIES


@pytest.mark.parametrize("name", SPACES)
def test_probabilities_are_valid_and_follow_the_signal(name):
    x, y = simulate(1500)
    model = make_model(name, settings_to_try(name)[0], threads=1).fit(x, y)
    probs = model.predict_proba(np.array([[3.0, -3.0], [-3.0, 3.0]]))
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    assert probs[0, 2] > probs[1, 2] and probs[1, 0] > probs[0, 0]

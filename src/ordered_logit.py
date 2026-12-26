"""Ordered logistic regression with the same ridge penalty as scikit-learn's logistic regression."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


def objective(theta, x, y, alpha):
    """Penalised negative log-likelihood and its gradient, for classes 0 < 1 < 2.

    P(y <= k) = sigmoid(cut_k - x @ coef), with cut_1 = cut_0 + exp(gap) so the cuts stay in order.
    """
    cut0, gap, coef = theta[0], np.exp(theta[1]), theta[2:]
    score = x @ coef
    a, b = expit(cut0 - score), expit(cut0 + gap - score)
    low, mid, high = y == 0, y == 1, y == 2
    p = np.maximum(np.select([low, mid], [a, b - a], 1 - b), 1e-12)
    d_score = np.select([low, mid], [a - 1, a + b - 1], b)
    d_cut0 = np.where(low, 1 - a, np.where(mid, -a * (1 - a) / p, 0))
    d_cut1 = np.where(high, -b, np.where(mid, b * (1 - b) / p, 0))
    value = -np.log(p).sum() + alpha / 2 * coef @ coef
    grad = -np.concatenate([[(d_cut0 + d_cut1).sum(), d_cut1.sum() * gap], x.T @ d_score])
    grad[2:] += alpha * coef
    return value, grad


class OrderedLogit(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y)
        self.classes_ = np.array([0, 1, 2])
        share = np.cumsum([(y == k).mean() for k in self.classes_])[:2]
        cuts = np.log(share / (1 - share))
        start = np.concatenate([[cuts[0], np.log(cuts[1] - cuts[0])], np.zeros(x.shape[1])])
        result = minimize(objective, start, args=(x, y, self.alpha), jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000})
        if not result.success:
            raise RuntimeError(f"ordered logit fit failed: {result.message}")
        self.cuts_ = np.array([result.x[0], result.x[0] + np.exp(result.x[1])])
        self.coef_ = result.x[2:]
        return self

    def predict_proba(self, x):
        score = np.asarray(x, float) @ self.coef_
        below = expit(self.cuts_[None, :] - score[:, None])
        return np.column_stack([below[:, 0], below[:, 1] - below[:, 0], 1 - below[:, 1]])

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

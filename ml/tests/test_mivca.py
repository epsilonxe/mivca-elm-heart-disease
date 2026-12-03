import numpy as np
from sklearn.linear_model import Lasso

from mivca_elm.mivca import lasso_objective, mivca


def problem(seed=0):
    rng = np.random.default_rng(seed)
    F = np.tanh(rng.normal(size=(120, 30)))
    t = (rng.random(120) > 0.5).astype(float)
    return F, t


def test_objective_decreases_and_near_optimum():
    F, t = problem()
    xi = 1e-3
    beta, objs = mivca(F, t, xi=xi, n_iter=1500, track=True)
    assert objs[-1] < objs[0]
    ref = Lasso(alpha=xi / len(t), fit_intercept=False, max_iter=200000, tol=1e-12).fit(F, t)
    assert objs[-1] <= lasso_objective(F, t, ref.coef_, xi) * 1.05 + 1e-6


def test_deterministic():
    F, t = problem()
    assert np.allclose(mivca(F, t, n_iter=50), mivca(F, t, n_iter=50))

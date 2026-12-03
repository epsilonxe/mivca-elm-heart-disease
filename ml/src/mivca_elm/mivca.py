"""MIVCA (Algorithm 4.1, report ch.4 L19-66) applied to the LASSO problem
min 0.5||F b - t||^2 + xi ||b||_1  with A = grad f, B = d(xi||.||_1)."""
import numpy as np


def soft_threshold(q, s):
    return np.sign(q) * np.maximum(np.abs(q) - s, 0.0)


def lasso_objective(F, t, beta, xi):
    r = F @ beta - t
    return 0.5 * r @ r + xi * np.abs(beta).sum()


def mivca(F, t, xi=1e-6, n_iter=1000, N=4, lam1=0.02, gamma=1.7, mu1=0.7, mu0=0.9,
          h_scale=0.9, track=False):
    G = F.T @ F
    c = F.T @ t
    A = lambda x: G @ x - c
    J = F.shape[1]
    # history list: hist[0] = x_{1-N}, ..., hist[-1] = x_n ; all zeros initially
    hist = [np.zeros(J) for _ in range(N + 1)]
    lam = lam1
    objs = []
    for n in range(1, n_iter + 1):
        x = hist[-1]
        diffs = [hist[-k] - hist[-k - 1] for k in range(1, N + 1)]  # x_{n-k+1}-x_{n-k}
        theta = [k ** 2 / (n + 1) ** 1.01 for k in range(1, N + 1)]
        delta = [1 / (n ** 2 + 1), 1 / (3 * n + 1) ** 5, 1 / n ** 2, 1 / (10 * n + 1) ** 2]
        u = x + sum(theta[k] * diffs[k] for k in range(N))
        v = x + sum(delta[k] * diffs[k] for k in range(N))
        Av = A(v)
        y = soft_threshold(v - lam * Av, lam * xi)
        Ay = A(y)
        vy = v - y
        dA = Av - Ay
        d = vy - lam * dA
        dd = d @ d
        eta = (vy @ d) / dd if dd > 0 else 0.0
        z = v - gamma * eta * d
        alpha = 1.0 / (n + 1)
        x_new = alpha * (h_scale * u) + (1 - alpha) * z
        # step-size update (eq 3.1)
        nA = np.linalg.norm(dA)
        if nA > (mu0 / lam) * np.linalg.norm(vy):
            lam = mu1 * np.linalg.norm(vy) / nA
        else:
            lam = (1 + 1.0 / n ** 3) * lam
        hist.append(x_new)
        hist.pop(0)
        if track:
            objs.append(lasso_objective(F, t, x_new, xi))
    return (hist[-1], objs) if track else hist[-1]

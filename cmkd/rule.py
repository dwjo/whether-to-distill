"""The gain-based decision rule (Algorithm 1).

The distillation gain of a student trained on (1 - lam) * y + lam * t is
G(lam) = 2 lam A - lam^2 D with

    A = T (sigma_y^2 - sigma_yt) + beta
    D = T (sigma_y^2 - 2 sigma_yt + sigma_t^2) + delta_raw.

The rule estimates A and D from the student's labeled samples and unlabeled
pairs, returns 0 when no weight is beneficial, and otherwise returns the
clipped ratio A / D shrunk by a jackknife factor and projected onto the grid.
"""
import numpy as np

from .ridge import ridge_fit, ridge_predict, variance_factor

BRIDGE_PENALTY = 100.0


def _inner(a, b):
    return float(np.mean(np.sum(a * b, axis=1)))


def fit_bridge(X_pair, t_pair, penalty=BRIDGE_PENALTY, seed=0, reps=3, frac_eval=0.2):
    """Ridge bridge q = E[t | x] on unlabeled pairs, and sigma_t^2 from two disjoint fits."""
    W = ridge_fit(X_pair, t_pair, penalty)
    n = len(X_pair)
    estimates = []
    for r in range(reps):
        perm = np.random.default_rng(seed + 101 * r).permutation(n)
        n_eval = max(8, int(frac_eval * n))
        if n - n_eval < 16:
            n_eval = max(4, n // 5)
        ev, rest = perm[:n_eval], perm[n_eval:]
        a, b = rest[:len(rest) // 2], rest[len(rest) // 2:]
        if min(len(a), len(b), len(ev)) < 2:
            res = t_pair - ridge_predict(W, X_pair)
            return W, _inner(res, res)
        Wa = ridge_fit(X_pair[a], t_pair[a], penalty)
        Wb = ridge_fit(X_pair[b], t_pair[b], penalty)
        estimates.append(_inner(t_pair[ev] - ridge_predict(Wa, X_pair[ev]),
                                t_pair[ev] - ridge_predict(Wb, X_pair[ev])))
    return W, float(np.mean(estimates))


def labeled_scalars(X, y, t, W_bridge, penalty, seed=0, n_fold=3):
    """Cross-fitted sigma_y^2, sigma_yt and delta_raw on the labeled samples."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), n_fold)
    q = ridge_predict(W_bridge, X)
    s_y, s_yt, d_raw = [], [], []
    for k in range(n_fold):
        ev = folds[k]
        a, b = folds[(k + 1) % n_fold], folds[(k + 2) % n_fold]
        m1 = ridge_predict(ridge_fit(X[a], y[a], penalty), X[ev])
        m2 = ridge_predict(ridge_fit(X[b], y[b], penalty), X[ev])
        u1, u2 = y[ev] - m1, y[ev] - m2
        u_t = t[ev] - q[ev]
        s_y.append(_inner(u1, u2))
        s_yt.append(0.5 * (_inner(u1, u_t) + _inner(u2, u_t)))
        d_raw.append(_inner(m1 - q[ev], m2 - q[ev]))
    return float(np.mean(s_y)), float(np.mean(s_yt)), float(np.mean(d_raw))


def bias_alignment(X, y, t, Sigma, penalty, n_splits=5):
    """beta = b^T Sigma psi with the student's bias b and psi = L m_h."""
    n, d = X.shape
    Xc = np.concatenate([np.ones((n, 1)), X], axis=1)
    P = np.eye(d + 1)
    P[0, 0] = 0.0
    M = np.linalg.inv(Xc.T @ Xc + penalty * P)
    Sc = np.zeros((d + 1, d + 1))
    Sc[1:, 1:] = Sigma
    Sc[0, 0] = 1.0
    theta = M @ (Xc.T @ y)
    b = -penalty * (M @ (P @ theta))

    h = y - t
    psi = None
    for rep in range(n_splits):
        perm = np.random.default_rng(rep).permutation(n)
        m_h = np.empty_like(y)
        for k in range(2):
            held, fit = perm[k::2], perm[1 - k::2]
            m_h[held] = ridge_predict(ridge_fit(X[fit], h[fit], penalty), X[held])
        p = M @ (Xc.T @ m_h)
        psi = p if psi is None else psi + p
    psi = psi / n_splits
    return float(np.sum((b.T @ Sc @ psi).diagonal()))


def gain_coefficients(X, y, t, bridge, Sigma, T, penalty, seed=0):
    """Estimated (A, D) of Eq. 4."""
    W_bridge, sigma_t2 = bridge
    sigma_y2, sigma_yt, delta_raw = labeled_scalars(X, y, t, W_bridge, penalty, seed)
    beta = bias_alignment(X, y, t, Sigma, penalty)
    A = T * (sigma_y2 - sigma_yt) + beta
    D = T * (sigma_y2 - 2 * sigma_yt + sigma_t2) + delta_raw
    return A, D


def jackknife_shrinkage(X, y, t, bridge, Sigma, T, penalty, seed=0, n_fold=5):
    """(A, D, s) with s = A^2 / (A^2 + sigma_j^2 + b_j^2) from a five-fold jackknife."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), n_fold)
    A, D = gain_coefficients(X, y, t, bridge, Sigma, T, penalty, seed)
    ratio = A / D if D > 0 else 0.0
    contrasts = []
    for k in range(n_fold):
        keep = np.concatenate([folds[j] for j in range(n_fold) if j != k])
        if len(keep) < 12:
            continue
        a, d = gain_coefficients(X[keep], y[keep], t[keep], bridge, Sigma, T, penalty, seed)
        contrasts.append(a - ratio * d)
    if len(contrasts) < 3:
        return A, D, 0.0
    c = np.asarray(contrasts)
    K = len(c)
    sigma_j = np.sqrt((K - 1) / K * np.sum((c - c.mean()) ** 2))
    bias_j = (K - 1) * (c.mean() - (A - ratio * D))
    mse = float(np.hypot(sigma_j, bias_j))
    shrink = A ** 2 / (A ** 2 + mse ** 2) if A ** 2 + mse ** 2 > 0 else 0.0
    return A, D, float(shrink)


def deployed_weight(A, D, shrink, grid):
    """Return 0 when D <= 0 or A <= 0, else project shrink * [A/D]_[0,1] onto the grid."""
    if not any(abs(g) < 1e-12 for g in grid):
        raise ValueError("the weight grid must contain 0")
    if D <= 0 or A <= 0:
        return 0.0
    cont = shrink * min(max(A / D, 0.0), 1.0)
    return min(grid, key=lambda g: (abs(g - cont), g))


def decide(X_lab, y_lab, t_lab, X_pair, t_pair, Sigma, penalty, grid, seed=0, T=None):
    """Run Algorithm 1 for a ridge student with the given penalty.

    X_lab, y_lab, t_lab: the student's labeled inputs, labels and the teacher's outputs on them.
    X_pair, t_pair: student-view inputs of unlabeled pairs and the teacher's outputs on them.
    Sigma: second moment of the student's inputs. T defaults to the closed form.
    """
    if T is None:
        T = variance_factor(X_lab, penalty, Sigma)
    bridge = fit_bridge(X_pair, t_pair, BRIDGE_PENALTY, seed)
    A, D, shrink = jackknife_shrinkage(X_lab, y_lab, t_lab, bridge, Sigma, T, penalty, seed)
    lam_hat = float(np.clip(A / D, 0.0, 1.0)) if D > 0 else 0.0
    return dict(A=A, D=D, T=T, shrink=shrink, lam_hat=lam_hat,
                weight=deployed_weight(A, D, shrink, grid))

import numpy as np


def _with_intercept(X):
    return np.concatenate([np.ones((len(X), 1), dtype=X.dtype), X], axis=1)


def ridge_fit(X, Y, penalty):
    """Multi-output ridge regression with an unpenalized intercept."""
    d = X.shape[1]
    Xc = _with_intercept(X)
    P = np.eye(d + 1, dtype=X.dtype) * penalty
    P[0, 0] = 0.0
    return np.linalg.solve(Xc.T @ Xc + P, Xc.T @ Y)


def ridge_predict(W, X):
    return _with_intercept(X) @ W


def squared_error(P, Y):
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def clipped_squared_error(P, Y):
    return squared_error(np.clip(P, 0.0, 1.0), Y)


def variance_factor(X, penalty, Sigma):
    """T = tr(L^T Sigma L) of the ridge student fitted on X (Eq. 4)."""
    d = X.shape[1]
    Xc = _with_intercept(X)
    P = np.eye(d + 1)
    P[0, 0] = 0.0
    M = np.linalg.inv(Xc.T @ Xc + penalty * P)
    Sc = np.zeros((d + 1, d + 1))
    Sc[1:, 1:] = Sigma
    Sc[0, 0] = 1.0
    return float(np.sum((Xc @ M) * (Xc @ (M @ Sc))))

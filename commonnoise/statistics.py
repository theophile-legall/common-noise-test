"""Test statistics F^{N,n}, V^{N,n}, U^{N,n} and the test phi^{N,n}.

Notation follows the paper. For an (N, n) array of increments dX[i, m] = Delta^n_m X^i:

    c_m       = sum_{i != j} dX^i_m dX^j_m = S_m^2 - Q_m,
                with S_m = sum_i dX^i_m and Q_m = sum_i (dX^i_m)^2,
    F^{N,n}   = (1 / (N(N-1))) sum_{m=1}^{n} c_m,
    V^{N,n}   = n / (N(N-1))^2 * sum_{m=1}^{n-1} (c_m^2 - c_m c_{m+1}),
    U^{N,n}   = sqrt(n / V^{N,n}) F^{N,n}.

The test phi^{N,n} rejects H_0 (no common noise) when V^{N,n} <= 0, or when
V^{N,n} > 0 and U^{N,n} > q_{1-alpha}. Everything is computed in O(N n).
"""

import numpy as np


def test_statistics(dX, centred=False):
    """Statistics of the test from an (N, n) array of increments.

    Parameters
    ----------
    dX : array_like, shape (N, n)
        Increments Delta^n_m X^i, one row per particle (asset).
    centred : bool
        If True, also return ``U_centred``: U^{N,n} computed after subtracting
        from each increment the average increment of the same particle, with the
        same V^{N,n}. Used in the paper as a robustness check against a non-zero
        average drift (Remark rem:sharpness_N).

    Returns
    -------
    dict with keys N, n, F, V, U, N_over_sqrt_n (and U_centred if requested).
    """
    dX = np.asarray(dX, dtype=float)
    N, n = dX.shape
    NN = N * (N - 1)
    c = dX.sum(axis=0) ** 2 - (dX ** 2).sum(axis=0)
    F = c.sum() / NN
    V = n / NN ** 2 * ((c[:-1] ** 2).sum() - (c[:-1] * c[1:]).sum())
    U = np.sqrt(n / V) * F if V > 0 else np.nan
    out = dict(N=N, n=n, F=F, V=V, U=U, N_over_sqrt_n=N / np.sqrt(n))
    if centred:
        tot = dX.sum(axis=1)                       # X^i_T - X^i_0
        F_c = F - (tot.sum() ** 2 - (tot ** 2).sum()) / (NN * n)
        out["U_centred"] = np.sqrt(n / V) * F_c if V > 0 else np.nan
    return out


def test_statistics_from_paths(X, centred=False):
    """Same as :func:`test_statistics`, from an (N, n+1) array of observed paths."""
    return test_statistics(np.diff(np.asarray(X, dtype=float), axis=1), centred=centred)


def reject(U, V, q):
    """Test phi^{N,n}: reject if V <= 0, or if V > 0 and U > q. Vectorised."""
    U, V = np.asarray(U), np.asarray(V)
    return (V <= 0) | ((V > 0) & (U > q))

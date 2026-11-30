"""Exact simulation of the linear mean-field model used in the numerical section.

Model (``interaction=True``, model eq:MKV_sim of the paper):
    dX^i = (beta - (X^i - Xbar)) dt + sigma dB^i + sigma0 dB^0,   X^i_0 = 0.
Model (``interaction=False``, model of Remark rem:sharpness_N):
    dX^i = beta dt + sigma dB^i + sigma0 dB^0.

With interaction, write X^i = Xbar + Y^i. The mean Xbar has increments
beta h + sigma (Bbar increment) + sigma0 (B^0 increment), and the deviations Y^i
are Ornstein-Uhlenbeck processes with mean reversion 1 driven by
sigma (B^i - Bbar). Since Bbar and (B^i - Bbar)_i are independent, the scheme is
exact in law at the observation times t_m = m T / n (no discretisation error).
"""

import numpy as np

T = 1.0


def simulate_stats(N, n, R, sigma0_list, beta=0.5, sigma=1.0, interaction=True,
                   rng=None, chunk=500):
    """Simulate R replications and return F^{N,n}, V^{N,n}, U^{N,n}.

    The statistics are accumulated online in O(N n) per replication, for all
    values of sigma0 at once with the same Brownian draws (common random
    numbers), which smooths the power curves.

    Parameters
    ----------
    N, n, R : int
        Number of particles, of observation steps on [0, T], of replications.
    sigma0_list : array_like, shape (K,)
        Values of the common noise coefficient sigma0.
    beta, sigma : float
        Drift constant and idiosyncratic diffusion coefficient.
    interaction : bool
        Mean-field interaction -(X^i - Xbar) in the drift (see module docstring).
    rng : numpy.random.Generator, optional
    chunk : int
        Number of replications simulated together (memory / speed trade-off).

    Returns
    -------
    dict with arrays F, V, U of shape (R, K).
    """
    rng = np.random.default_rng() if rng is None else rng
    s0 = np.asarray(sigma0_list, dtype=float)[None, :]
    K = s0.size
    h = T / n
    NN = N * (N - 1)
    out = {k: np.empty((R, K)) for k in ("F", "V", "U")}
    if interaction:
        e = np.exp(-h)
        sd_ou = sigma * np.sqrt((1 - e ** 2) / 2)
    for start in range(0, R, chunk):
        r = min(chunk, R - start)
        Y = np.zeros((r, N))                        # deviations from the mean
        Fa = np.zeros((r, K))                       # sum_m c_m
        Aa = np.zeros((r, K))                       # sum_{m<n} c_m^2
        Da = np.zeros((r, K))                       # sum_{m<n} c_m c_{m+1}
        c_prev = None
        for m in range(1, n + 1):
            if interaction:
                G = rng.standard_normal((r, N)) * sd_ou
                G -= G.mean(axis=1, keepdims=True)
                Ynew = e * Y + G
                dbase = (Ynew - Y) + (beta * h + sigma * np.sqrt(h / N) * rng.standard_normal((r, 1)))
                Y = Ynew
            else:
                dbase = beta * h + sigma * np.sqrt(h) * rng.standard_normal((r, N))
            dB0 = np.sqrt(h) * rng.standard_normal((r, 1))
            Sb = dbase.sum(axis=1, keepdims=True)
            Qb = (dbase ** 2).sum(axis=1, keepdims=True)
            # increments with common noise: dbase + sigma0 dB0
            S = Sb + N * s0 * dB0
            Q = Qb + 2 * s0 * dB0 * Sb + N * (s0 * dB0) ** 2
            c = S ** 2 - Q                          # sum_{i != j} dX^i dX^j
            Fa += c
            if m <= n - 1:
                Aa += c ** 2
            if c_prev is not None:
                Da += c_prev * c
            c_prev = c
        F = Fa / NN
        V = n / NN ** 2 * (Aa - Da)
        with np.errstate(invalid="ignore", divide="ignore"):
            U = np.where(V > 0, np.sqrt(n / np.where(V > 0, V, 1)) * F, np.nan)
        sl = slice(start, start + r)
        out["F"][sl], out["V"][sl], out["U"][sl] = F, V, U
    return out

# Inference on common noise in interacting particle systems

Code for the numerical section of the paper *Inference on Common Noise in Interacting Particle Systems* (Théophile Le Gall).

The paper tests whether a system of $N$ interacting particles of McKean-Vlasov type, observed at $n$ equally spaced times on $[0,T]$, is driven by a common noise.
The drift and the idiosyncratic diffusion coefficient are unknown nuisance parameters.
The test statistic is

$$
U^{N,n} = \sqrt{n / V^{N,n}}\, F^{N,n},
\qquad
F^{N,n} = \frac{1}{N(N-1)} \sum_{m=1}^{n} \sum_{i \neq j} \Delta^n_m X^i \, \Delta^n_m X^j ,
$$

where $V^{N,n}$ estimates the asymptotic variance.
The test rejects the absence of common noise when $U^{N,n} > q_{1-\alpha}$ (or when $V^{N,n} \leq 0$).

## Contents

| File | Content | Paper |
| --- | --- | --- |
| `commonnoise/statistics.py` | $F^{N,n}$, $V^{N,n}$, $U^{N,n}$ and the test, in $O(Nn)$ | Section 2 |
| `commonnoise/simulation.py` | Exact simulation of the linear mean-field model | Model `eq:MKV_sim` |
| `simulations.ipynb` | Power as a function of $N$, detection scale $\kappa_{N,n}=N^{-1/2}n^{-1/4}$, distribution of $U^{N,n}$, role of $N=o(n^{1/2})$ | Section `sec:simulated`, Appendix `sec:appendix_clt` |
| `sp500.ipynb` | Application to S&P 500 stocks (2019-2025), by sector, by number of assets and window length, diagnostics on jumps | Section `sec:financial`, Appendices `sec:appendix_diffusivity` and `sec:appendix_residuals` |
| `figures/` | Figures of the paper, as produced by the notebooks | |
| `results/` | Saved simulation results (`.npz`) and tables (`.csv`) | |
| `data/sp500_constituents.csv` | S&P 500 constituents and GICS sectors (Wikipedia) | |

## Usage

```python
import numpy as np
from scipy import stats
from commonnoise import test_statistics, reject

dX = ...                                    # (N, n) array of increments, one row per particle
out = test_statistics(dX)
q = stats.norm.ppf(0.95)
print(out["U"], reject(out["U"], out["V"], q))
```

## Reproducing the results

```bash
pip install -r requirements.txt
jupyter lab
```

Run the notebooks from the root of the repository.

- `simulations.ipynb` reloads by default the long simulations saved in `results/` (about 15 minutes each for Sections 1 and 2).
  Set the `RUN_*` flags to `True` to recompute them. Each section has its own seed.
- `sp500.ipynb` downloads the daily prices from Yahoo Finance with `yfinance` at the first run and caches them in `data/`.
  The prices are not distributed with this repository, and prices downloaded at a later date may differ slightly from those used in the paper.

## License

MIT, see `LICENSE`.

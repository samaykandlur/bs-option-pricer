# monte carlo pricing under GBM, with antithetic + control variate

from dataclasses import dataclass

import numpy as np


@dataclass
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.price - 1.96 * self.std_error,
                self.price + 1.96 * self.std_error)


def price(S, K, T, r, sigma, option_type="call", q=0.0, n_paths=100_000,
          antithetic=True, control_variate=True, seed=None) -> MCResult:
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    rng = np.random.default_rng(seed)

    half = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal(half)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    disc = np.exp(-r * T)

    # S_T = S exp[(r - q - sigma^2/2) T + sigma sqrt(T) Z],  price = e^(-rT) E[payoff]
    def discounted(z):
        ST = S * np.exp(drift + vol * z)
        pay = np.maximum(ST - K, 0.0) if option_type == "call" \
            else np.maximum(K - ST, 0.0)
        return disc * pay, disc * ST

    Y, X = discounted(Z)
    if antithetic:
        # average each pair so samples stay independent
        Y2, X2 = discounted(-Z)
        Y, X = 0.5 * (Y + Y2), 0.5 * (X + X2)

    # control variate: Y' = Y - beta (X - E[X]),  beta = cov(Y, X) / var(X),  E[X] = S e^(-qT)
    if control_variate:
        cov = np.cov(Y, X)
        beta = cov[0, 1] / cov[1, 1]
        Y = Y - beta * (X - S * np.exp(-q * T))

    est = float(Y.mean())
    # std error = sample std / sqrt(n)
    se = float(Y.std(ddof=1) / np.sqrt(len(Y)))
    return MCResult(est, se, n_paths)

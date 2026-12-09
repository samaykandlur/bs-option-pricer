# implied vol: newton steps with a bisection fallback

import numpy as np

from . import black_scholes as bs


def implied_vol(market_price, S, K, T, r, option_type="call", q=0.0,
                tol=1e-8, max_iter=100, lo=1e-4, hi=5.0,
                return_iterations=False):
    # returns nan if the price is outside no-arbitrage bounds:
    # call: max(S e^(-qT) - K e^(-rT), 0) < C < S e^(-qT)
    # put:  max(K e^(-rT) - S e^(-qT), 0) < P < K e^(-rT)
    disc_S, disc_K = S * np.exp(-q * T), K * np.exp(-r * T)
    if option_type == "call":
        lower, upper = max(disc_S - disc_K, 0.0), disc_S
    else:
        lower, upper = max(disc_K - disc_S, 0.0), disc_K
    if not lower < market_price < upper:
        return (float("nan"), 0) if return_iterations else float("nan")

    # starting guess (ATM approximation): sigma0 = sqrt(2 pi / T) * C / S
    sigma = np.clip(np.sqrt(2 * np.pi / T) * market_price / S, 0.05, 2.0)
    for i in range(1, max_iter + 1):
        diff = bs.price(S, K, T, r, sigma, option_type, q) - market_price
        if abs(diff) < tol:
            return (float(sigma), i) if return_iterations else float(sigma)
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        # newton: sigma_new = sigma - (BS(sigma) - price) / vega, bisect if it leaves [lo, hi]
        v = bs.vega(S, K, T, r, sigma, option_type, q)
        step = sigma - diff / v if v > 1e-12 else np.nan
        sigma = step if lo < step < hi else 0.5 * (lo + hi)
    return (float(sigma), max_iter) if return_iterations else float(sigma)


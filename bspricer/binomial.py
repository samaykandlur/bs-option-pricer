# CRR binomial tree (european + american)

import numpy as np


def price(S, K, T, r, sigma, option_type="call", q=0.0, steps=500,
          american=False):
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    # u = e^(sigma sqrt(dt)),  d = 1/u,  p = (e^((r - q) dt) - d) / (u - d)
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("No-arbitrage violated: increase steps")
    disc = np.exp(-r * dt)

    # S_T = S u^j d^(steps - j),  j = 0..steps
    j = np.arange(steps + 1)
    ST = S * u**j * d**(steps - j)
    payoff = (lambda s: np.maximum(s - K, 0.0)) if option_type == "call" \
        else (lambda s: np.maximum(K - s, 0.0))
    V = payoff(ST)

    # V = e^(-r dt) [p V_up + (1 - p) V_down]   (american: max with exercise value)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            Si = S * u**np.arange(i + 1) * d**(i - np.arange(i + 1))
            V = np.maximum(V, payoff(Si))
    return float(V[0])

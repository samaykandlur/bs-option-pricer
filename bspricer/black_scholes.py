# black-scholes closed form prices and greeks

import numpy as np
from scipy.stats import norm

N = norm.cdf
n = norm.pdf


def _check(option_type: str) -> str:
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    return option_type


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    # d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T)
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def price(S, K, T, r, sigma, option_type="call", q=0.0):
    option_type = _check(option_type)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)
    # call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
    # put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)
    if option_type == "call":
        return disc_S * N(d1) - disc_K * N(d2)
    return disc_K * N(-d2) - disc_S * N(-d1)


def delta(S, K, T, r, sigma, option_type="call", q=0.0):
    option_type = _check(option_type)
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    # call: e^(-qT) N(d1),  put: e^(-qT) (N(d1) - 1)
    if option_type == "call":
        return np.exp(-q * T) * N(d1)
    return np.exp(-q * T) * (N(d1) - 1.0)


def gamma(S, K, T, r, sigma, option_type="call", q=0.0):
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    # gamma = e^(-qT) n(d1) / (S sigma sqrt(T))
    return np.exp(-q * T) * n(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, option_type="call", q=0.0):
    # per 1.00 change in vol
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    # vega = S e^(-qT) n(d1) sqrt(T)
    return S * np.exp(-q * T) * n(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma, option_type="call", q=0.0):
    # per year, divide by 365 for per day
    option_type = _check(option_type)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    # call: -S e^(-qT) n(d1) sigma / (2 sqrt(T)) - r K e^(-rT) N(d2) + q S e^(-qT) N(d1)
    # put:  -S e^(-qT) n(d1) sigma / (2 sqrt(T)) + r K e^(-rT) N(-d2) - q S e^(-qT) N(-d1)
    decay = -S * np.exp(-q * T) * n(d1) * sigma / (2 * np.sqrt(T))
    if option_type == "call":
        return (decay - r * K * np.exp(-r * T) * N(d2)
                + q * S * np.exp(-q * T) * N(d1))
    return (decay + r * K * np.exp(-r * T) * N(-d2)
            - q * S * np.exp(-q * T) * N(-d1))


def rho(S, K, T, r, sigma, option_type="call", q=0.0):
    option_type = _check(option_type)
    _, d2 = d1_d2(S, K, T, r, sigma, q)
    # call: K T e^(-rT) N(d2),  put: -K T e^(-rT) N(-d2)
    if option_type == "call":
        return K * T * np.exp(-r * T) * N(d2)
    return -K * T * np.exp(-r * T) * N(-d2)


def greeks(S, K, T, r, sigma, option_type="call", q=0.0) -> dict:
    args = (S, K, T, r, sigma, option_type, q)
    return {
        "price": price(*args),
        "delta": delta(*args),
        "gamma": gamma(*args),
        "vega": vega(*args),
        "theta": theta(*args),
        "rho": rho(*args),
    }

import numpy as np
import pytest

from bspricer import binomial, implied_vol, monte_carlo, vol_smile
from bspricer import black_scholes as bs

# standard textbook case
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

# a spread of cases: (S, T, sigma, q), always K = 100 and r = 6.5%
cases = []
for s in [80.0, 100.0, 120.0]:
    for t in [0.1, 0.5, 2.0]:
        for v in [0.1, 0.3]:
            for q in [0.0, 0.012]:
                cases.append((s, t, v, q))

r2 = 0.065


def test_textbook_values():
    # numbers from Hull
    assert bs.price(S, K, T, r, sigma, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs.price(S, K, T, r, sigma, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("s, t, v, q", cases)
def test_put_call_parity(s, t, v, q):
    call = bs.price(s, 100, t, r2, v, "call", q)
    put = bs.price(s, 100, t, r2, v, "put", q)
    # C - P = S e^(-qT) - K e^(-rT)
    assert call - put == pytest.approx(s * np.exp(-q * t) - 100 * np.exp(-r2 * t), abs=1e-10)


@pytest.mark.parametrize("s, t, v, q", cases)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_vs_finite_differences(s, t, v, q, kind):
    def f(s=s, t=t, v=v, rate=r2):
        return bs.price(s, 100, t, rate, v, kind, q)

    hs = 1e-3 * s
    h = 1e-5

    numeric = {
        "delta": (f(s=s + hs) - f(s=s - hs)) / (2 * hs),
        "gamma": (f(s=s + hs) - 2 * f() + f(s=s - hs)) / hs**2,
        "vega": (f(v=v + h) - f(v=v - h)) / (2 * h),
        "rho": (f(rate=r2 + 1e-6) - f(rate=r2 - 1e-6)) / 2e-6,
        "theta": -(f(t=t + 1e-6) - f(t=t - 1e-6)) / 2e-6,  # time passing = T going down
    }
    g = bs.greeks(s, 100, t, r2, v, kind, q)
    for name in numeric:
        assert g[name] == pytest.approx(numeric[name], rel=1e-4, abs=1e-5), name


@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_converges(kind):
    exact = bs.price(S, K, T, r, sigma, kind)
    err_50 = abs(binomial.price(S, K, T, r, sigma, kind, steps=50) - exact)
    err_1000 = abs(binomial.price(S, K, T, r, sigma, kind, steps=1000) - exact)
    assert err_1000 < 0.005
    assert err_1000 < err_50


def test_american_options():
    # american put is worth more (early exercise pays when r > 0)
    euro_put = binomial.price(S, K, T, r, sigma, "put", steps=1000)
    amer_put = binomial.price(S, K, T, r, sigma, "put", steps=1000, american=True)
    assert amer_put > euro_put + 0.4

    # american call with no dividends = european call
    euro_call = binomial.price(S, K, T, r, sigma, "call", steps=1000)
    amer_call = binomial.price(S, K, T, r, sigma, "call", steps=1000, american=True)
    assert amer_call == pytest.approx(euro_call, abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_monte_carlo_close_to_bs(kind):
    exact = bs.price(S, K, T, r, sigma, kind)
    mc = monte_carlo.price(S, K, T, r, sigma, kind, n_paths=200_000, seed=7)
    assert abs(mc.price - exact) < 4 * mc.std_error
    assert mc.std_error < 0.02


def test_variance_reduction_helps():
    plain = monte_carlo.price(S, K, T, r, sigma, n_paths=100_000,
                              antithetic=False, control_variate=False, seed=1)
    better = monte_carlo.price(S, K, T, r, sigma, n_paths=100_000, seed=1)
    assert better.std_error < plain.std_error / 3


@pytest.mark.parametrize("s, t, v, q", cases)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_gets_vol_back(s, t, v, q, kind):
    if bs.vega(s, 100, t, r2, v, q=q) < 1e-3:
        pytest.skip("price barely depends on vol here")
    p = bs.price(s, 100, t, r2, v, kind, q)
    iv = implied_vol.implied_vol(p, s, 100, t, r2, kind, q)
    assert iv == pytest.approx(v, abs=1e-6)


def test_implied_vol_bad_price():
    # call can't cost more than the stock
    assert np.isnan(implied_vol.implied_vol(150.0, 100, 100, 1, 0.05))


def test_smile_on_fake_chain():
    t = 21 / 365
    chain = vol_smile.synthetic_chain(T=t, r=r2)
    smile, F = vol_smile.compute_smile(chain, t, r2)

    assert F == pytest.approx(24000, rel=1e-3)
    assert (smile.iv - smile.nse_iv).abs().median() < 0.002

    # OTM puts should have higher vol than ATM
    atm = smile.iloc[smile.log_moneyness.abs().argmin()].iv
    assert smile[smile.log_moneyness < -0.05].iv.mean() > atm

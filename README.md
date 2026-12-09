# Black-Scholes option pricer

I wrote a European option pricer in Python from scratch: the Black-Scholes formula and the Greeks, plus a binomial tree and a Monte Carlo pricer to check it against. There's also an implied vol solver, which I used to plot the vol smile on real NIFTY option data from NSE.

The idea was simple: three very different ways of pricing the same option (closed form, a tree, and simulation) should give the same number. If they don't, something is wrong. The tests check this automatically.

## Results

All three agree to within 0.001 for strikes 80 to 120, calls and puts. At the money (S = 100, T = 1, r = 5%, vol = 20%):

|                            | Call             | Put             |
| -------------------------- | ---------------- | --------------- |
| Black-Scholes              | 10.4506          | 5.5735          |
| Binomial, 2000 steps       | 10.4496          | 5.5725          |
| Monte Carlo, 1M paths      | 10.4503 ± 0.0054 | 5.5733 ± 0.0054 |

Some other things I found:

- The Black-Scholes price was inside the Monte Carlo 95% confidence interval in all 10 cases I tried. Adding antithetic variates and a control variate dropped the standard error from 0.0147 to 0.0028, so you'd need about 29x fewer paths for the same accuracy.
- The binomial error goes down roughly like 1/n. The tree can also do American options: the ATM American put is worth about 0.52 more than the European one (6.09 vs 5.57), while the American call comes out the same as the European call, which is what theory says should happen with no dividends.
- The Greek formulas match numerical finite differences on 36 different parameter combinations.
- Implied vol: on 2000 random options the solver gets the vol back to within about 2e-7, usually in 4 iterations (15 at most).
- The closed form is vectorised, so a million prices take under 0.1 s.

Full tables are in [`results/results.md`](results/results.md).

| Binomial convergence                  | Monte Carlo convergence                  |
| ------------------------------------- | ---------------------------------------- |
| ![](results/binomial_convergence.png) | ![](results/monte_carlo_convergence.png) |

![Greeks](results/greeks.png)

## The maths

Under the risk-neutral measure the stock follows

dS = (r − q) S dt + σ S dW

and solving this (Itô on ln S) gives

S_T = S₀ · exp[(r − q − σ²/2)T + σ√T·Z]

which is what the Monte Carlo code simulates.

If you delta-hedge the option the randomness cancels, the hedged portfolio has to earn r, and that gives the Black-Scholes PDE. Solving it for a call:

- C = S₀e^(−qT)·N(d₁) − K·e^(−rT)·N(d₂)
- d₁ = [ln(S₀/K) + (r − q + σ²/2)T] / (σ√T)
- d₂ = d₁ − σ√T

All three methods are computing the same thing, e^(−rT)·E[payoff]. The formula does it exactly, the tree approximates the random walk with up/down steps, and Monte Carlo just averages lots of simulated payoffs.

## NIFTY vol smile

If Black-Scholes were right, implied vol would be the same at every strike. It isn't. `vol_smile.py` backs out the implied vol at each strike from an NSE option chain:

- the forward comes from put-call parity, so I don't need to guess the dividend yield
- only out-of-the-money options are used, since they're the liquid ones
- each strike is solved with the implied vol solver

On the 29 Dec 2026 expiry (data from 8 Dec) I got an ATM vol of 13.3%, and a 5% OTM put at 15.8%. That's the usual index skew: downside protection costs more. My numbers were within about 1 vol point of the IVs NSE publishes.

To run it yourself:

1. Download a csv from [nseindia.com/option-chain](https://www.nseindia.com/option-chain) (pick NIFTY and the expiry first).
2. Put the file name, the expiry and the download date at the top of `scripts/nifty_smile.py`.
3. Run `python scripts/nifty_smile.py`. The plot goes to `results/nifty_smile.png`.

## Files

```
bspricer/
  black_scholes.py   formula + greeks
  binomial.py        binomial tree (european and american)
  monte_carlo.py     monte carlo with variance reduction
  implied_vol.py     implied vol solver
  vol_smile.py       reads the NSE csv, builds the smile
scripts/
  validate.py        compares the pricers, makes the plots
  nifty_smile.py     smile plot for one expiry
tests/
  test_pricer.py
```

## Running it

```bash
pip install -e ".[dev]"
python -m pytest -q
python scripts/validate.py
```

## Limitations

Black-Scholes assumes constant vol and rates, no jumps, and free continuous hedging, none of which is true in practice. The smile plot is basically a picture of that. Things I'd like to add next: a full vol surface across expiries, a stochastic vol model like Heston, and a backtest of delta-hedging P&L.

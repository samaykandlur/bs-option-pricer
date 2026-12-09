# check the three pricers agree with each other and save some plots
# run: python scripts/validate.py   (everything goes into results/)

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from bspricer import binomial, implied_vol, monte_carlo
from bspricer import black_scholes as bs

out = root / "results"
out.mkdir(exist_ok=True)

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

# everything printed also goes into results.md
report = []
def log(text=""):
    print(text)
    report.append(text)


# ---- 1. BS vs binomial vs monte carlo for a few strikes ----
log("## Cross-validation (S=100, T=1, r=5%, vol=20%)\n")
log("| Option | K | Black-Scholes | Binomial (2000 steps) | Monte Carlo (1M paths) +/- 95% CI | BS inside MC CI? |")
log("|---|---|---|---|---|---|")

worst_tree_err = 0
all_inside = True
for kind in ["call", "put"]:
    for strike in [80, 90, 100, 110, 120]:
        exact = bs.price(S, strike, T, r, sigma, option_type=kind)
        tree = binomial.price(S, strike, T, r, sigma, option_type=kind, steps=2000)
        mc = monte_carlo.price(S, strike, T, r, sigma, option_type=kind, n_paths=1_000_000, seed=strike)

        lo, hi = mc.ci95
        inside = lo <= exact <= hi
        if not inside:
            all_inside = False
        worst_tree_err = max(worst_tree_err, abs(tree - exact))

        log("| %s | %d | %.4f | %.4f | %.4f +/- %.4f | %s |"
            % (kind, strike, exact, tree, mc.price, 1.96 * mc.std_error, "yes" if inside else "no"))

log("\nMax |binomial - BS| = %.5f. BS inside every MC 95%% CI: %s.\n" % (worst_tree_err, all_inside))


# ---- 2. binomial error as steps go up ----
exact = bs.price(S, K, T, r, sigma)
steps = np.unique(np.logspace(1, 3.5, 60).astype(int))
errors = [abs(binomial.price(S, K, T, r, sigma, steps=n) - exact) for n in steps]

plt.figure(figsize=(6.5, 4))
plt.loglog(steps, errors, "o-", ms=3, label="|binomial - BS|")
plt.loglog(steps, errors[0] * steps[0] / steps, "--", label="1/n line")
plt.xlabel("tree steps")
plt.ylabel("abs error")
plt.title("Binomial tree converges to Black-Scholes")
plt.legend()
plt.tight_layout()
plt.savefig(out / "binomial_convergence.png")
plt.close()


# ---- 3. monte carlo: plain vs antithetic + control variate ----
paths = np.logspace(3, 6, 13).astype(int)
plain = [monte_carlo.price(S, K, T, r, sigma, n_paths=n, antithetic=False, control_variate=False, seed=11)
         for n in paths]
better = [monte_carlo.price(S, K, T, r, sigma, n_paths=n, seed=11) for n in paths]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
for results, name, color in [(plain, "plain MC", "C1"), (better, "antithetic + control variate", "C0")]:
    prices = np.array([x.price for x in results])
    se = np.array([x.std_error for x in results])
    left.fill_between(paths, prices - 1.96 * se, prices + 1.96 * se, color=color, alpha=0.2)
    left.semilogx(paths, prices, "o-", color=color, ms=3, label=name)
    right.loglog(paths, se, "o-", color=color, ms=3, label=name)

left.axhline(exact, color="black", ls="--", lw=1, label="Black-Scholes")
left.set_xlabel("paths")
left.set_ylabel("price")
left.set_title("MC price with 95% CI")
left.legend(fontsize=8)

right.loglog(paths, plain[0].std_error * np.sqrt(paths[0] / paths), "k:", label="1/sqrt(n) line")
right.set_xlabel("paths")
right.set_ylabel("std error")
right.set_title("Std error vs paths")
right.legend(fontsize=8)

plt.tight_layout()
plt.savefig(out / "monte_carlo_convergence.png")
plt.close()

se_plain = plain[-1].std_error
se_better = better[-1].std_error
log("Variance reduction at 1M paths: std error %.5f -> %.5f (about %.0fx fewer paths for the same accuracy).\n"
    % (se_plain, se_better, (se_plain / se_better) ** 2))


# ---- 4. greeks vs spot for a few maturities ----
spots = np.linspace(60, 140, 400)
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
names = ["delta", "gamma", "vega", "theta"]

for mat, style in [(1.0, "-"), (0.25, "--"), (0.05, ":")]:
    g = bs.greeks(spots, 100, mat, r, sigma)
    for ax, name in zip(axes.flat, names):
        y = g[name]
        if name == "theta":
            y = y / 365  # per day
        ax.plot(spots, y, style, label="T = %sy" % mat)

for ax, name in zip(axes.flat, names):
    ax.axvline(100, color="grey", lw=0.8)
    ax.set_title("Call " + name + (" (per day)" if name == "theta" else ""))
    ax.set_xlabel("spot")
axes[0, 0].legend()
fig.suptitle("Black-Scholes greeks, K = 100")
plt.tight_layout()
plt.savefig(out / "greeks.png")
plt.close()


# ---- 5. implied vol solver: price random options, solve back for vol ----
rng = np.random.default_rng(0)
n = 2000
strikes = rng.uniform(80, 120, n)
mats = rng.uniform(0.05, 2, n)
vols = rng.uniform(0.08, 0.6, n)
kinds = rng.choice(["call", "put"], n)

iv_errors = []
iterations = []
start = time.perf_counter()
for k, t, v, kind in zip(strikes, mats, vols, kinds):
    if bs.vega(100, k, t, r, v) < 1e-3:
        continue  # vol barely moves the price, can't solve reliably
    p = bs.price(100, k, t, r, v, kind)
    iv, its = implied_vol.implied_vol(p, 100, k, t, r, kind, return_iterations=True)
    iv_errors.append(abs(iv - v))
    iterations.append(its)
elapsed = time.perf_counter() - start

log("Implied vol: %d random options, max abs error %.1e, median %d / max %d iterations, %.2f ms per solve.\n"
    % (len(iv_errors), max(iv_errors), np.median(iterations), max(iterations), 1000 * elapsed / len(iv_errors)))


# ---- 6. how fast is vectorised BS ----
n = 1_000_000
many_spots = rng.uniform(80, 120, n)
start = time.perf_counter()
bs.price(many_spots, 100, 1, r, sigma)
log("Vectorised Black-Scholes: {:,} prices in {:.3f} s.".format(n, time.perf_counter() - start))


(out / "results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\nsaved plots and results.md to", out)

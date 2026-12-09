# NIFTY implied vol smile for one expiry
# data: nseindia.com/option-chain -> pick expiry -> download csv

import sys
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from bspricer import vol_smile

# inputs
csv_file = "option-chain-ED-NIFTY-29-Dec-2026.csv"
expiry = date(2026, 12, 29)
today = date(2026, 12, 8)  # day the csv was downloaded
r = 0.065  # risk free rate (cont. compounded)

days = (expiry - today).days
if days <= 0:
    sys.exit("expiry has already passed")
T = days / 365

chain = vol_smile.load_nse_chain(root / csv_file)
smile, F = vol_smile.compute_smile(chain, T, r)
if smile.empty:
    sys.exit("no implied vols found - check the csv is for the right expiry")

print("days to expiry:", days)
print("forward:", round(F, 1))
print("strikes used:", len(smile))

# atm vol = strike closest to the forward
atm = smile.iloc[smile.log_moneyness.abs().argmin()]
print("ATM vol: %.2f%%" % (atm.iv * 100))

# put about 5% below the forward, to see the skew
otm_puts = smile[(smile.log_moneyness > -0.06) & (smile.log_moneyness < -0.04)]
if len(otm_puts) > 0:
    put_vol = otm_puts.iv.mean()
    print("5%% OTM put vol: %.2f%% (skew %+.2f%%)" % (put_vol * 100, (put_vol - atm.iv) * 100))

# compare with NSE's own numbers
err = (smile.iv - smile.nse_iv).abs()
print("avg diff vs NSE IV: %.2f%%" % (err.mean() * 100))

# plot
puts = smile[smile.type == "put"]
calls = smile[smile.type == "call"]

plt.figure(figsize=(8, 5))
plt.plot(puts.strike, puts.iv * 100, "v", label="OTM puts")
plt.plot(calls.strike, calls.iv * 100, "^", label="OTM calls")
plt.plot(smile.strike, smile.nse_iv * 100, color="grey", lw=1, label="NSE IV")
plt.axvline(F, color="black", ls="--", lw=0.8, label="forward")
plt.xlabel("strike")
plt.ylabel("implied vol (%)")
plt.title("NIFTY vol smile, expiry " + str(expiry))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

out = root / "results" / "nifty_smile.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=130)
print("saved", out)

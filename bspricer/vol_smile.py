# implied vol smile from an NSE option chain csv

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .implied_vol import implied_vol

_FIELDS = ["OI", "VOLUME", "IV", "LTP", "BID", "ASK"]


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip()
                         .replace({"-": np.nan, "": np.nan}), errors="coerce")


def load_nse_chain(path: str | Path) -> pd.DataFrame:
    # one row per strike with call_* and put_* columns
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = text.splitlines()
    header_idx = next(i for i, line in enumerate(rows) if "STRIKE" in line.upper())
    parsed = list(csv.reader(io.StringIO("\n".join(rows[header_idx:]))))
    width = max(len(r) for r in parsed)
    raw = pd.DataFrame([r + [""] * (width - len(r)) for r in parsed], dtype=str)
    header = [str(h).strip().upper() for h in raw.iloc[0]]
    body = raw.iloc[1:].reset_index(drop=True)
    k = header.index("STRIKE")

    out = pd.DataFrame({"strike": _num(body.iloc[:, k])})
    for side, cols in (("call", range(0, k)), ("put", range(k + 1, len(header)))):
        for c in cols:
            name = header[c]
            if name in _FIELDS and f"{side}_{name.lower()}" not in out:
                out[f"{side}_{name.lower()}"] = _num(body.iloc[:, c])
    return out.dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)


def _mid(df: pd.DataFrame, side: str) -> pd.Series:
    bid, ask = df.get(f"{side}_bid"), df.get(f"{side}_ask")
    ltp = df.get(f"{side}_ltp")
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    if mid is None:
        return ltp
    ok = (bid > 0) & (ask > 0) & (ask >= bid)
    return mid.where(ok, ltp)


def compute_smile(chain: pd.DataFrame, T: float, r: float,
                  min_price: float = 0.5) -> tuple[pd.DataFrame, float]:
    # returns (smile table, forward)
    df = chain.copy()
    df["call_px"], df["put_px"] = _mid(df, "call"), _mid(df, "put")

    both = df.dropna(subset=["call_px", "put_px"])
    # put-call parity at the strike where |C - P| is smallest: F = K + e^(rT) (C - P)
    atm = both.loc[(both.call_px - both.put_px).abs().idxmin()]
    F = atm.strike + np.exp(r * T) * (atm.call_px - atm.put_px)
    S_eff = F * np.exp(-r * T)  # S_eff = F e^(-rT), so q is not needed

    recs = []
    for _, row in df.iterrows():
        K = row.strike
        side = "put" if K < F else "call"  # OTM only: puts below F, calls above
        px = row[f"{side}_px"]
        if not np.isfinite(px) or px < min_price:
            continue
        iv = implied_vol(px, S_eff, K, T, r, option_type=side)
        if not np.isfinite(iv):
            continue
        nse_iv = row.get(f"{side}_iv", np.nan)
        recs.append(dict(strike=K, type=side, price=px,
                         log_moneyness=np.log(K / F), iv=iv,
                         nse_iv=nse_iv / 100 if np.isfinite(nse_iv) else np.nan))
    return pd.DataFrame(recs), float(F)


def synthetic_chain(F=24000.0, T=21 / 365, r=0.065, atm_vol=0.13,
                    skew=-0.9, curvature=2.5, step=100, width=0.12,
                    seed=0) -> pd.DataFrame:
    # fake chain with a skew, used in tests
    from . import black_scholes as bs
    rng = np.random.default_rng(seed)
    strikes = np.arange(F * (1 - width) // step * step, F * (1 + width), step)
    x = np.log(strikes / F)
    vol = atm_vol + skew * atm_vol * x + curvature * x**2
    S_eff = F * np.exp(-r * T)
    rows = {"strike": strikes}
    for side in ("call", "put"):
        px = bs.price(S_eff, strikes, T, r, vol, side)
        spread = np.maximum(0.05, 0.01 * px) * rng.uniform(0.5, 1.5, len(px))
        rows[f"{side}_bid"] = np.round(np.maximum(px - spread, 0.05), 2)
        rows[f"{side}_ask"] = np.round(px + spread, 2)
        rows[f"{side}_ltp"] = np.round(px, 2)
        rows[f"{side}_iv"] = np.round(vol * 100, 2)
    return pd.DataFrame(rows)

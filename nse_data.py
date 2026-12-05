"""Market data fetchers: NSE (option chain, VIX, GIFT Nifty) and Yahoo Finance
(Nifty history, global indices). Plain functions; the app adds caching."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd
import requests

from strategy import IST

NSE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE}/option-chain",
}

GLOBAL_TICKERS = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Dow Jones": "^DJI",
    "Nikkei 225": "^N225",
    "Hang Seng": "^HSI",
    "Brent crude": "BZ=F",
    "USD/INR": "INR=X",
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(f"{NSE}/option-chain", timeout=10)  # sets the cookies the API needs
    return s


def fetch_expiries() -> list[str]:
    s = _session()
    j = s.get(f"{NSE}/api/option-chain-contract-info?symbol=NIFTY", timeout=10).json()
    return list(j["expiryDates"])


def fetch_chain(expiry: str) -> tuple[pd.DataFrame, float, datetime]:
    """Returns (chain, underlying, quote time)."""
    s = _session()
    url = f"{NSE}/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry={expiry}"
    j = s.get(url, timeout=15).json()
    rec = j["records"]
    rows = []
    for d in rec["data"]:
        row = {"strike": float(d["strikePrice"])}
        for k in ("CE", "PE"):
            o = d.get(k) or {}
            p = k.lower()
            row[f"{p}_ltp"] = float(o.get("lastPrice") or 0)
            row[f"{p}_bid"] = float(o.get("buyPrice1") or 0)
            row[f"{p}_ask"] = float(o.get("sellPrice1") or 0)
            row[f"{p}_oi"] = float(o.get("openInterest") or 0)
            row[f"{p}_chg_oi"] = float(o.get("changeinOpenInterest") or 0)
            row[f"{p}_vol"] = float(o.get("totalTradedVolume") or 0)
            row[f"{p}_iv_nse"] = float(o.get("impliedVolatility") or 0)
        rows.append(row)
    chain = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    ts = datetime.strptime(rec["timestamp"], "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
    return chain, float(rec["underlyingValue"]), ts


def fetch_indices() -> dict:
    s = _session()
    j = s.get(f"{NSE}/api/allIndices", timeout=10).json()
    out = {}
    for x in j["data"]:
        if x["index"] in ("NIFTY 50", "INDIA VIX"):
            out[x["index"]] = {
                "last": float(x["last"]),
                "prev_close": float(x["previousClose"]),
                "open": float(x.get("open") or 0),
                "high": float(x.get("high") or 0),
                "low": float(x.get("low") or 0),
                "pct": float(x.get("percentChange") or 0),
                "week_ago": float(x.get("oneWeekAgoVal") or 0),
            }
    try:
        g = s.get(f"{NSE}/api/marketStatus", timeout=10).json().get("giftnifty") or {}
        out["GIFT"] = {"last": float(g.get("LASTPRICE") or 0), "pct": float(g.get("PERCHANGE") or 0),
                       "time": g.get("TIMESTMP", "")}
    except Exception:  # noqa: BLE001 - GIFT Nifty is optional
        out["GIFT"] = None
    return out


def fetch_history() -> pd.DataFrame:
    """Daily Nifty and India VIX closes for the last ~3 months."""
    import yfinance as yf

    d = yf.download(["^NSEI", "^INDIAVIX"], period="3mo", progress=False, auto_adjust=False)["Close"]
    d = d.rename(columns={"^NSEI": "nifty", "^INDIAVIX": "vix"}).dropna(subset=["nifty"])
    d.index = pd.to_datetime(d.index).date
    return d


def fetch_global() -> dict[str, dict]:
    import yfinance as yf

    d = yf.download(list(GLOBAL_TICKERS.values()), period="7d", progress=False, auto_adjust=False)["Close"]
    out = {}
    for name, t in GLOBAL_TICKERS.items():
        if t not in d:
            continue
        s = d[t].dropna()
        if len(s) >= 2:
            out[name] = {"last": float(s.iloc[-1]), "pct": float((s.iloc[-1] / s.iloc[-2] - 1) * 100),
                         "date": str(pd.to_datetime(s.index[-1]).date())}
    return out


def fallback_expiries(start, n: int = 6) -> list[str]:
    """Next weekly Nifty expiries (Tuesdays) from `start`, used when NSE is unreachable.
    Holiday shifts are not known here."""
    from datetime import timedelta

    out, d = [], start
    while len(out) < n:
        if d.weekday() == 1:
            out.append(d.strftime("%d-%b-%Y"))
        d += timedelta(days=1)
    return out


def fetch_indices_yahoo() -> dict:
    """Nifty and India VIX from Yahoo Finance, in the same shape as fetch_indices()."""
    import yfinance as yf

    d = yf.download(["^NSEI", "^INDIAVIX"], period="1mo", progress=False, auto_adjust=False)

    def pack(t: str) -> dict:
        c = d["Close"][t].dropna()
        last, prev = float(c.iloc[-1]), float(c.iloc[-2])
        return {"last": last, "prev_close": prev, "open": float(d["Open"][t].dropna().iloc[-1]),
                "high": float(d["High"][t].dropna().iloc[-1]), "low": float(d["Low"][t].dropna().iloc[-1]),
                "pct": (last / prev - 1) * 100, "week_ago": float(c.iloc[-6]) if len(c) >= 6 else 0.0}

    return {"NIFTY 50": pack("^NSEI"), "INDIA VIX": pack("^INDIAVIX"), "GIFT": None}


def history_stats(hist: pd.DataFrame, today) -> dict:
    """Previous-session and 5-session change, and 10-day realised volatility,
    using only completed sessions (rows before today)."""
    closes = hist.loc[[d for d in hist.index if d < today], "nifty"].dropna()
    if len(closes) < 12:
        return {}
    r = np.log(closes / closes.shift(1)).dropna()
    return {
        "last_close": float(closes.iloc[-1]),
        "prev_day_pct": float((closes.iloc[-1] / closes.iloc[-2] - 1) * 100),
        "week_pct": float((closes.iloc[-1] / closes.iloc[-6] - 1) * 100),
        "rv10": float(r.tail(10).std() * math.sqrt(252) * 100),
        "spark": closes.tail(20).round(1).tolist(),
    }


def synthetic_chain(spot: float, vix: float, expiry: str, now: datetime) -> pd.DataFrame:
    """Black-Scholes chain with a mild skew, used only when NSE is unreachable."""
    from strategy import bs_price, expiry_datetime, years_between

    T = max(years_between(now, expiry_datetime(expiry)), 1e-4)
    atm = round(spot / 50) * 50
    rows = []
    for K in np.arange(atm - 2000, atm + 2050, 50):
        m = math.log(K / spot)
        iv = vix / 100 * (1 + 1.5 * max(-m, 0) + 0.3 * abs(m))  # puts carry a skew premium
        row = {"strike": float(K)}
        for kind in ("CE", "PE"):
            p = kind.lower()
            price = round(float(bs_price(spot, K, T, iv, kind)), 2)
            row.update({f"{p}_ltp": price, f"{p}_bid": max(price - 0.1, 0), f"{p}_ask": price + 0.1,
                        f"{p}_oi": 0.0, f"{p}_chg_oi": 0.0, f"{p}_vol": 0.0, f"{p}_iv_nse": iv * 100})
        rows.append(row)
    return pd.DataFrame(rows)

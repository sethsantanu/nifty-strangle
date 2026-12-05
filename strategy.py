"""Pricing, signal scoring, strike selection and stop-loss maths for an
intraday Nifty short strangle. No Streamlit code lives here."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

IST = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
SESSION_MIN = 375.0
# Overnight/weekend gaps carry some decay too, but far less than a session.
# A weeknight counts as a quarter of a trading session.
NIGHT_WEIGHT = 0.25
UNITS_PER_YEAR = 252 * (1 + NIGHT_WEIGHT)
RISK_FREE = 0.065


# --------------------------------------------------------------------------
# Market-time clock
# --------------------------------------------------------------------------
def _next_session_open(after: datetime) -> datetime:
    d = after.date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return datetime.combine(d, SESSION_OPEN, IST)


def market_units(t0: datetime, t1: datetime) -> float:
    """Trading-session units between t0 and t1 (1 unit = one full session).
    Holidays are ignored."""
    if t1 <= t0:
        return 0.0
    units = 0.0
    d = t0.date() - timedelta(days=4)
    while d <= t1.date():
        if d.weekday() < 5:
            s = datetime.combine(d, SESSION_OPEN, IST)
            e = datetime.combine(d, SESSION_CLOSE, IST)
            lo, hi = max(s, t0), min(e, t1)
            if hi > lo:
                units += (hi - lo).total_seconds() / 60 / SESSION_MIN
            nxt = _next_session_open(e)
            lo, hi = max(e, t0), min(nxt, t1)
            if hi > lo:
                units += NIGHT_WEIGHT * (hi - lo).total_seconds() / (nxt - e).total_seconds()
        d += timedelta(days=1)
    return units


def years_between(t0: datetime, t1: datetime) -> float:
    return market_units(t0, t1) / UNITS_PER_YEAR


def is_session_open(now: datetime) -> bool:
    return now.weekday() < 5 and SESSION_OPEN <= now.time() < SESSION_CLOSE


def plan_entry_time(now: datetime) -> datetime:
    """Entry is 09:30 of today's session, or now if later; otherwise the next session's 09:30."""
    nine30 = time(9, 30)
    if now.weekday() < 5 and now.time() < time(15, 0):
        return max(now, datetime.combine(now.date(), nine30, IST))
    return _next_session_open(now).replace(hour=9, minute=30)


def expiry_datetime(expiry: str) -> datetime:
    return datetime.combine(datetime.strptime(expiry, "%d-%b-%Y").date(), SESSION_CLOSE, IST)


# --------------------------------------------------------------------------
# Black-Scholes
# --------------------------------------------------------------------------
def bs_price(S, K, T, sigma, kind: str, r: float = RISK_FREE):
    S = np.asarray(S, dtype=float)
    intrinsic = np.maximum(S - K, 0.0) if kind == "CE" else np.maximum(K - S, 0.0)
    if T <= 1e-9 or sigma <= 1e-6:
        return intrinsic
    sq = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    if kind == "CE":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(S, K, T, sigma, kind: str, r: float = RISK_FREE) -> float:
    if T <= 1e-9 or sigma <= 1e-6:
        return float((S > K) if kind == "CE" else -(S < K))
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return float(norm.cdf(d1) if kind == "CE" else norm.cdf(d1) - 1)


def prob_otm(S, K, T, sigma, kind: str, r: float = RISK_FREE) -> float:
    if T <= 1e-9 or sigma <= 1e-6:
        return float(S < K if kind == "CE" else S > K)
    d2 = (math.log(S / K) + (r - 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return float(norm.cdf(-d2) if kind == "CE" else norm.cdf(d2))


def implied_vol(price, S, K, T, kind: str) -> float:
    if not price or price <= 0 or T <= 1e-9:
        return float("nan")
    intrinsic = max(S - K, 0.0) if kind == "CE" else max(K - S, 0.0)
    if price <= intrinsic + 0.05:
        return float("nan")
    f = lambda v: float(bs_price(S, K, T, v, kind)) - price  # noqa: E731
    try:
        return brentq(f, 0.01, 4.0, xtol=1e-5)
    except ValueError:
        return float("nan")


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


@dataclass
class Signals:
    bias: float  # -1 bearish .. +1 bullish
    risk: float  # 0 calm .. 1.5 dangerous
    rows: list[dict] = field(default_factory=list)
    verdict: str = "trade"  # trade | caution | skip
    reasons: list[str] = field(default_factory=list)


def compute_signals(
    *,
    spot: float,
    vix: float,
    vix_prev: float,
    pcr: float,
    today_pct: float | None,
    gift_pct: float | None,
    prev_day_pct: float,
    week_pct: float,
    global_pct: dict[str, float],
    realized_vol: float | None,
    event_day: bool,
    expiry_day: bool,
    max_ce_oi_strike: float,
    max_pe_oi_strike: float,
) -> Signals:
    rows: list[dict] = []
    bias = 0.0
    risk = 0.0

    def add_bias(name, reading, score, weight, note):
        nonlocal bias
        bias += score * weight
        label = "Bullish" if score > 0.2 else "Bearish" if score < -0.2 else "Neutral"
        rows.append({"Factor": name, "Reading": reading, "Signal": label,
                     "Score": round(score * weight, 2), "Effect": note})

    def add_risk(name, reading, score, weight, note):
        nonlocal risk
        risk += score * weight
        label = "High" if score > 0.66 else "Elevated" if score > 0.33 else "Low"
        rows.append({"Factor": name, "Reading": reading, "Signal": f"Risk: {label}",
                     "Score": round(score * weight, 2), "Effect": note})

    # --- direction -----------------------------------------------------
    add_bias("Put-call ratio (OI)", f"{pcr:.2f}", _clip((pcr - 1.0) / 0.4), 0.25,
             "PCR > 1 means put writers are confident (support below). Above 1.5 can mean overbought.")
    if today_pct is not None:
        add_bias("Nifty move so far today", f"{today_pct:+.2f}%", _clip(today_pct / 0.6), 0.30,
                 "Momentum after the open tends to persist on trend days.")
    elif gift_pct is not None:
        add_bias("GIFT Nifty (pre-open cue)", f"{gift_pct:+.2f}%", _clip(gift_pct / 0.6), 0.30,
                 "Indicates the likely gap at the open.")
    add_bias("Previous session", f"{prev_day_pct:+.2f}%", _clip(prev_day_pct / 1.0), 0.15,
             "Strong prior-day moves often follow through in the first hours.")
    add_bias("Last 5 sessions", f"{week_pct:+.2f}%", _clip(week_pct / 2.0), 0.10,
             "Weekly trend.")
    us = [v for k, v in global_pct.items() if k in ("S&P 500", "Nasdaq", "Dow Jones")]
    asia = [v for k, v in global_pct.items() if k in ("Nikkei 225", "Hang Seng")]
    g_score = 0.0
    if us:
        g_score += 0.6 * _clip(float(np.mean(us)) / 1.0)
    if asia:
        g_score += 0.4 * _clip(float(np.mean(asia)) / 1.5)
    g_read = ", ".join(f"{k} {v:+.1f}%" for k, v in global_pct.items()) or "n/a"
    add_bias("Global markets", g_read, g_score, 0.20, "Overnight US and live Asian sentiment.")

    # --- risk (how far away strikes must be) -------------------------------
    add_risk("India VIX level", f"{vix:.2f}", _clip((vix - 12) / 10, 0, 1), 0.30,
             "Higher VIX = bigger expected swings; strikes are placed further away.")
    vix_chg = (vix / vix_prev - 1) * 100 if vix_prev else 0.0
    add_risk("India VIX change", f"{vix_chg:+.1f}%", _clip(vix_chg / 10, 0, 1), 0.20,
             "Rising VIX inflates option prices against a seller even if Nifty is flat.")
    if realized_vol:
        ratio = realized_vol / vix
        add_risk("Realised vs implied vol", f"10-day realised {realized_vol:.1f} vs VIX {vix:.1f}",
                 _clip((ratio - 0.9) / 0.4, 0, 1), 0.15,
                 "If Nifty actually moves more than VIX implies, premiums are too cheap to sell.")
    gap = today_pct if today_pct is not None else gift_pct
    if gap is not None:
        add_risk("Gap / opening move size", f"{abs(gap):.2f}%", _clip(abs(gap) / 1.0, 0, 1), 0.15,
                 "Large gaps often lead to trend days that break strangles.")
    if us:
        add_risk("US market move size", f"{abs(np.mean(us)):.2f}%", _clip(abs(float(np.mean(us))) / 1.5, 0, 1), 0.10,
                 "Big overnight moves bring follow-through volatility.")
    if expiry_day:
        add_risk("Expiry day", "Yes", 1.0, 0.10,
                 "Fastest decay but highest gamma: a 100-point move can double a premium.")
    if event_day:
        add_risk("Event day (manual)", "Yes", 1.0, 0.50,
                 "RBI policy, Budget, Fed, election results and similar events produce outsized moves.")

    rows.append({"Factor": "OI walls", "Reading": f"Max call OI {max_ce_oi_strike:.0f} / max put OI {max_pe_oi_strike:.0f}",
                 "Signal": "Info", "Score": 0.0,
                 "Effect": "Heavy call OI often acts as resistance and heavy put OI as support. Strikes beyond them are better protected."})

    risk = _clip(risk, 0, 1.5)
    bias = _clip(bias)
    us_move = float(np.mean(us)) if us else 0.0
    us_big = abs(us_move) > 1.25
    sig = Signals(bias=bias, risk=risk, rows=rows)
    if event_day or vix > 22 or vix_chg > 12 or (gap is not None and abs(gap) > 1.2):
        sig.verdict = "skip"
    elif risk > 0.55 or vix_chg > 6 or (gap is not None and abs(gap) > 0.7) or us_big:
        sig.verdict = "caution"
    if event_day:
        sig.reasons.append("Event day flagged.")
    if vix > 22:
        sig.reasons.append(f"India VIX is very high ({vix:.1f}).")
    if vix_chg > 6:
        sig.reasons.append(f"India VIX is rising fast ({vix_chg:+.1f}%).")
    if gap is not None and abs(gap) > 0.7:
        sig.reasons.append(f"Large opening move ({gap:+.2f}%).")
    if us_big:
        sig.reasons.append(f"US markets moved {us_move:+.1f}% overnight; expect a volatile open.")
    if risk > 0.55:
        sig.reasons.append(f"Overall risk score is high ({risk:.2f}).")
    return sig


# --------------------------------------------------------------------------
# Strike selection
# --------------------------------------------------------------------------
@dataclass
class Leg:
    kind: str  # CE or PE
    strike: float
    entry: float  # estimated premium at planned entry
    ltp: float
    bid: float
    ask: float
    oi: float
    iv: float  # decimal
    side: int = -1  # -1 short, +1 long (wings)

    def value(self, S, T, iv_shift: float = 0.0):
        return bs_price(S, self.strike, T, max(self.iv + iv_shift, 0.01), self.kind)


def prepare_chain(chain: pd.DataFrame, spot: float, quote_time: datetime,
                  entry_time: datetime, expiry: str, fallback_iv: float) -> pd.DataFrame:
    """Adds own IVs (from mid price at quote time) and the estimated premium at entry time."""
    exp_dt = expiry_datetime(expiry)
    T_q = max(years_between(quote_time, exp_dt), 1e-6)
    T_e = max(years_between(entry_time, exp_dt), 1e-6)
    df = chain.copy()
    for k in ("ce", "pe"):
        kind = k.upper()
        mid = np.where((df[f"{k}_bid"] > 0) & (df[f"{k}_ask"] > 0),
                       (df[f"{k}_bid"] + df[f"{k}_ask"]) / 2, df[f"{k}_ltp"])
        df[f"{k}_mid"] = mid
        ivs = [implied_vol(p, spot, K, T_q, kind) for p, K in zip(mid, df["strike"])]
        iv = pd.Series(ivs, index=df.index)
        nse_iv = df[f"{k}_iv_nse"].replace(0, np.nan) / 100
        iv = iv.fillna(nse_iv).fillna(fallback_iv)
        df[f"{k}_iv"] = iv
        df[f"{k}_entry"] = [float(bs_price(spot, K, T_e, v, kind)) for K, v in zip(df["strike"], iv)]
    df.attrs["T_entry"] = T_e
    return df


@dataclass
class Plan:
    expiry: str
    ce: Leg
    pe: Leg
    wings: list[Leg]
    k_ce: float
    k_pe: float
    sigma_day: float
    warnings: list[str] = field(default_factory=list)

    @property
    def legs(self) -> list[Leg]:
        return [self.ce, self.pe, *self.wings]

    @property
    def net_credit(self) -> float:
        return sum(-leg.side * leg.entry for leg in self.legs)


def _leg_from_row(row: pd.Series, kind: str, side: int = -1) -> Leg:
    k = kind.lower()
    return Leg(kind=kind, strike=float(row["strike"]), entry=float(row[f"{k}_entry"]),
               ltp=float(row[f"{k}_ltp"]), bid=float(row[f"{k}_bid"]), ask=float(row[f"{k}_ask"]),
               oi=float(row[f"{k}_oi"]), iv=float(row[f"{k}_iv"]), side=side)


def select_strikes(df: pd.DataFrame, spot: float, vix: float, sig: Signals, target_premium: float,
                   expiry: str, wing_width: float | None = None,
                   ce_override: float | None = None, pe_override: float | None = None) -> Plan:
    sigma_day = spot * vix / 100 / math.sqrt(252)
    b = sig.bias
    k_ce = max(0.8, 1.0 + 0.8 * sig.risk + 0.35 * max(b, 0) - 0.15 * max(-b, 0))
    k_pe = max(0.8, 1.0 + 0.8 * sig.risk + 0.35 * max(-b, 0) - 0.15 * max(b, 0))
    warnings: list[str] = []

    def pick(kind: str, k_mult: float, override: float | None) -> pd.Series:
        kk = kind.lower()
        otm = df[df["strike"] > spot] if kind == "CE" else df[df["strike"] < spot]
        otm = otm.assign(dist=(otm["strike"] - spot).abs())
        liquid = otm[(otm[f"{kk}_bid"] > 0) & (otm[f"{kk}_oi"] > 0)]
        if liquid.empty:
            liquid = otm
        if override is not None and (df["strike"] == override).any():
            return df[df["strike"] == override].iloc[0]
        safe = liquid[liquid["dist"] >= k_mult * sigma_day].sort_values("dist")
        if safe.empty:
            return liquid.sort_values("dist").iloc[-1]
        rich = safe[safe[f"{kk}_entry"] >= target_premium]
        if not rich.empty:
            return rich.iloc[-1]  # farthest strike that still pays the target
        row = safe.iloc[0]  # nearest safe strike = highest safe premium
        warnings.append(
            f"{kind}: no strike beyond the safety distance ({k_mult:.2f}σ ≈ {k_mult * sigma_day:.0f} pts) "
            f"pays ₹{target_premium:.0f}. Best safe premium is ₹{row[f'{kk}_entry']:.1f} at {row['strike']:.0f}.")
        return row

    ce_row = pick("CE", k_ce, ce_override)
    pe_row = pick("PE", k_pe, pe_override)
    ce, pe = _leg_from_row(ce_row, "CE"), _leg_from_row(pe_row, "PE")
    wings: list[Leg] = []
    if wing_width:
        for leg, kind in ((ce, "CE"), (pe, "PE")):
            target = leg.strike + wing_width if kind == "CE" else leg.strike - wing_width
            row = df.iloc[(df["strike"] - target).abs().argsort().iloc[0]]
            wings.append(_leg_from_row(row, kind, side=+1))
    return Plan(expiry=expiry, ce=ce, pe=pe, wings=wings, k_ce=k_ce, k_pe=k_pe,
                sigma_day=sigma_day, warnings=warnings)


# --------------------------------------------------------------------------
# P&L, charges, zones
# --------------------------------------------------------------------------
def leg_pnl(leg: Leg, S, T, iv_shift: float = 0.0):
    """P&L per unit of underlying (multiply by quantity)."""
    return -leg.side * (leg.entry - leg.value(S, T, iv_shift))


def plan_pnl(plan: Plan, S, T, iv_shift: float = 0.0):
    return sum(leg_pnl(leg, S, T, iv_shift) for leg in plan.legs)


def charges_for(plan: Plan, exit_values: dict[int, float], qty: int, stt_rate: float,
                brokerage_per_order: float = 20.0) -> float:
    """Approximate round-trip charges for the whole position (all legs, qty units)."""
    sell_turn = buy_turn = 0.0
    for i, leg in enumerate(plan.legs):
        ex = exit_values.get(i, leg.entry)
        if leg.side == -1:
            sell_turn += leg.entry * qty
            buy_turn += ex * qty
        else:
            buy_turn += leg.entry * qty
            sell_turn += ex * qty
    orders = 2 * len(plan.legs)
    brokerage = brokerage_per_order * orders
    stt = stt_rate * sell_turn
    exch = 0.0003503 * (sell_turn + buy_turn)
    sebi = 1e-6 * (sell_turn + buy_turn)
    stamp = 0.00003 * buy_turn
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


def crossings(x: np.ndarray, y: np.ndarray, level: float = 0.0) -> list[float]:
    out = []
    z = y - level
    for i in range(len(x) - 1):
        if z[i] == 0:
            out.append(float(x[i]))
        elif z[i] * z[i + 1] < 0:
            out.append(float(x[i] - z[i] * (x[i + 1] - x[i]) / (z[i + 1] - z[i])))
    return out


def nearest_below(xs: list[float], ref: float) -> float | None:
    c = [v for v in xs if v < ref]
    return max(c) if c else None


def nearest_above(xs: list[float], ref: float) -> float | None:
    c = [v for v in xs if v > ref]
    return min(c) if c else None


def suggest_roll(df: pd.DataFrame, plan: Plan, S_adj: float, T_mid: float, up: bool) -> dict | None:
    """When Nifty moves toward one strike, roll the untested leg closer so that
    its premium matches the tested leg's current premium (re-balancing deltas)."""
    tested = plan.ce if up else plan.pe
    tested_val = float(tested.value(S_adj, T_mid))
    kind = "PE" if up else "CE"
    kk = kind.lower()
    cand = df[df["strike"] < S_adj - 50] if up else df[df["strike"] > S_adj + 50]
    if cand.empty:
        return None
    vals = np.array([float(bs_price(S_adj, K, T_mid, v, kind)) for K, v in zip(cand["strike"], cand[f"{kk}_iv"])])
    i = int(np.argmin(np.abs(vals - tested_val)))
    return {"nifty": S_adj, "tested": f"{tested.strike:.0f} {tested.kind}", "tested_value": tested_val,
            "old": (plan.pe if up else plan.ce).strike, "new": float(cand["strike"].iloc[i]),
            "new_value": float(vals[i]), "kind": kind}

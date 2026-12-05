"""Nifty intraday short-strangle planner.

Run:  streamlit run app.py
"""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import nse_data as nd
import strategy as sg

st.set_page_config(page_title="Nifty strangle planner", page_icon=":material/candlestick_chart:", layout="wide")

CALL_C, PUT_C = "#f47230", "#257de0"  # categorical slots: call = orange, put = blue
GOOD, BAD = "#0aac23", "#dc3c3d"  # status colours, used only for profit / loss
INK, MUTED, GRID = "#191919", "#666666", "#c2c2c2"
JOURNAL = Path(__file__).parent / "journal.csv"


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_data(ttl="5m", show_spinner=False)
def load_expiries() -> list[str]:
    return nd.fetch_expiries()


@st.cache_data(ttl="1m", show_spinner=False, max_entries=8)
def load_chain(expiry: str):
    return nd.fetch_chain(expiry)


@st.cache_data(ttl="1m", show_spinner=False)
def load_indices() -> dict:
    return nd.fetch_indices()


@st.cache_data(ttl="1m", show_spinner=False)
def load_indices_yahoo() -> dict:
    return nd.fetch_indices_yahoo()


@st.cache_data(ttl="30m", show_spinner=False)
def load_history() -> pd.DataFrame:
    return nd.fetch_history()


@st.cache_data(ttl="10m", show_spinner=False)
def load_global() -> dict:
    return nd.fetch_global()


def safe(fn, *args):
    try:
        return fn(*args), None
    except Exception as e:  # noqa: BLE001 - every source is optional except the chain
        return None, f"{type(e).__name__}: {e}"


def inr(x: float) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}₹{abs(x):,.0f}"


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
now = datetime.now(sg.IST)
entry_dt = sg.plan_entry_time(now)

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Nifty strangle planner")
    st.space("stretch")
    st.caption(f"Refreshed {now:%H:%M:%S}")
    st.button("Refresh", icon=":material/refresh:", type="primary", on_click=st.cache_data.clear,
              help="Fetch the latest option chain, VIX and global data, then recalculate.")

with st.sidebar:
    st.header(":material/tune: Settings")
    target_income = st.number_input("Daily income target (₹)", 500, 500_000, 5000, step=500)
    target_prem = st.number_input("Target premium per leg (₹)", 5, 500, 50, step=5,
                                  help="Premium per unit (Nifty points) you want to collect on each leg.")
    lot_size = st.number_input("Nifty lot size", 1, 500, 65, help="65 since the 2026 revision. Check with your broker.")
    auto_lots = st.toggle("Size lots to hit the target", value=True)
    lots_manual = st.number_input("Lots", 1, 200, 3, disabled=auto_lots)
    max_loss = st.number_input("Max loss you accept today (₹)", 500, 1_000_000, 5000, step=500,
                               help="Used to place the Nifty-point stop-loss levels.")
    event_day = st.toggle("Event day today", help="RBI policy, Budget, US Fed/CPI, election results, big global events.")

    st.subheader("Position")
    expiries, exp_err = safe(load_expiries)
    if not expiries:
        expiries = nd.fallback_expiries(entry_dt.date())
        st.caption("Expiries estimated (next Tuesdays). NSE did not respond; holiday shifts are not known.")
    expiry = st.selectbox("Expiry", expiries[:6], index=0,
                          help="Nearest weekly expiry decays fastest. Next week is safer but pays less per day.")
    wings_on = st.toggle("Buy protective wings (iron condor)", value=False,
                         help="Buy far OTM options to cap the worst-case loss and cut margin.")
    wing_width = st.select_slider("Wing distance beyond sold strike (pts)", [100, 150, 200, 250, 300, 400, 500],
                                  value=200, disabled=not wings_on)
    exit_time = st.time_input("Square-off time", time(15, 15), step=300)
    iv_shift = st.slider("VIX change by square-off (points)", -3.0, 5.0, 0.0, 0.5,
                         help="Stress test: a rising VIX makes both sold options costlier to buy back.")

    st.subheader("Costs")
    stt_pct = st.number_input("STT on option sell (%)", 0.0, 1.0, 0.15, 0.01, format="%.3f",
                              help="0.15% of premium after Budget 2026. Verify the current rate.")
    brokerage = st.number_input("Brokerage per order (₹)", 0.0, 100.0, 20.0, 5.0)

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
indices, idx_err = safe(load_indices)
chain_res, chain_err = safe(load_chain, expiry)
hist, _ = safe(load_history)
glob, _ = safe(load_global)
index_source = "NSE"
if not indices:
    indices, idx_err2 = safe(load_indices_yahoo)
    index_source = "Yahoo Finance"
    if not indices:
        st.error(f"Market data unavailable (NSE: {idx_err}; Yahoo: {idx_err2}). Click **Refresh** in a minute.",
                 title="No data")
        st.stop()

nifty, vixd, gift = indices["NIFTY 50"], indices["INDIA VIX"], indices.get("GIFT")
vix = vixd["last"]
session_live = sg.is_session_open(now) and entry_dt.date() == now.date()

simulated = False
if chain_res:
    chain, under, quote_time = chain_res
    spot = under if session_live else nifty["last"]
else:
    simulated = True
    spot, quote_time = nifty["last"], now
    chain = nd.synthetic_chain(spot, vix, expiry, now)

exp_dt = sg.expiry_datetime(expiry)
exit_dt = datetime.combine(entry_dt.date(), exit_time, sg.IST)
expiry_day = entry_dt.date() == exp_dt.date()
if exit_dt > exp_dt:
    exit_dt = exp_dt

df = sg.prepare_chain(chain, spot, quote_time, entry_dt, expiry, fallback_iv=vix / 100)
T_entry = df.attrs["T_entry"]
T_exit = sg.years_between(exit_dt, exp_dt)
T_sl = sg.years_between(entry_dt + timedelta(minutes=45), exp_dt)
T_mid = sg.years_between(entry_dt + timedelta(hours=2), exp_dt)

if simulated:  # no real open interest: PCR and OI walls are unknown, treat as neutral
    pcr, max_ce, max_pe = 1.0, float("inf"), float("-inf")
else:
    pcr = chain["pe_oi"].sum() / max(chain["ce_oi"].sum(), 1)
    max_ce = float(chain.loc[chain["ce_oi"].idxmax(), "strike"])
    max_pe = float(chain.loc[chain["pe_oi"].idxmax(), "strike"])

hstats = nd.history_stats(hist, entry_dt.date()) if hist is not None else {}
prev_day_pct = hstats.get("prev_day_pct", nifty["pct"])
week_pct = hstats.get("week_pct", (nifty["last"] / nifty["week_ago"] - 1) * 100 if nifty["week_ago"] else 0.0)
global_pct = {k: v["pct"] for k, v in (glob or {}).items() if k in ("S&P 500", "Nasdaq", "Dow Jones", "Nikkei 225", "Hang Seng")}

sig = sg.compute_signals(
    spot=spot, vix=vix, vix_prev=vixd["prev_close"], pcr=pcr,
    today_pct=nifty["pct"] if session_live else None,
    gift_pct=gift["pct"] if gift else None,
    prev_day_pct=prev_day_pct, week_pct=week_pct, global_pct=global_pct,
    realized_vol=hstats.get("rv10"), event_day=event_day, expiry_day=expiry_day,
    max_ce_oi_strike=max_ce, max_pe_oi_strike=max_pe,
)
if simulated:
    sig.rows = [r for r in sig.rows if r["Factor"] not in ("Put-call ratio (OI)", "OI walls")]

# Manual strike overrides (sidebar, needs the chain)
with st.sidebar:
    st.subheader("Override strikes")
    ce_opts = ["Auto"] + [f"{k:.0f}" for k in df["strike"] if spot < k < spot + 2500]
    pe_opts = ["Auto"] + [f"{k:.0f}" for k in df["strike"][::-1] if spot - 2500 < k < spot]
    ce_pick = st.selectbox("Call strike to sell", ce_opts)
    pe_pick = st.selectbox("Put strike to sell", pe_opts)
    ce_live = pe_live = 0.0
    if simulated:
        st.subheader("Premiums from your broker")
        st.caption("NSE did not send live prices. Type the current premiums of the two strikes shown on the "
                   "main screen so targets and stops use real prices. Leave 0 to use estimates.")
        ce_live = st.number_input("Call premium (₹)", 0.0, 5000.0, 0.0, 0.5)
        pe_live = st.number_input("Put premium (₹)", 0.0, 5000.0, 0.0, 0.5)

plan = sg.select_strikes(
    df, spot, vix, sig, target_prem, expiry, wing_width if wings_on else None,
    ce_override=None if ce_pick == "Auto" else float(ce_pick),
    pe_override=None if pe_pick == "Auto" else float(pe_pick),
)
for _leg, _px in ((plan.ce, ce_live), (plan.pe, pe_live)):
    if _px > 0:  # user-entered live premium replaces the estimate; re-derive its implied volatility
        _leg.entry = _leg.ltp = _px
        _iv = sg.implied_vol(_px, spot, _leg.strike, T_entry, _leg.kind)
        if _iv == _iv:
            _leg.iv = _iv
manual_prices = ce_live > 0 or pe_live > 0

# --------------------------------------------------------------------------
# Position sizing and P&L numbers
# --------------------------------------------------------------------------
stt = stt_pct / 100
exit_vals = {i: float(leg.value(spot, T_exit, iv_shift / 100)) for i, leg in enumerate(plan.legs)}
flat_unit = float(sg.plan_pnl(plan, spot, T_exit, iv_shift / 100))
charges_lot = sg.charges_for(plan, exit_vals, lot_size, stt, brokerage)
net_per_lot = flat_unit * lot_size - charges_lot
if auto_lots:
    lots = min(200, max(1, math.ceil(target_income / net_per_lot))) if net_per_lot > 0 else lots_manual
else:
    lots = lots_manual
qty = lots * lot_size
charges_total = sg.charges_for(plan, exit_vals, qty, stt, brokerage)
expected_eod = flat_unit * qty - charges_total

sd = plan.sigma_day
lo_x = min(plan.pe.strike, spot) - 2.2 * sd
hi_x = max(plan.ce.strike, spot) + 2.2 * sd
grid = np.arange(math.floor(lo_x / 5) * 5, math.ceil(hi_x / 5) * 5 + 5, 5.0)
ivs = iv_shift / 100
pnl_eod = sg.plan_pnl(plan, grid, T_exit, ivs) * qty - charges_total
pnl_exp = sg.plan_pnl(plan, grid, 0.0) * qty - charges_total
pnl_sl = sg.plan_pnl(plan, grid, T_sl, ivs) * qty - charges_total
ce_eod = sg.leg_pnl(plan.ce, grid, T_exit, ivs) * qty
pe_eod = sg.leg_pnl(plan.pe, grid, T_exit, ivs) * qty

be_eod = sg.crossings(grid, pnl_eod)
be_lo, be_hi = sg.nearest_below(be_eod, spot), sg.nearest_above(be_eod, spot)
both_hi = sg.nearest_above(sg.crossings(grid, ce_eod), spot)
both_lo = sg.nearest_below(sg.crossings(grid, pe_eod), spot)
sl_x = sg.crossings(grid, pnl_sl, -max_loss)
sl_lo, sl_hi = sg.nearest_below(sl_x, spot), sg.nearest_above(sl_x, spot)
credit = plan.net_credit
be_exp_hi = plan.ce.strike + credit
be_exp_lo = plan.pe.strike - credit
target_combined = credit - (target_income + charges_total) / qty  # exit when combined premium falls to this

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
when ="live" if session_live else f"planning for {entry_dt:%a %d %b}, 09:30"
st.caption(
    f"Expiry **{expiry}** ({'expiry day' if expiry_day else f'{(exp_dt.date() - entry_dt.date()).days} day(s) to expiry'}) · "
    f"Quotes as of {quote_time:%d %b %H:%M} · {when} · Data refreshes every minute"
)
if simulated:
    if manual_prices:
        st.warning("NSE did not send the option chain, so strikes are chosen from VIX-based estimates. "
                   "Premiums you typed in the sidebar are used for the target, stops and payoff.",
                   title="Using your broker premiums", icon=":material/edit_note:")
    else:
        st.error("NSE did not send the option chain (it often blocks cloud servers). Premiums below are "
                 "**estimates from India VIX**, not real quotes. Open the sidebar **›** and type the two premiums "
                 f"from your broker app for accurate numbers. Index data: {index_source}.",
                 title="Estimated prices", icon=":material/cloud_off:")
if not session_live:
    st.info("Market is closed. Premiums are projected to the next 09:30 entry from the last quotes, including overnight decay. "
            "Open the app again after 09:20 for live strikes.", icon=":material/schedule:")

reasons = " ".join(sig.reasons)
if sig.verdict == "skip":
    st.error(f"{reasons} Sit out today or trade only the iron-condor version at half size.",
             title="Skip or go very light today", icon=":material/block:")
elif sig.verdict == "caution":
    st.warning(f"{reasons} Trade with wider strikes, fewer lots, or wings.", title="Trade with caution",
               icon=":material/warning:")
else:
    st.success("VIX, gap and global cues are within normal ranges.", title="Conditions suit a strangle today",
               icon=":material/check_circle:")
for w in plan.warnings:
    st.warning(w, icon=":material/info:")

# KPI row
vix_chg = vix - vixd["prev_close"]
bias_lbl = "Bullish" if sig.bias > 0.2 else "Bearish" if sig.bias < -0.2 else "Neutral"
with st.grid(6, min_column_width=150, gap="small"):
    st.metric("Nifty 50", f"{spot:,.1f}", f"{spot - nifty['prev_close']:+.1f}", border=True, height="stretch",
              chart_data=hstats.get("spark"), chart_type="line")
    st.metric("India VIX", f"{vix:.2f}", f"{vix_chg:+.2f}", delta_color="inverse", border=True, height="stretch",
              help="Lower VIX is calmer for sellers, so a fall shows green.")
    st.metric("Put-call ratio", "n/a" if simulated else f"{pcr:.2f}", border=True, height="stretch",
              help="Total put OI ÷ total call OI for the selected expiry.")
    st.metric("GIFT Nifty", f"{gift['last']:,.0f}" if gift else "n/a", f"{gift['pct']:+.2f}%" if gift else None,
              border=True, height="stretch", help="Dec futures on NSE IX. Shows overnight sentiment.")
    st.metric("Expected move today", f"±{sd:,.0f} pts", border=True, height="stretch",
              help="One standard deviation implied by India VIX: spot × VIX ÷ √252. About 2 days in 3 stay inside.")
    st.metric("Market bias", bias_lbl, f"{sig.bias:+.2f}", delta_color="off", border=True, height="stretch",
              help=f"Risk score {sig.risk:.2f}. Bias pushes the threatened side's strike further away.")

# --------------------------------------------------------------------------
# Recommendation cards
# --------------------------------------------------------------------------
st.subheader("Today's strikes")


def leg_card(leg: sg.Leg, k_mult: float, color_word: str):
    dist = abs(leg.strike - spot)
    delta = sg.bs_delta(spot, leg.strike, T_entry, leg.iv, leg.kind)
    pop = sg.prob_otm(spot, leg.strike, T_entry, leg.iv, leg.kind)
    with st.container(border=True):
        name = "call" if leg.kind == "CE" else "put"
        st.markdown(f"**:{color_word}[Sell {leg.strike:,.0f} {leg.kind}]** · {name} side")
        with st.container(horizontal=True):
            st.metric("Premium at entry", f"₹{leg.entry:.1f}", help=f"Last traded ₹{leg.ltp:.1f}, bid {leg.bid:.1f} / ask {leg.ask:.1f}")
            st.metric("Distance", f"{dist:,.0f} pts", help=f"{dist / sd:.2f}× today's expected move (required ≥ {k_mult:.2f}×)")
            st.metric("Delta", f"{abs(delta):.2f}")
            st.metric("Expires worthless", f"{pop:.0%}", help="Probability from the option's own implied volatility.")
        if simulated:
            st.caption(f"IV {leg.iv * 100:.1f}% · open interest not available")
            return
        beyond = (leg.kind == "CE" and leg.strike >= max_ce) or (leg.kind == "PE" and leg.strike <= max_pe)
        wall = max_ce if leg.kind == "CE" else max_pe
        st.caption(f"IV {leg.iv * 100:.1f}% · OI {leg.oi:,.0f} · "
                   + (f"beyond the OI wall at {wall:,.0f} :material/shield:" if beyond else f"OI wall at {wall:,.0f} lies further out"))


c1, c2 = st.columns(2)
with c1:
    leg_card(plan.pe, plan.k_pe, "blue")
with c2:
    leg_card(plan.ce, plan.k_ce, "orange")
if plan.wings:
    st.caption("Protective wings to buy: " + " · ".join(f"**{w.strike:,.0f} {w.kind}** at ₹{w.entry:.1f}" for w in plan.wings)
               + f". They cost ₹{sum(w.entry for w in plan.wings) * qty:,.0f} and cap the loss at expiry.")

# Money summary
with st.grid(5, min_column_width=150, gap="small"):
    st.metric("Lots", f"{lots}", border=True, height="stretch",
              help=f"{qty} units. Auto-sized so the expected day-end profit at an unchanged Nifty reaches {inr(target_income)}.")
    st.metric("Premium collected", inr(credit * qty), border=True, height="stretch",
              help=f"Net ₹{credit:.1f} per unit × {qty} units.")
    st.metric("Expected profit by square-off", inr(expected_eod), border=True, height="stretch",
              help="If Nifty ends the day where it is now, after estimated charges. This is theta decay only.")
    st.metric("Estimated charges", inr(charges_total), border=True, height="stretch",
              help="Brokerage, STT, exchange fees, SEBI fee, stamp duty, GST.")
    st.metric("Max profit at expiry", inr(credit * qty - charges_total), border=True, height="stretch",
              help="Only if held to expiry with Nifty between the two strikes. You square off daily, so you capture part of this.")

# --------------------------------------------------------------------------
# Levels: target / stop-loss / zones
# --------------------------------------------------------------------------
st.subheader("Target, stop loss and safe zones")


def lvl(x):
    return f"{x:,.0f} ({x - spot:+,.0f})" if x is not None else "beyond chart range"


z1, z2 = st.columns(2)
with z1:
    with st.container(border=True, height="stretch"):
        st.markdown("**Nifty-point rules for today**")
        st.table(pd.DataFrame(
            [
                ["Both legs in profit at square-off", f"{lvl(both_lo)} to {lvl(both_hi)}"],
                ["Net profit (one leg's loss covered by the other)", f"{lvl(be_lo)} to {lvl(be_hi)}"],
                ["Adjust (roll the safe leg closer)",
                 f"{lvl(spot + 0.5 * (sl_lo - spot)) if sl_lo else '—'} / {lvl(spot + 0.5 * (sl_hi - spot)) if sl_hi else '—'}"],
                [f"Stop loss (loss ≈ {inr(max_loss)})", f"{lvl(sl_lo)} / {lvl(sl_hi)}"],
                ["Breakeven at expiry", f"{be_exp_lo:,.0f} / {be_exp_hi:,.0f}"],
            ],
            columns=["Rule", "Nifty level (points from now)"],
        ).set_index("Rule"), alt="Nifty levels for profit zones, adjustments and stop loss")
        st.caption("Stop-loss levels assume the move happens within 45 minutes of entry, the worst case. "
                   "Later in the day theta has paid more, so the same level loses less.")
with z2:
    with st.container(border=True, height="stretch"):
        st.markdown("**Exit plan**")
        if target_combined > 0 and expected_eod >= target_income:
            st.markdown(f"- :material/flag: **Target:** buy back both legs when the combined premium falls to "
                        f"**₹{target_combined:.1f}** (from ₹{credit:.1f}). That locks in about {inr(target_income)}.")
        else:
            st.markdown(f"- :material/flag: **Target:** theta alone gives about {inr(expected_eod)} by "
                        f"{exit_time:%H:%M}. Hold to the time exit unless a stop is hit.")
        st.markdown(f"- :material/schedule: **Time exit:** square off everything at **{exit_time:%H:%M}**.")
        st.markdown(f"- :material/trending_up: **Upside stop:** Nifty at **{lvl(sl_hi)}**.")
        st.markdown(f"- :material/trending_down: **Downside stop:** Nifty at **{lvl(sl_lo)}**.")
        st.markdown(f"- :material/shield: **Per-leg backup stop:** exit a leg if its premium doubles "
                    f"(CE ₹{plan.ce.entry * 2:.0f}, PE ₹{plan.pe.entry * 2:.0f}).")
        up = sg.suggest_roll(df, plan, spot + 0.5 * (sl_hi - spot), T_mid, up=True) if sl_hi else None
        dn = sg.suggest_roll(df, plan, spot + 0.5 * (sl_lo - spot), T_mid, up=False) if sl_lo else None
        for r in (up, dn):
            if r:
                st.markdown(f"- :material/swap_horiz: If Nifty reaches **{r['nifty']:,.0f}**, the {r['tested']} is worth about "
                            f"₹{r['tested_value']:.0f}. Roll the {r['kind']} from {r['old']:,.0f} to **{r['new']:,.0f}** "
                            f"(≈ ₹{r['new_value']:.0f}) to rebalance.")

# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
marks = [
    {"x": spot, "label": f"Spot {spot:,.0f}", "kind": "Spot"},
    {"x": plan.ce.strike, "label": f"Sell {plan.ce.strike:,.0f} CE", "kind": "Call"},
    {"x": plan.pe.strike, "label": f"Sell {plan.pe.strike:,.0f} PE", "kind": "Put"},
] + [{"x": w.strike, "label": f"Buy {w.strike:,.0f} {w.kind}", "kind": "Call" if w.kind == "CE" else "Put"} for w in plan.wings]
marks_df = pd.DataFrame(marks)
mark_color = alt.Color("kind:N", scale=alt.Scale(domain=["Call", "Put", "Spot"], range=[CALL_C, PUT_C, INK]), legend=None)
xscale = alt.Scale(domain=[float(grid[0]), float(grid[-1])], nice=False)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**Strike map**: open interest, expected range and your strikes")
        sub = df[(df["strike"] >= grid[0]) & (df["strike"] <= grid[-1])]
        oi = pd.concat([
            pd.DataFrame({"strike": sub["strike"], "OI": sub["ce_oi"], "type": "Call", "premium": sub["ce_entry"]}),
            pd.DataFrame({"strike": sub["strike"], "OI": -sub["pe_oi"], "type": "Put", "premium": sub["pe_entry"]}),
        ])
        oi["OI (contracts)"] = oi["OI"].abs()
        band = pd.DataFrame([{"x0": spot - 2 * sd, "x1": spot + 2 * sd, "b": "±2σ"},
                             {"x0": spot - sd, "x1": spot + sd, "b": "±1σ"}])
        base_x = alt.X("strike:Q", title="Strike", scale=xscale, axis=alt.Axis(format=",d"))
        bands = alt.Chart(band).mark_rect(opacity=0.08, color=INK).encode(x=alt.X("x0:Q", scale=xscale), x2="x1:Q")
        bars = alt.Chart(oi).mark_bar(size=6, cornerRadiusEnd=2).encode(
            x=base_x,
            y=alt.Y("OI:Q", title="Open interest (calls up, puts down)", axis=alt.Axis(format="~s")),
            color=alt.Color("type:N", scale=alt.Scale(domain=["Call", "Put"], range=[CALL_C, PUT_C]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("strike:Q", format=",d"), "type:N", alt.Tooltip("OI (contracts):Q", format=","),
                     alt.Tooltip("premium:Q", title="Premium at entry (₹)", format=".1f")],
        )
        rules = alt.Chart(marks_df).mark_rule(strokeWidth=2, strokeDash=[5, 3]).encode(x=alt.X("x:Q", scale=xscale), color=mark_color)
        labels = alt.Chart(marks_df).mark_text(angle=270, align="left", dx=6, dy=-4, fontSize=11, color=MUTED).encode(
            x=alt.X("x:Q", scale=xscale), y=alt.value(6), text="label:N")
        st.altair_chart((bands + bars + rules + labels).properties(height=360),
                        alt=f"Open interest by strike with sold strikes {plan.pe.strike:.0f} PE and {plan.ce.strike:.0f} CE outside the 1-sigma band")
        st.caption("Shaded bands: ±1σ and ±2σ expected move for today. "
                   + ("Open interest not available (NSE did not respond)." if simulated
                      else f"Heaviest call OI {max_ce:,.0f}, heaviest put OI {max_pe:,.0f}."))

with right:
    with st.container(border=True):
        st.markdown(f"**Payoff** for {lots} lots, after charges")
        pay = pd.DataFrame({"nifty": grid, "At square-off": pnl_eod, "At expiry": pnl_exp})
        long = pay.melt("nifty", var_name="when", value_name="pnl")
        fill = pd.DataFrame({"nifty": grid, "profit": np.maximum(pnl_eod, 0), "loss": np.minimum(pnl_eod, 0)})
        px = alt.X("nifty:Q", title="Nifty level", scale=xscale, axis=alt.Axis(format=",d"))
        area_p = alt.Chart(fill).mark_area(color=GOOD, opacity=0.18).encode(x=px, y=alt.Y("profit:Q"))
        area_l = alt.Chart(fill).mark_area(color=BAD, opacity=0.18).encode(x=px, y=alt.Y("loss:Q"))
        lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=px, y=alt.Y("pnl:Q", title="P&L (₹)", axis=alt.Axis(format=",.0f")),
            color=alt.Color("when:N", scale=alt.Scale(range=[INK, "#9c9c9c"]), legend=alt.Legend(title=None, orient="top")),
            strokeDash=alt.StrokeDash("when:N", scale=alt.Scale(range=[[1, 0], [6, 4]]), legend=None),
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GRID).encode(y="y:Q")
        lvls = [{"x": spot, "label": "Spot", "kind": "Spot"}]
        lvls += [{"x": v, "label": "Stop", "kind": "Stop"} for v in (sl_lo, sl_hi) if v]
        lvls += [{"x": v, "label": "Breakeven today", "kind": "BE"} for v in (be_lo, be_hi) if v]
        lv = pd.DataFrame(lvls)
        lv_color = alt.Color("kind:N", scale=alt.Scale(domain=["Spot", "Stop", "BE"], range=[INK, BAD, MUTED]), legend=None)
        lv_rules = alt.Chart(lv).mark_rule(strokeWidth=1.5, strokeDash=[3, 3]).encode(x=alt.X("x:Q", scale=xscale), color=lv_color)
        lv_text = alt.Chart(lv).mark_text(angle=270, align="right", dx=-6, dy=-4, fontSize=11, color=MUTED).encode(
            x=alt.X("x:Q", scale=xscale), y=alt.value(354), text="label:N")
        hover = alt.selection_point(fields=["nifty"], nearest=True, on="pointerover", empty=False)
        pts = alt.Chart(pay).mark_rule(color=MUTED).encode(
            x=px, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("nifty:Q", title="Nifty", format=",.0f"),
                     alt.Tooltip("At square-off:Q", format=",.0f"),
                     alt.Tooltip("At expiry:Q", format=",.0f")],
        ).add_params(hover)
        st.altair_chart((area_p + area_l + zero + lines + lv_rules + lv_text + pts).properties(height=360),
                        alt=f"Strangle P&L: profit between {be_lo or 0:,.0f} and {be_hi or 0:,.0f} at square-off")
        st.caption("Green: profit at square-off. Red: loss. Dashed grey: P&L if held to expiry.")

# --------------------------------------------------------------------------
# Move table
# --------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**What each Nifty move does to you at square-off**: one leg loses, the other gains")
    step = 50 if sd < 300 else 100
    moves = np.arange(-8, 9) * step
    S = spot + moves
    tbl = pd.DataFrame({
        "Nifty move": moves,
        "Nifty level": S,
        f"{plan.pe.strike:.0f} PE P&L": sg.leg_pnl(plan.pe, S, T_exit, ivs) * qty,
        f"{plan.ce.strike:.0f} CE P&L": sg.leg_pnl(plan.ce, S, T_exit, ivs) * qty,
        "Net at square-off": sg.plan_pnl(plan, S, T_exit, ivs) * qty - charges_total,
        "Net if move happens in 45 min": sg.plan_pnl(plan, S, T_sl, ivs) * qty - charges_total,
    })
    money = [c for c in tbl.columns if "P&L" in c or "Net" in c]
    styled = tbl.style.format({c: "₹{:,.0f}" for c in money} | {"Nifty move": "{:+,.0f}", "Nifty level": "{:,.0f}"}).map(
        lambda v: f"color: {GOOD}" if v > 0 else f"color: {BAD}" if v < 0 else "", subset=money)
    st.dataframe(styled, hide_index=True, alt="P&L per leg and net for Nifty moves at square-off")

# --------------------------------------------------------------------------
# Why these strikes / global cues / expiry comparison
# --------------------------------------------------------------------------
w1, w2 = st.columns([3, 2])
with w1:
    with st.container(border=True, height="stretch"):
        st.markdown("**Why these strikes**")
        st.caption(f"Safety distance: put ≥ {plan.k_pe:.2f}σ ({plan.k_pe * sd:,.0f} pts), "
                   f"call ≥ {plan.k_ce:.2f}σ ({plan.k_ce * sd:,.0f} pts). Base 1σ, widened by risk score "
                   f"{sig.risk:.2f}, and shifted by bias {sig.bias:+.2f} away from the side the market leans toward.")
        st.dataframe(pd.DataFrame(sig.rows), hide_index=True, alt="Signals behind today's strike selection",
                     column_config={"Effect": st.column_config.TextColumn(width="large")})
with w2:
    with st.container(border=True, height="stretch"):
        st.markdown("**Global cues**")
        if glob:
            with st.grid(2, min_column_width=130, gap="small"):
                for name, v in glob.items():
                    fmt = f"{v['last']:,.2f}" if v["last"] < 1000 else f"{v['last']:,.0f}"
                    st.metric(name, fmt, f"{v['pct']:+.2f}%", help=f"Last close {v['date']}",
                              delta_color="off" if name in ("Brent crude", "USD/INR") else "normal")
        else:
            st.caption("Global data unavailable.")

exp_box = st.expander("Compare expiries", icon=":material/compare_arrows:", on_change="rerun", key="cmp_exp")
if exp_box.open:
    with exp_box:
        rows = []
        for e in expiries[:3]:
            res, err = (chain_res, None) if e == expiry and chain_res else safe(load_chain, e)
            if not res:
                continue
            ch, und, qt = res
            d2 = sg.prepare_chain(ch, spot, qt, entry_dt, e, vix / 100)
            p2 = sg.select_strikes(d2, spot, vix, sig, target_prem, e)
            ex2 = min(exit_dt, sg.expiry_datetime(e))
            T2 = sg.years_between(ex2, sg.expiry_datetime(e))
            ev2 = {i: float(leg.value(spot, T2)) for i, leg in enumerate(p2.legs)}
            net2 = float(sg.plan_pnl(p2, spot, T2)) * lot_size - sg.charges_for(p2, ev2, lot_size, stt, brokerage)
            rows.append({"Expiry": e, "Put": f"{p2.pe.strike:,.0f} @ ₹{p2.pe.entry:.1f}",
                         "Call": f"{p2.ce.strike:,.0f} @ ₹{p2.ce.entry:.1f}",
                         "Width (pts)": p2.ce.strike - p2.pe.strike,
                         "Day profit per lot": net2,
                         "Lots for target": math.ceil(target_income / net2) if net2 > 0 else None})
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Strike plans for the next three expiries",
                     column_config={"Day profit per lot": st.column_config.NumberColumn(format="₹%.0f")})
        st.caption("Further expiries let strikes sit wider for the same premium but decay more slowly, so you need more lots.")

with st.expander("How to use this and how to improve the strategy", icon=":material/lightbulb:"):
    st.markdown(f"""
**Daily routine**
1. Open the app at 09:20 to 09:25 and let the first 15 minutes of volatility pass. Enter around 09:30 to 09:45.
2. If the banner says *skip*, do not trade. Missing a calm day costs you {inr(target_income)}. A trend day against a naked strangle can cost five times that.
3. Sell both legs with limit orders near the mid price, then place stop orders straight away.
4. Exit on the first of: target premium, stop level, or {exit_time:%H:%M}.

**Why stops are in Nifty points but the target is in premium.** A strangle earns from time decay, not from Nifty moving.
So the profit target is a fall in combined premium, while the danger is a Nifty move. The table above shows the trade-off:
inside the *net profit* zone one leg's loss is covered by the other leg's gain.

**Improvements I recommend**
- **Buy wings (iron condor).** Turn on *Buy protective wings*. Wings 200 to 300 points out cost ₹2 to ₹6 per unit. They cap a gap or crash loss
  and cut SEBI margin by roughly 60 to 70%. The same capital then runs more lots for the same risk.
- **Use 1 to 2 days-to-expiry contracts, not 0-DTE, for the ₹50 target.** On expiry day, ₹50 premiums sit near the money, where gamma is extreme.
  Run expiry day at half size or skip it.
- **Size by risk, not by income target.** If the lots needed for {inr(target_income)} put the stop-loss rupee amount above what you
  can lose comfortably, lower the target. Plan for a 3–5 day losing streak.
- **Re-centre instead of only stopping.** When Nifty reaches the *adjust* level, roll the untested leg closer (the app suggests the strike).
  This collects more premium and rebalances delta. Never roll the losing leg further out to "average" it.
- **Avoid event days** (RBI, Budget, Fed, US CPI, election results) and days when India VIX rises more than 6–8% before entry.
- **Keep a journal.** Save each plan below and record the actual P&L. After 30 to 40 trades, check whether your real win rate and
  average loss justify the target.

**Honest numbers.** SEBI's studies of FY22–FY24 found about 9 in 10 individual F&O traders lost money.
Short strangles win often and small, then lose rarely and big. Over a year the result depends almost entirely on how you handle the big-loss days.
This app gives probabilities and estimates, not guarantees. The Black-Scholes model ignores holidays and sudden jumps.
""")

# --------------------------------------------------------------------------
# Journal
# --------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    if st.button("Save today's plan to journal", icon=":material/save:"):
        rec = pd.DataFrame([{
            "saved_at": now.strftime("%Y-%m-%d %H:%M"), "expiry": expiry, "spot": round(spot, 1), "vix": vix,
            "pcr": round(pcr, 2), "bias": round(sig.bias, 2), "risk": round(sig.risk, 2), "verdict": sig.verdict,
            "pe_strike": plan.pe.strike, "pe_entry": round(plan.pe.entry, 1), "ce_strike": plan.ce.strike,
            "ce_entry": round(plan.ce.entry, 1), "lots": lots, "sl_low": round(sl_lo or 0), "sl_high": round(sl_hi or 0),
            "expected_eod": round(expected_eod), "actual_pnl": "",
        }])
        rec.to_csv(JOURNAL, mode="a", header=not JOURNAL.exists(), index=False)
        st.toast("Saved to journal.csv", icon=":material/check:")
    if JOURNAL.exists():
        st.download_button("Download journal", JOURNAL.read_bytes(), "journal.csv", "text/csv", icon=":material/download:")
st.caption("For education and planning only, not investment advice. Verify every price in your broker terminal before placing orders.")

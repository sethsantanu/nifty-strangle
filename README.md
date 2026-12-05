# Nifty strangle planner

Morning planner for an intraday Nifty short strangle. It reads the live NSE option chain, India VIX, GIFT Nifty,
Nifty history and global indices. From these it suggests the call and put strikes to sell, the lot count for a daily
income target, Nifty-point stop-loss and adjustment levels, and the payoff.

## Run

```
run_app.bat            (or: python -m streamlit run app.py)
```

It opens at http://localhost:8501. Tap **Refresh** at the top for the latest prices.

To start it on the PC automatically at 09:25 every weekday, run this once in PowerShell:

```
powershell -ExecutionPolicy Bypass -File .\schedule_morning.ps1
```

## On your phone (laptop can be off)

The app is hosted on Streamlit Community Cloud from the private GitHub repo `sethsantanu/nifty-strangle`.
Open its link in Chrome on Android and use menu ⋮ → **Add to Home screen**. Every push to `main` redeploys it.

NSE often blocks cloud servers. If it does, the app still works:
- Nifty and India VIX come from Yahoo Finance.
- Expiries are taken as the next Tuesdays.
- Strikes are chosen from VIX-based estimates (a red *Estimated prices* banner shows).

In that case, open the sidebar **›** and type the two premiums from your broker app. The target, stops and payoff then
use real prices. Journal entries saved on the cloud are lost when the app restarts, so use **Download journal**.

## Files

- `app.py`: Streamlit screen
- `strategy.py`: Black-Scholes pricing, signal scoring, strike selection, stop-loss and adjustment maths
- `nse_data.py`: NSE and Yahoo Finance data fetchers
- `journal.csv`: created when you save a plan. Fill in `actual_pnl` yourself. Not uploaded to GitHub.

## How strikes are chosen

1. Expected one-day move σ = spot × VIX ÷ √252.
2. Risk score from VIX level and change, realised vs implied volatility, gap size, US move, expiry day and event day.
   A higher score widens the required distance (base 1σ, up to about 2.2σ).
3. Bias score from PCR, GIFT Nifty or today's move, the previous session, the last 5 sessions and global markets.
   The side the market leans toward gets pushed further out.
4. On each side, the farthest liquid strike beyond the required distance that still pays the target premium.
   If none pays it, the nearest safe strike, with a warning.

The app is for planning only. Verify prices in your broker terminal. The time model ignores exchange holidays.

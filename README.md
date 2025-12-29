# Coinbase UpScore Dashboard (Streamlit + Render)

A deployable dashboard that:
- Builds a **Coinbase spot USD universe** (~top 150 by 24h volume)
- Computes a **0–100 Up Score** (4h-oriented) from a blended set of technical features
- Optionally logs scores/features to **Postgres** (recommended if you want persistence)
- Provides:
  - Watchlist table (ranked)
  - Coin detail page (candles + indicators + score history)

> V1 is a **score**, not a calibrated probability. Persisting snapshots is what enables later calibration.

---

## 1) What you need

- A **GitHub** account
- A **Render** account
- (Optional) Local Python 3.11+ to run it on your laptop

---

## 2) Deploy on Render

### Cheapest (no database)
This works on a single web service and costs less. You lose long-term history on restarts/redeploys.

Steps:
1) Create a **new GitHub repository** (private is best).
2) Upload this project to that repo (see **“Upload to GitHub”** below).
3) In Render: **New + → Web Service**, connect the repo.
4) Set the Start Command to: `bash start.sh`
5) (Recommended) Add env var `APP_PASSWORD`.

### With persistence (Postgres)
If you want score history that survives restarts, create a Render Postgres database and set `DATABASE_URL`.

Steps:
1) Create Render **Postgres** (same region as your web service).
2) In the web service → Environment, add:
   - `DATABASE_URL` (use the Internal Database URL from the Postgres “Connect” panel)
3) Deploy.

---

## 3) Upload to GitHub (no coding required)

Easiest:
1) Download the zip from ChatGPT
2) On GitHub: **New repository** → Create
3) Click **Add file** → **Upload files**
4) Drag the unzipped folder contents into GitHub (make sure `render.yaml` is at repo root)
5) Commit

---

## 4) Environment variables

### Optional
- `DATABASE_URL` (Postgres connection string)
  - If unset, the app runs in **in-memory mode** (cheapest) and history does not survive redeploys.
- `SQLITE_PATH` (SQLite file path)
  - Only useful if your host provides a **persistent disk**. Example: `/var/data/app.sqlite`.

### Recommended
- `APP_PASSWORD`  
  If set, the app requires a password to view.

### Optional tuning
- `UNIVERSE_SIZE` (default `150`)
- `MIN_QUOTE_VOL_USD` (default `1000000`)  # used for liquidity penalty/filter
- `EXCLUDE_BASES` (comma-separated; default includes common stables)
- `CANDLE_GRANULARITY_SECONDS` (default `300` = 5m)
- `CANDLE_LOOKBACK_BARS` (default `300`)  # enables ~24h horizon

---

## 5) Run locally

```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# Mac/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Optional: create a local Postgres (or point `DATABASE_URL` to any Postgres) if you want persistence.

---

## 6) Notes & limits

- Historic candles can be incomplete and shouldn’t be polled excessively.
  This app stores the latest snapshot in memory (or Postgres if enabled) and only recomputes when you press **Refresh now** or enable auto-refresh.
- “Top by volume” is computed using Coinbase Exchange API market-data endpoints.

---

## 7) File map

- `app.py` Streamlit UI
- `src/coinbase.py` Coinbase Exchange API client
- `src/indicators.py` indicator calculations
- `src/scoring.py` score construction + driver hints
- `src/db.py` Storage (in-memory by default; Postgres if DATABASE_URL is set)
- `render.yaml` Render Blueprint (web service only)
- `start.sh` Render start command


---

## What’s new in v1.3

- **Multi-horizon scores**: 1h / 4h (primary) / 24h (requires lookback ~300 on 5m bars).
- **Volatility regime + liquidity tiers**: HOT regimes and low-liquidity tiers are penalised/suppressed.
- **Health page**: request + retry counters, 429 hits, cache hit/miss stats, timing.


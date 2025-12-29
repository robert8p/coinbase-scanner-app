from __future__ import annotations

import os
import time
from datetime import datetime, timezone
import typing as t
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.coinbase import CoinbaseClient
from src import db
from src.scoring import build_scores, ScoreResult


# ----------------------------
# Config (env)
# ----------------------------
UNIVERSE_SIZE = int(os.getenv("UNIVERSE_SIZE", "150"))
MIN_QUOTE_VOL_USD = float(os.getenv("MIN_QUOTE_VOL_USD", "1000000"))  # $1m
CANDLE_GRANULARITY_SECONDS = int(os.getenv("CANDLE_GRANULARITY_SECONDS", "300"))  # 5m
CANDLE_LOOKBACK_BARS = int(os.getenv("CANDLE_LOOKBACK_BARS", "300"))  # ~25h on 5m bars

REFRESH_SECONDS = int(os.getenv("REFRESH_SECONDS", "60"))
_UNIVERSE_REFRESH_ENV = os.getenv("UNIVERSE_REFRESH_SECONDS", "").strip()
_UNIVERSE_STALE_MIN_ENV = os.getenv("UNIVERSE_STALE_MINUTES", "").strip()  # backwards-compatible
if _UNIVERSE_REFRESH_ENV:
    UNIVERSE_REFRESH_SECONDS = int(_UNIVERSE_REFRESH_ENV)
elif _UNIVERSE_STALE_MIN_ENV:
    UNIVERSE_REFRESH_SECONDS = int(_UNIVERSE_STALE_MIN_ENV) * 60
else:
    UNIVERSE_REFRESH_SECONDS = 900  # 15m

MAX_WORKERS = int(os.getenv("MAX_WORKERS", "6"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "30"))

APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()

EXCLUDE_BASES = os.getenv("EXCLUDE_BASES", "USDT,USDC,DAI,TUSD,BUSD,PAX,GUSD").strip()
EXCLUDE_SET = {x.strip().upper() for x in EXCLUDE_BASES.split(",") if x.strip()}


# ----------------------------
# Lightweight in-process cache (thread-safe)
# ----------------------------
_CACHE: dict[tuple[t.Any, ...], tuple[float, t.Any]] = {}
_CACHE_LOCK = Lock()
_CACHE_METRICS = {"hits": 0, "misses": 0, "stale_fallbacks": 0}


def _cache_get(key: tuple[t.Any, ...], ttl_s: float, fetch: t.Callable[[], t.Any]) -> t.Any:
    now = time.time()
    with _CACHE_LOCK:
        if key in _CACHE:
            exp, val = _CACHE[key]
            if exp > now:
                _CACHE_METRICS["hits"] += 1
                return val

    _CACHE_METRICS["misses"] += 1
    try:
        val = fetch()
        with _CACHE_LOCK:
            _CACHE[key] = (now + ttl_s, val)
        return val
    except Exception:
        # Best-effort: if we have a stale value, return it.
        with _CACHE_LOCK:
            if key in _CACHE:
                _CACHE_METRICS["stale_fallbacks"] += 1
                return _CACHE[key][1]
        raise


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _fmt_money(x: float | None) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if x >= 1e9:
        return f"${x/1e9:.2f}B"
    if x >= 1e6:
        return f"${x/1e6:.2f}M"
    if x >= 1e3:
        return f"${x/1e3:.0f}K"
    return f"${x:.0f}"


def require_password() -> None:
    if not APP_PASSWORD:
        return
    if st.session_state.get("auth_ok"):
        return

    st.sidebar.markdown("### 🔒 Login")
    pw = st.sidebar.text_input("Password", type="password")
    if pw and pw == APP_PASSWORD:
        st.session_state["auth_ok"] = True
        st.rerun()
    elif pw:
        st.sidebar.error("Wrong password.")


def get_client() -> CoinbaseClient:
    # persist client for metrics
    if "cb_client" not in st.session_state:
        st.session_state["cb_client"] = CoinbaseClient()
    return t.cast(CoinbaseClient, st.session_state["cb_client"])


# ----------------------------
# Coinbase fetchers (cached)
# ----------------------------
def get_volume_summary(client: CoinbaseClient) -> t.Any:
    return _cache_get(
        ("volume_summary",),
        ttl_s=300,
        fetch=lambda: client.get_volume_summary(),
    )


def get_product_stats(client: CoinbaseClient, product_id: str) -> dict[str, t.Any]:
    return _cache_get(
        ("product_stats", product_id),
        ttl_s=300,
        fetch=lambda: client.get_product_stats(product_id),
    )


def fetch_candles_df(client: CoinbaseClient, product_id: str) -> pd.DataFrame | None:
    # candles update only once per bar; cache ~bar size (or refresh), whichever is larger
    ttl = max(float(CANDLE_GRANULARITY_SECONDS), float(REFRESH_SECONDS))
    key = ("candles", product_id, CANDLE_GRANULARITY_SECONDS, CANDLE_LOOKBACK_BARS)
    raw = _cache_get(
        key,
        ttl_s=ttl,
        fetch=lambda: (
            client.get_product_candles(
                product_id=product_id,
                granularity_seconds=CANDLE_GRANULARITY_SECONDS,
                lookback_bars=CANDLE_LOOKBACK_BARS,
            )
            if hasattr(client, "get_product_candles")
            else client.get_candles(
                product_id=product_id,
                granularity_seconds=CANDLE_GRANULARITY_SECONDS,
                lookback_bars=CANDLE_LOOKBACK_BARS,
            )
        ),
    )
    if not raw:
        return None
    df = pd.DataFrame(raw)
    # expected columns: time, low, high, open, close, volume (sometimes)
    if "time" not in df.columns:
        return None
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").set_index("time")
    return df


# ----------------------------
# Universe + snapshot
# ----------------------------
def build_universe(client: CoinbaseClient, universe_size: int, min_quote_vol_usd: float) -> list[dict[str, t.Any]]:
    """Build ~top USD spot products by estimated 24h quote volume (USD)."""
    vols = get_volume_summary(client)

    # Filter to USD quote, spot market, non-stable bases
    candidates = [
        v for v in vols
        if str(v.quote_currency).upper() == "USD"
        and ("spot" in [m.lower() for m in (v.market_types or [])])
        and v.spot_volume_24h is not None
        and str(v.base_currency).upper() not in EXCLUDE_SET
    ]

    # Take a pool to compute USD quote volume accurately (requires last price)
    candidates.sort(key=lambda x: float(x.spot_volume_24h or 0.0), reverse=True)
    pool = candidates[: max(universe_size * 2, 200)]

    rows: list[dict[str, t.Any]] = []
    progress = st.progress(0, text="Building universe from Coinbase…")
    for i, p in enumerate(pool, start=1):
        try:
            stats = get_product_stats(client, p.product_id)
            last = float(stats.get("last"))
            vol_base = float(stats.get("volume"))
            qv = vol_base * last
            rows.append({
                "product_id": p.product_id,
                "base_currency": p.base_currency,
                "quote_currency": p.quote_currency,
                "display_name": p.display_name,
                "quote_volume_usd_24h": qv,
                "last_price": last,
                "updated_at": _now_utc(),
            })
        except Exception:
            continue

        if i % 10 == 0:
            progress.progress(min(i / len(pool), 1.0), text=f"Building universe… {i}/{len(pool)}")
    progress.progress(1.0, text="Universe built.")
    progress.empty()

    rows.sort(key=lambda r: r.get("quote_volume_usd_24h") or 0.0, reverse=True)

    # Keep a small tail (0.05× min) so the UI can still show something if universe is tiny
    filtered = [r for r in rows if (r.get("quote_volume_usd_24h") or 0.0) >= (min_quote_vol_usd * 0.05)]
    return filtered[:universe_size]


def compute_and_log_snapshot(
    client: CoinbaseClient,
    universe: list[dict[str, t.Any]],
    min_quote_vol_usd: float,
) -> list[ScoreResult]:
    t0 = time.perf_counter()

    qv_map: dict[str, float | None] = {r["product_id"]: r.get("quote_volume_usd_24h") for r in universe}
    product_ids = [r["product_id"] for r in universe]

    candle_map: dict[str, pd.DataFrame] = {}

    progress = st.progress(0, text="Fetching candles…")
    total = len(product_ids)
    done = 0

    def _fetch_one(pid: str) -> tuple[str, pd.DataFrame | None]:
        try:
            df = fetch_candles_df(client, pid)
            return pid, df
        except Exception:
            return pid, None

    # Batch + limited concurrency
    for batch_start in range(0, total, BATCH_SIZE):
        batch = product_ids[batch_start: batch_start + BATCH_SIZE]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(_fetch_one, pid) for pid in batch]
            for fut in as_completed(futures):
                pid, df = fut.result()
                if df is not None and not df.empty:
                    candle_map[pid] = df
                done += 1
                if done % 5 == 0 or done == total:
                    progress.progress(min(done / total, 1.0), text=f"Fetching candles… {done}/{total}")

    progress.progress(1.0, text="Scoring…")
    results = build_scores(
        candle_map=candle_map,
        quote_volume_usd_24h=qv_map,
        min_quote_vol_usd=min_quote_vol_usd,
    )
    progress.empty()

    ts = _now_utc()
    db.insert_observations(ts, [
        {
            "product_id": r.product_id,
            "price": r.price,
            "score": r.score,
            "raw": r.raw,
            "quote_volume_usd_24h": r.quote_volume_usd_24h,
            # store rich info in features for history/debug
            "features": r.features,
            "drivers": r.drivers,
            "flags": r.flags,
        }
        for r in results
    ])

    # health
    st.session_state["last_snapshot_at"] = ts
    st.session_state["last_snapshot_s"] = float(time.perf_counter() - t0)

    return results


def _candles_chart(df: pd.DataFrame, title: str) -> None:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        name="Price",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (UTC)",
        yaxis_title="Price",
        height=500,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def _line_chart(history: list[dict[str, t.Any]], y: str, title: str) -> None:
    if not history:
        st.info("No history yet.")
        return
    x = [r["ts"] for r in history]
    yv = [r[y] for r in history]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=yv, mode="lines"))
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ----------------------------
# App start
# ----------------------------
st.set_page_config(page_title="UpScore", layout="wide")
db.init_db()
require_password()

client = get_client()

st.sidebar.title("📈 UpScore")
page = st.sidebar.radio("Page", ["Watchlist", "Coin detail", "Health", "Settings"], index=0)

# Auto-refresh (browser reload)
auto_refresh = st.sidebar.toggle(f"Auto-refresh ({REFRESH_SECONDS}s)", value=True)
if auto_refresh:
    st.sidebar.caption("Turn off if you interact heavily with filters.")
    st.components.v1.html(
        f"""
        <script>
        setTimeout(function() {{
            window.location.reload();
        }}, {REFRESH_SECONDS * 1000});
        </script>
        """,
        height=0,
    )

# Universe controls
st.sidebar.markdown("### Universe")
universe_size = st.sidebar.slider("Coins", min_value=25, max_value=250, value=int(UNIVERSE_SIZE), step=25)
min_qv = st.sidebar.number_input("Min quote vol (USD, 24h)", min_value=0.0, value=float(MIN_QUOTE_VOL_USD), step=100000.0, format="%.0f")
force_rebuild_universe = st.sidebar.button("Rebuild universe now")

# Snapshot controls
st.sidebar.markdown("### Snapshot")
refresh_now = st.sidebar.button("Compute snapshot now")

# Build/refresh universe
universe_stale_min = max(1, int(UNIVERSE_REFRESH_SECONDS / 60))
if force_rebuild_universe or db.universe_is_stale(max_age_minutes=universe_stale_min):
    with st.spinner("Updating universe…"):
        uni = build_universe(client, universe_size=universe_size, min_quote_vol_usd=min_qv)
        db.upsert_universe(uni)
        st.session_state["last_universe_at"] = _now_utc()

universe = db.get_universe()
# strict filter
universe = [
    u for u in universe
    if str(u.get("quote_currency", "")).upper() == "USD"
    and str(u.get("base_currency", "")).upper() not in EXCLUDE_SET
]
universe = universe[:universe_size]

# Ensure we have at least one snapshot
snapshot_rows = db.get_latest_snapshot(limit=universe_size)

last_ts = None
if snapshot_rows:
    try:
        last_ts = snapshot_rows[0].get("ts")
    except Exception:
        last_ts = None

snapshot_age_s = None
if last_ts:
    try:
        snapshot_age_s = (_now_utc() - last_ts).total_seconds()
    except Exception:
        snapshot_age_s = None

should_compute = refresh_now or (not snapshot_rows) or (snapshot_age_s is not None and snapshot_age_s >= REFRESH_SECONDS)

# Compute snapshot (cached candles means this usually doesn't hit the API every refresh)
if should_compute and page in ("Watchlist", "Health", "Coin detail"):
    with st.spinner("Computing latest snapshot…"):
        try:
            compute_and_log_snapshot(client, universe, min_quote_vol_usd=min_qv)
            snapshot_rows = db.get_latest_snapshot(limit=universe_size)
        except Exception as e:
            st.warning(f"Snapshot compute failed; showing last available snapshot. ({e})")

# ----------------------------
# Watchlist
# ----------------------------
if page == "Watchlist":
    st.title("Watchlist")
    st.caption("UpScore is a heuristic 0–100 score (multi-horizon trend/flow minus risk/liquidity penalties). It is not a calibrated probability.")

    # Filters
    st.subheader("Filters")
    c1, c2, c3, c4 = st.columns(4)
    min_score = c1.slider("Min 4h score", 0, 100, 60, 5)
    require_alignment = c2.checkbox("Require 1h + 4h alignment", value=False)
    hide_hot = c3.checkbox("Hide HOT regime", value=False)
    tier_filter = c4.multiselect("Liquidity tiers", ["T1", "T2", "T3", "T4"], default=["T1", "T2", "T3", "T4"])

    table=[]
    for r in snapshot_rows:
        pid = r.get("product_id")
        feats = r.get("features") or {}
        s1 = feats.get("_score_1h")
        s4 = r.get("score")
        s24 = feats.get("_score_24h")
        flags = r.get("flags") or []
        tier = "?"
        reg = "?"
        for f in flags:
            if isinstance(f, str) and f.startswith("LIQ_T"):
                tier = f.replace("LIQ_", "")
            if isinstance(f, str) and f.startswith("REG_"):
                reg = f.replace("REG_", "")
        if tier not in tier_filter:
            continue
        if hide_hot and reg == "HOT":
            continue
        if s4 is None or float(s4) < min_score:
            continue
        if require_alignment and (s1 is None or float(s1) < min_score):
            continue

        qv = r.get("quote_volume_usd_24h")
        drivers = " • ".join((r.get("drivers") or [])[:4])

        table.append({
            "Product": r.get("display_name") or pid,
            "Symbol": pid,
            "Price": float(r.get("price") or 0.0),
            "Score 1h": (round(float(s1), 1) if s1 is not None and not np.isnan(float(s1)) else np.nan),
            "Score 4h": round(float(s4), 1) if s4 is not None else np.nan,
            "Score 24h": (round(float(s24), 1) if s24 is not None and not np.isnan(float(s24)) else np.nan),
            "Regime": reg,
            "Tier": tier,
            "24h Vol": qv,
            "Flags": ", ".join([f for f in flags if isinstance(f, str) and not (f.startswith("LIQ_") or f.startswith("REG_"))]),
            "Top drivers": drivers,
            "Last update (UTC)": r.get("ts"),
        })

    df = pd.DataFrame(table)
    if not df.empty:
        df["24h Vol"] = df["24h Vol"].apply(_fmt_money)

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Notes")
    st.write(
        "**Caching + staggering**: candles are cached roughly per bar (5m), so refreshing every 60s doesn’t spam the API.\n"
        "**Regime + tiers**: HOT regime and low-liquidity tiers are penalised/suppressed to reduce false positives.\n"
        "To turn this into a *probability*, you must log forward returns and calibrate."
    )


# ----------------------------
# Coin detail
# ----------------------------
if page == "Coin detail":
    st.title("Coin detail")
    options = [u.get("product_id") for u in universe if u.get("product_id")]
    if not options:
        st.info("Universe is empty.")
    else:
        default_pid = options[0]
        pid = st.selectbox("Product", options, index=0)
        st.subheader(pid)

        # Latest snapshot row for this pid
        row = next((r for r in snapshot_rows if r.get("product_id") == pid), None)
        if row:
            feats = row.get("features") or {}
            st.metric("Score (4h)", f"{float(row.get('score') or 0.0):.1f}")
            st.write(f"Regime: **{next((f.replace('REG_','') for f in (row.get('flags') or []) if str(f).startswith('REG_')), 'NA')}**")
            st.write(f"Tier: **{next((f.replace('LIQ_','') for f in (row.get('flags') or []) if str(f).startswith('LIQ_')), 'NA')}**")
            st.caption("Top drivers: " + " • ".join((row.get("drivers") or [])[:4]))

            st.markdown("#### Candles")
            df = fetch_candles_df(client, pid)
            if df is not None and not df.empty:
                _candles_chart(df.tail(200), f"{pid} ({CANDLE_GRANULARITY_SECONDS}s candles)")

            st.markdown("#### History (7 days, if storage is enabled)")
            hist = db.get_score_history(pid, days=7)
            _line_chart(hist, "score", "Score history")
            _line_chart(hist, "price", "Price history")

            with st.expander("Latest feature payload (debug)"):
                st.json(feats)

        else:
            st.info("No snapshot row found for this product yet.")


# ----------------------------
# Health
# ----------------------------
if page == "Health":
    st.title("Health")

    m = client.get_metrics() if hasattr(client, "get_metrics") else {}
    req = m.get("requests_total", m.get("requests", 0))
    ret = m.get("retries_total", m.get("retries", 0))
    rl429 = m.get("rate_limit_429", m.get("status_429", 0))
    lat = m.get("avg_latency_ms", m.get("last_latency_ms", 0.0))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("HTTP requests", int(req))
    c2.metric("Retries", int(ret))
    c3.metric("429 rate-limits", int(rl429))
    c4.metric("Latency (ms)", f"{float(lat):.0f}")

    with st.expander("Raw client metrics"):
        st.json(m)
    st.markdown("### Cache")
    st.write(_CACHE_METRICS)

    st.markdown("### Last timings")
    st.write({
        "last_universe_at": st.session_state.get("last_universe_at"),
        "last_snapshot_at": st.session_state.get("last_snapshot_at"),
        "last_snapshot_seconds": st.session_state.get("last_snapshot_s"),
    })

    st.markdown("### Storage mode")
    st.write({
        "postgres_enabled": bool(os.getenv("DATABASE_URL", "")),
        "sqlite_enabled": bool(os.getenv("SQLITE_PATH", "")),
        "note": "SQLite only persists across restarts if you attach a persistent disk to the service.",
    })


# ----------------------------
# Settings
# ----------------------------
if page == "Settings":
    st.title("Settings")

    st.markdown("### Environment variables")
    st.code(
        """UNIVERSE_SIZE=150
MIN_QUOTE_VOL_USD=1000000
CANDLE_GRANULARITY_SECONDS=300
CANDLE_LOOKBACK_BARS=300

REFRESH_SECONDS=60
UNIVERSE_REFRESH_SECONDS=900
# (backwards-compatible)
UNIVERSE_STALE_MINUTES=15

MAX_WORKERS=6
BATCH_SIZE=30

# Optional security
APP_PASSWORD=...

# Optional persistence
DATABASE_URL=postgres://...
SQLITE_PATH=/var/data/app.sqlite

# Optional exclusions (comma-separated base currencies)
EXCLUDE_BASES=USDT,USDC,DAI,TUSD,BUSD,PAX,GUSD""",
        language="bash",
    )

    st.markdown("### Current")
    st.write({
        "UNIVERSE_SIZE": universe_size,
        "MIN_QUOTE_VOL_USD": min_qv,
        "CANDLE_GRANULARITY_SECONDS": CANDLE_GRANULARITY_SECONDS,
        "CANDLE_LOOKBACK_BARS": CANDLE_LOOKBACK_BARS,
        "REFRESH_SECONDS": REFRESH_SECONDS,
        "UNIVERSE_REFRESH_SECONDS": UNIVERSE_REFRESH_SECONDS,
        "MAX_WORKERS": MAX_WORKERS,
        "BATCH_SIZE": BATCH_SIZE,
        "EXCLUDE_BASES": EXCLUDE_BASES,
        "APP_PASSWORD_SET": bool(APP_PASSWORD),
    })

    st.markdown("### Next improvements worth doing")
    st.write(
        "- Log **forward returns** (1h/4h/24h) and calibrate score → probability.\n"
        "- Add **alerts** (Telegram/email) when scores cross thresholds.\n"
        "- Optional: integrate **L2 order book** (spread + imbalance) via WebSocket for short-term edge."
    )

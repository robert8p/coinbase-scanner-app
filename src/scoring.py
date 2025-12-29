from __future__ import annotations

import math
import typing as t
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indicators


@dataclass
class ScoreResult:
    product_id: str
    price: float
    quote_volume_usd_24h: float | None

    # Primary score (4h) used for ranking
    score: float
    raw: float

    # Additional horizons (optional; may be NaN if insufficient bars)
    scores: dict[str, float]         # keys: "1h", "4h", "24h"
    raw_scores: dict[str, float]

    regime: str                      # CALM / NORMAL / HOT
    liquidity_tier: str              # T1..T4

    features: dict[str, float]
    drivers: list[str]
    flags: list[str]


def _robust_z(values: pd.Series) -> pd.Series:
    """Robust z-score using median + MAD (fallback to std)."""
    x = values.astype(float)
    med = x.median()
    mad = (x - med).abs().median()
    denom = 1.4826 * mad if mad and mad > 1e-12 else (x.std(ddof=0) if x.std(ddof=0) > 1e-12 else 1.0)
    return (x - med) / denom


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _liq_tier(qv: float | None) -> str:
    if qv is None:
        return "T4"
    if qv >= 500_000_000:
        return "T1"
    if qv >= 50_000_000:
        return "T2"
    if qv >= 5_000_000:
        return "T3"
    return "T4"


def _regime(atr_pct_4h: float, rv_4h: float) -> str:
    # Heuristic thresholds (works cross-sectionally; not a volatility model)
    if (not math.isnan(atr_pct_4h) and atr_pct_4h > 0.030) or (not math.isnan(rv_4h) and rv_4h > 0.020):
        return "HOT"
    if (not math.isnan(atr_pct_4h) and atr_pct_4h < 0.008) and (not math.isnan(rv_4h) and rv_4h < 0.010):
        return "CALM"
    return "NORMAL"


def build_scores(
    candle_map: dict[str, pd.DataFrame],
    quote_volume_usd_24h: dict[str, float | None],
    min_quote_vol_usd: float,
) -> list[ScoreResult]:
    """Build cross-sectional Up Scores for 1h/4h/24h horizons from per-product candles."""

    rows: list[dict[str, t.Any]] = []

    for product_id, df in candle_map.items():
        if df is None or df.empty or len(df) < 80:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # Volume can be missing on some endpoints; degrade gracefully
        if "volume" in df.columns and df["volume"].notna().any():
            vol = df["volume"].astype(float)
        else:
            vol = pd.Series([0.0] * len(df), index=df.index)

        ema20 = indicators.ema(close, 20)
        ema50 = indicators.ema(close, 50)

        def _slope(series: pd.Series, bars: int) -> float:
            if len(series) < bars + 2:
                return float("nan")
            a = float(series.iloc[-1])
            b = float(series.iloc[-(bars + 1)])
            return (a - b) / (abs(b) + 1e-12)

        slope_1h = _slope(ema20, 12)    # ~60m on 5m bars
        slope_4h = _slope(ema20, 48)    # ~4h
        slope_24h = _slope(ema50, 288)  # ~24h

        # MACD (fast + slower variant)
        _m1, _s1, hist_fast = indicators.macd(close, fast=12, slow=26, signal=9)
        _m2, _s2, hist_slow = indicators.macd(close, fast=24, slow=52, signal=18)
        macd_1h = float(hist_fast.iloc[-1])
        macd_4h = float(hist_fast.iloc[-1])
        macd_24h = float(hist_slow.iloc[-1]) if len(hist_slow) else float("nan")

        # RSI variants
        rsi14 = indicators.rsi(close, 14).iloc[-1]
        rsi48_series = indicators.rsi(close, 48)
        rsi96_series = indicators.rsi(close, 96)
        rsi48 = float(rsi48_series.iloc[-1]) if len(rsi48_series) else float("nan")
        rsi96 = float(rsi96_series.iloc[-1]) if len(rsi96_series) else float("nan")

        def _rsi_pref(x: float) -> float:
            # best around ~55 (trend bias without overbought)
            return -abs(x - 55.0) / 20.0

        rsi_pref_1h = _rsi_pref(float(rsi14))
        rsi_pref_4h = _rsi_pref(rsi48) if not math.isnan(rsi48) else rsi_pref_1h
        rsi_pref_24h = _rsi_pref(rsi96) if not math.isnan(rsi96) else rsi_pref_4h

        # Bollinger %B variants
        def _bb_pctb(period: int) -> float:
            if len(close) < period + 2:
                return float("nan")
            lower, ma, upper = indicators.bollinger(close, period, 2.0)
            denom = (upper - lower).replace(0, np.nan)
            pctb = ((close - lower) / denom).iloc[-1]
            try:
                return float(pctb)
            except Exception:
                return float("nan")

        bb20 = _bb_pctb(20)
        bb48 = _bb_pctb(48)
        bb96 = _bb_pctb(96)

        def _bb_pref(pctb: float) -> float:
            return -abs(pctb - 0.6) / 0.5 if not math.isnan(pctb) else float("nan")

        bb_pref_1h = _bb_pref(bb20)
        bb_pref_4h = _bb_pref(bb48) if not math.isnan(bb48) else bb_pref_1h
        bb_pref_24h = _bb_pref(bb96) if not math.isnan(bb96) else bb_pref_4h

        # ATR% variants
        def _atr_pct(period: int) -> float:
            if len(close) < period + 2:
                return float("nan")
            atr_series = indicators.atr(high, low, close, period)
            v = float(atr_series.iloc[-1]) if len(atr_series) else float("nan")
            return float(v / close.iloc[-1]) if (not math.isnan(v) and close.iloc[-1] != 0) else float("nan")

        atr_pct_1h = _atr_pct(14)
        atr_pct_4h = _atr_pct(48) if len(close) >= 60 else atr_pct_1h
        atr_pct_24h = _atr_pct(96) if len(close) >= 120 else atr_pct_4h

        # Realized vol variants (log-return std)
        def _rv(window: int) -> float:
            if len(close) < window + 2:
                return float("nan")
            rv = indicators.realized_vol(close, window)
            v = float(rv.iloc[-1]) if len(rv) else float("nan")
            return v

        rv_1h = _rv(12)
        rv_4h = _rv(48) if len(close) >= 60 else rv_1h
        rv_24h = _rv(96) if len(close) >= 120 else rv_4h

        # Volume anomaly variants
        def _vol_anom(window: int) -> float:
            if len(vol) < window + 2:
                return float("nan")
            va = indicators.volume_anomaly(vol, window)
            v = float(va.iloc[-1]) if len(va) else float("nan")
            return v

        vol_anom_1h = _vol_anom(12)
        vol_anom_4h = _vol_anom(48) if len(vol) >= 60 else vol_anom_1h
        vol_anom_24h = _vol_anom(96) if len(vol) >= 120 else vol_anom_4h

        price = float(close.iloc[-1])
        qv = quote_volume_usd_24h.get(product_id)

        rows.append({
            "product_id": product_id,
            "price": price,
            "qv": float(qv) if qv is not None else np.nan,

            "slope_1h": slope_1h,
            "macd_1h": macd_1h,
            "rsi_pref_1h": rsi_pref_1h,
            "bb_pref_1h": bb_pref_1h,
            "atr_pct_1h": atr_pct_1h,
            "rv_1h": rv_1h,
            "vol_anom_1h": vol_anom_1h,

            "slope_4h": slope_4h,
            "macd_4h": macd_4h,
            "rsi_pref_4h": rsi_pref_4h,
            "bb_pref_4h": bb_pref_4h,
            "atr_pct_4h": atr_pct_4h,
            "rv_4h": rv_4h,
            "vol_anom_4h": vol_anom_4h,

            "slope_24h": slope_24h,
            "macd_24h": macd_24h,
            "rsi_pref_24h": rsi_pref_24h,
            "bb_pref_24h": bb_pref_24h,
            "atr_pct_24h": atr_pct_24h,
            "rv_24h": rv_24h,
            "vol_anom_24h": vol_anom_24h,

            "rsi14": float(rsi14),
            "bb_pctb_20": bb20,
        })

    if not rows:
        return []

    feat_df = pd.DataFrame(rows).set_index("product_id")

    # Liquidity tier + regime (based on 4h risk measures)
    tiers = {pid: _liq_tier(None if math.isnan(feat_df.loc[pid, "qv"]) else float(feat_df.loc[pid, "qv"])) for pid in feat_df.index}
    regimes = {pid: _regime(float(feat_df.loc[pid, "atr_pct_4h"]), float(feat_df.loc[pid, "rv_4h"])) for pid in feat_df.index}

    # Cross-sectional z per horizon
    horizons = ["1h", "4h", "24h"]
    z_map: dict[str, pd.DataFrame] = {}
    for h in horizons:
        z = pd.DataFrame(index=feat_df.index)
        cols = {
            "slope": f"slope_{h}",
            "macd": f"macd_{h}",
            "rsi_pref": f"rsi_pref_{h}",
            "bb_pref": f"bb_pref_{h}",
            "vol_anom": f"vol_anom_{h}",
            "atr_pct": f"atr_pct_{h}",
            "rv": f"rv_{h}",
        }
        for k, col in cols.items():
            s = feat_df[col].replace([np.inf, -np.inf], np.nan)
            fill = s.median() if not math.isnan(float(s.median())) else 0.0
            z[k] = _robust_z(s.fillna(fill))
        z_map[h] = z

    # Base weights
    w_base = {
        "slope": 0.30,
        "macd": 0.20,
        "rsi_pref": 0.10,
        "bb_pref": 0.10,
        "vol_anom": 0.20,
        "atr_pct": -0.15,
        "rv": -0.15,
    }

    # Tier adjustments (keep simple; just tweak a couple of weights + liquidity penalty strength)
    tier_liq_strength = {"T1": 0.4, "T2": 0.6, "T3": 0.9, "T4": 1.2}
    tier_w_overrides: dict[str, dict[str, float]] = {
        "T1": {"slope": 0.35, "vol_anom": 0.15, "atr_pct": -0.10, "rv": -0.10},
        "T4": {"vol_anom": 0.25, "atr_pct": -0.25, "rv": -0.25},
    }

    # Liquidity penalty (bounded)
    min_qv = float(min_quote_vol_usd)
    qv_series = feat_df["qv"].copy()
    qv_series = qv_series.fillna(0.0).clip(lower=0.0)
    liq_ratio = (qv_series / min_qv).clip(lower=0.0, upper=1.0)

    raw_scores: dict[str, pd.Series] = {}
    score_scores: dict[str, pd.Series] = {}

    for h in horizons:
        z = z_map[h]
        # compute per-product raw using tier-adjusted weights
        raw_vals = []
        for pid in z.index:
            tier = tiers[pid]
            w = dict(w_base)
            w.update(tier_w_overrides.get(tier, {}))

            # weighted sum
            val = sum(w[k] * float(z.loc[pid, k]) for k in w.keys())

            # liquidity penalty
            liq_strength = tier_liq_strength.get(tier, 0.8)
            liq_pen = (1.0 - float(liq_ratio.loc[pid])) * liq_strength

            # regime penalty (applied to shorter horizons too)
            reg = regimes[pid]
            hot_pen = 0.0
            if reg == "HOT":
                hot_pen = 0.25  # raw-space penalty
            val = val - liq_pen - hot_pen

            raw_vals.append(val)

        raw_s = pd.Series(raw_vals, index=z.index, dtype=float)

        # Scale to 0-100. 15 is a gentle slope; tune later using logged outcomes.
        sc = (50.0 + 15.0 * raw_s).clip(lower=0.0, upper=100.0)

        # Extra suppression: tiny/liquid + hot regimes are usually trap-y.
        for pid in sc.index:
            if tiers[pid] == "T4" and regimes[pid] == "HOT":
                sc.loc[pid] = min(float(sc.loc[pid]), 55.0)

        raw_scores[h] = raw_s
        score_scores[h] = sc

    # Assemble results
    results: list[ScoreResult] = []
    for pid in feat_df.index:
        qv = quote_volume_usd_24h.get(pid)
        tier = tiers[pid]
        reg = regimes[pid]

        s1 = float(score_scores["1h"].loc[pid])
        s4 = float(score_scores["4h"].loc[pid])
        s24 = float(score_scores["24h"].loc[pid]) if not math.isnan(float(feat_df.loc[pid, "slope_24h"])) else float("nan")

        # Driver strings for 4h: show top 4 contributions by abs
        z4 = z_map["4h"]
        w = dict(w_base)
        w.update(tier_w_overrides.get(tier, {}))
        contribs = [(k, float(w[k] * float(z4.loc[pid, k]))) for k in w.keys()]

        liq_strength = tier_liq_strength.get(tier, 0.8)
        liq_pen = (1.0 - float(liq_ratio.loc[pid])) * liq_strength
        contribs.append(("liq_penalty", -float(liq_pen)))

        if reg == "HOT":
            contribs.append(("hot_penalty", -0.25))

        contribs.sort(key=lambda x: abs(x[1]), reverse=True)
        label_map = {
            "slope": "EMA slope",
            "macd": "MACD hist",
            "rsi_pref": "RSI balance",
            "bb_pref": "BB position",
            "vol_anom": "Vol anomaly",
            "atr_pct": "ATR risk",
            "rv": "Realized vol",
            "liq_penalty": "Liquidity",
            "hot_penalty": "Vol regime",
        }
        drivers=[]
        for k,v in contribs[:4]:
            lab=label_map.get(k,k)
            sign="+" if v>=0 else ""
            drivers.append(f"{lab} {sign}{v:.2f}")

        flags=[]
        if (qv or 0.0) < min_qv:
            flags.append("LOW_LIQUIDITY")
        if reg == "HOT":
            flags.append("HOT_REGIME")
        # divergence flag
        if abs(s1 - s4) >= 25:
            flags.append("HORIZON_DIVERGENCE")

        # include tier/regime as flags too (easy to filter)
        flags.append(f"LIQ_{tier}")
        flags.append(f"REG_{reg}")

        features = {col: float(feat_df.loc[pid, col]) if not pd.isna(feat_df.loc[pid, col]) else float("nan") for col in feat_df.columns}
        # attach horizon scores for logging/debugging
        features["_score_1h"] = s1
        features["_score_4h"] = s4
        features["_score_24h"] = s24

        results.append(ScoreResult(
            product_id=pid,
            price=float(feat_df.loc[pid, "price"]),
            quote_volume_usd_24h=qv,
            score=s4,
            raw=float(raw_scores["4h"].loc[pid]),
            scores={"1h": s1, "4h": s4, "24h": s24},
            raw_scores={"1h": float(raw_scores["1h"].loc[pid]), "4h": float(raw_scores["4h"].loc[pid]), "24h": float(raw_scores["24h"].loc[pid])},
            regime=reg,
            liquidity_tier=tier,
            features=features,
            drivers=drivers,
            flags=flags,
        ))

    results.sort(key=lambda r: r.score, reverse=True)
    return results

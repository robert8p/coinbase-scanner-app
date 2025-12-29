from __future__ import annotations

"""Storage layer.

Modes (auto-selected):

1) Postgres (persistent): set DATABASE_URL (recommended if you want history across redeploys/restarts).
2) SQLite (cheap persistence *if you attach a persistent disk*): set SQLITE_PATH (e.g., /var/data/app.sqlite).
3) In-memory (default): set neither; data lasts only while the Streamlit process is running.

This module is intentionally simple and defensive: failures in storage should not crash the app.
"""

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import typing as t

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SQLITE_PATH = os.getenv("SQLITE_PATH", "").strip()

USE_POSTGRES = bool(DATABASE_URL)
USE_SQLITE = (not USE_POSTGRES) and bool(SQLITE_PATH)

# Lazy imports (avoid hard dependency if not used)
if USE_POSTGRES:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore

if USE_SQLITE:
    import sqlite3  # type: ignore


# ----------------------------
# In-memory fallback
# ----------------------------
_MEM_UNIVERSE: dict[str, dict[str, t.Any]] = {}
_MEM_OBS: list[dict[str, t.Any]] = []


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(s: str) -> datetime:
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))


@contextmanager
def get_conn():
    """Yield a DB connection for Postgres or SQLite. Yields None in memory mode."""
    if USE_POSTGRES:
        conn = psycopg2.connect(DATABASE_URL)  # type: ignore[name-defined]
        try:
            yield conn
        finally:
            conn.close()
        return

    if USE_SQLITE:
        conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)  # type: ignore[name-defined]
        conn.row_factory = sqlite3.Row  # type: ignore[attr-defined]
        try:
            yield conn
        finally:
            conn.close()
        return

    yield None


def init_db() -> None:
    """Create tables when Postgres/SQLite is enabled; no-op otherwise."""
    if not (USE_POSTGRES or USE_SQLITE):
        return

    try:
        if USE_POSTGRES:
            ddl = """
            CREATE TABLE IF NOT EXISTS universe (
                product_id TEXT PRIMARY KEY,
                base_currency TEXT NOT NULL,
                quote_currency TEXT NOT NULL,
                display_name TEXT,
                quote_volume_usd_24h DOUBLE PRECISION,
                last_price DOUBLE PRECISION,
                updated_at TIMESTAMPTZ NOT NULL
            );

            CREATE TABLE IF NOT EXISTS observations (
                id BIGSERIAL PRIMARY KEY,
                ts TIMESTAMPTZ NOT NULL,
                product_id TEXT NOT NULL,
                price DOUBLE PRECISION NOT NULL,
                score DOUBLE PRECISION NOT NULL,
                raw DOUBLE PRECISION NOT NULL,
                quote_volume_usd_24h DOUBLE PRECISION,
                features JSONB NOT NULL,
                drivers TEXT[] NOT NULL,
                flags TEXT[] NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_observations_product_ts ON observations(product_id, ts DESC);
            """
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor() as cur:
                    cur.execute(ddl)
                conn.commit()
            return

        # SQLite schema
        ddl = """
        CREATE TABLE IF NOT EXISTS universe (
            product_id TEXT PRIMARY KEY,
            base_currency TEXT NOT NULL,
            quote_currency TEXT NOT NULL,
            display_name TEXT,
            quote_volume_usd_24h REAL,
            last_price REAL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            product_id TEXT NOT NULL,
            price REAL NOT NULL,
            score REAL NOT NULL,
            raw REAL NOT NULL,
            quote_volume_usd_24h REAL,
            features TEXT NOT NULL,
            drivers TEXT NOT NULL,
            flags TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_observations_product_ts ON observations(product_id, ts DESC);
        """
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.executescript(ddl)
            conn.commit()
    except Exception:
        # storage should not crash the app
        return


# ----------------------------
# Universe
# ----------------------------
def upsert_universe(rows: list[dict[str, t.Any]]) -> None:
    if not rows:
        return

    ts = _now_utc()

    if not (USE_POSTGRES or USE_SQLITE):
        for r in rows:
            _MEM_UNIVERSE[r["product_id"]] = {**r, "updated_at": ts}
        return

    try:
        if USE_POSTGRES:
            sql = """
            INSERT INTO universe (product_id, base_currency, quote_currency, display_name, quote_volume_usd_24h, last_price, updated_at)
            VALUES %s
            ON CONFLICT (product_id)
            DO UPDATE SET
                base_currency = EXCLUDED.base_currency,
                quote_currency = EXCLUDED.quote_currency,
                display_name = EXCLUDED.display_name,
                quote_volume_usd_24h = EXCLUDED.quote_volume_usd_24h,
                last_price = EXCLUDED.last_price,
                updated_at = EXCLUDED.updated_at;
            """
            values = []
            for r in rows:
                values.append((
                    r["product_id"],
                    r.get("base_currency"),
                    r.get("quote_currency"),
                    r.get("display_name"),
                    (float(r["quote_volume_usd_24h"]) if r.get("quote_volume_usd_24h") is not None else None),
                    (float(r["last_price"]) if r.get("last_price") is not None else None),
                    ts,
                ))
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor() as cur:
                    psycopg2.extras.execute_values(cur, sql, values, page_size=200)  # type: ignore[name-defined]
                conn.commit()
            return

        # SQLite
        sql = """
        INSERT INTO universe (product_id, base_currency, quote_currency, display_name, quote_volume_usd_24h, last_price, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(product_id) DO UPDATE SET
            base_currency=excluded.base_currency,
            quote_currency=excluded.quote_currency,
            display_name=excluded.display_name,
            quote_volume_usd_24h=excluded.quote_volume_usd_24h,
            last_price=excluded.last_price,
            updated_at=excluded.updated_at;
        """
        values = []
        for r in rows:
            values.append((
                r["product_id"],
                r.get("base_currency"),
                r.get("quote_currency"),
                r.get("display_name"),
                (float(r["quote_volume_usd_24h"]) if r.get("quote_volume_usd_24h") is not None else None),
                (float(r["last_price"]) if r.get("last_price") is not None else None),
                _iso(ts),
            ))
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.executemany(sql, values)
            conn.commit()
    except Exception:
        return


def get_universe() -> list[dict[str, t.Any]]:
    if not (USE_POSTGRES or USE_SQLITE):
        return list(_MEM_UNIVERSE.values())

    try:
        if USE_POSTGRES:
            sql = "SELECT * FROM universe ORDER BY quote_volume_usd_24h DESC NULLS LAST;"
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:  # type: ignore[name-defined]
                    cur.execute(sql)
                    rows = cur.fetchall()
            return [dict(r) for r in rows]

        sql = "SELECT * FROM universe ORDER BY quote_volume_usd_24h DESC;"
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()

        out: list[dict[str, t.Any]] = []
        for r in rows:
            d = dict(r)
            d["updated_at"] = _parse_iso(d["updated_at"])
            out.append(d)
        return out
    except Exception:
        return list(_MEM_UNIVERSE.values())


def universe_is_stale(max_age_minutes: int = 120) -> bool:
    max_age = timedelta(minutes=max_age_minutes)

    if not (USE_POSTGRES or USE_SQLITE):
        if not _MEM_UNIVERSE:
            return True
        max_ts = max((r.get("updated_at") for r in _MEM_UNIVERSE.values() if r.get("updated_at")), default=None)
        if not max_ts:
            return True
        return (_now_utc() - max_ts) > max_age

    try:
        if USE_POSTGRES:
            sql = "SELECT MAX(updated_at) AS max_ts FROM universe;"
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:  # type: ignore[name-defined]
                    cur.execute(sql)
                    row = cur.fetchone()
            max_ts = row["max_ts"] if row else None
            if not max_ts:
                return True
            return (_now_utc() - max_ts) > max_age

        sql = "SELECT MAX(updated_at) AS max_ts FROM universe;"
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.execute(sql)
            row = cur.fetchone()
        max_ts = row["max_ts"] if row else None
        if not max_ts:
            return True
        return (_now_utc() - _parse_iso(max_ts)) > max_age
    except Exception:
        return True


# ----------------------------
# Observations
# ----------------------------
def insert_observations(ts: datetime, obs_rows: list[dict[str, t.Any]]) -> None:
    if not obs_rows:
        return

    if not (USE_POSTGRES or USE_SQLITE):
        for r in obs_rows:
            _MEM_OBS.append({
                "ts": ts,
                "product_id": r["product_id"],
                "price": float(r["price"]),
                "score": float(r["score"]),
                "raw": float(r["raw"]),
                "quote_volume_usd_24h": (float(r["quote_volume_usd_24h"]) if r.get("quote_volume_usd_24h") is not None else None),
                "features": dict(r.get("features") or {}),
                "drivers": list(r.get("drivers") or []),
                "flags": list(r.get("flags") or []),
            })

        # prune to keep memory bounded (roughly last ~50k rows)
        if len(_MEM_OBS) > 50_000:
            _MEM_OBS[:] = _MEM_OBS[-50_000:]
        return

    try:
        if USE_POSTGRES:
            sql = """
            INSERT INTO observations (ts, product_id, price, score, raw, quote_volume_usd_24h, features, drivers, flags)
            VALUES %s;
            """
            values = []
            for r in obs_rows:
                values.append((
                    ts,
                    r["product_id"],
                    float(r["price"]),
                    float(r["score"]),
                    float(r["raw"]),
                    (float(r["quote_volume_usd_24h"]) if r.get("quote_volume_usd_24h") is not None else None),
                    json.dumps(r.get("features") or {}),
                    list(r.get("drivers") or []),
                    list(r.get("flags") or []),
                ))
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor() as cur:
                    psycopg2.extras.execute_values(cur, sql, values, page_size=200)  # type: ignore[name-defined]
                conn.commit()
            return

        sql = """
        INSERT INTO observations (ts, product_id, price, score, raw, quote_volume_usd_24h, features, drivers, flags)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        values = []
        for r in obs_rows:
            values.append((
                _iso(ts),
                r["product_id"],
                float(r["price"]),
                float(r["score"]),
                float(r["raw"]),
                (float(r["quote_volume_usd_24h"]) if r.get("quote_volume_usd_24h") is not None else None),
                json.dumps(r.get("features") or {}),
                json.dumps(list(r.get("drivers") or [])),
                json.dumps(list(r.get("flags") or [])),
            ))
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.executemany(sql, values)
            conn.commit()
    except Exception:
        return


def get_latest_snapshot(limit: int = 200) -> list[dict[str, t.Any]]:
    """Return the most recent snapshot rows, ordered by score desc."""
    if not (USE_POSTGRES or USE_SQLITE):
        if not _MEM_OBS:
            return []
        latest_ts = max(r["ts"] for r in _MEM_OBS)
        rows = [r for r in _MEM_OBS if r["ts"] == latest_ts]
        uni = {u["product_id"]: u for u in _MEM_UNIVERSE.values()}
        out: list[dict[str, t.Any]] = []
        for r in rows:
            u = uni.get(r["product_id"], {})
            out.append({
                **r,
                "base_currency": u.get("base_currency"),
                "quote_currency": u.get("quote_currency"),
                "display_name": u.get("display_name"),
            })
        out.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return out[:limit]

    try:
        if USE_POSTGRES:
            sql = """
            WITH latest AS (
                SELECT MAX(ts) AS ts FROM observations
            )
            SELECT o.ts, o.product_id, o.price, o.score, o.raw, o.quote_volume_usd_24h, o.features, o.drivers, o.flags,
                   u.base_currency, u.quote_currency, u.display_name
            FROM observations o
            JOIN latest l ON o.ts = l.ts
            LEFT JOIN universe u ON u.product_id = o.product_id
            ORDER BY o.score DESC
            LIMIT %s;
            """
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:  # type: ignore[name-defined]
                    cur.execute(sql, (limit,))
                    rows = cur.fetchall()
            return [dict(r) for r in rows]

        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.execute("SELECT MAX(ts) AS ts FROM observations;")
            row = cur.fetchone()
            latest_ts = row["ts"] if row else None
            if not latest_ts:
                return []
            sql = """
            SELECT o.ts, o.product_id, o.price, o.score, o.raw, o.quote_volume_usd_24h, o.features, o.drivers, o.flags,
                   u.base_currency, u.quote_currency, u.display_name
            FROM observations o
            LEFT JOIN universe u ON u.product_id = o.product_id
            WHERE o.ts = ?
            ORDER BY o.score DESC
            LIMIT ?;
            """
            cur.execute(sql, (latest_ts, limit))
            rows = cur.fetchall()

        out=[]
        for r in rows:
            d=dict(r)
            d["ts"]=_parse_iso(d["ts"])
            try:
                d["features"]=json.loads(d["features"])
            except Exception:
                d["features"]={}
            for k in ["drivers","flags"]:
                try:
                    d[k]=json.loads(d[k])
                except Exception:
                    d[k]=[]
            out.append(d)
        return out
    except Exception:
        return []


def get_score_history(product_id: str, days: int = 7) -> list[dict[str, t.Any]]:
    cutoff = _now_utc() - timedelta(days=days)

    if not (USE_POSTGRES or USE_SQLITE):
        rows = [r for r in _MEM_OBS if r["product_id"] == product_id and r["ts"] >= cutoff]
        rows.sort(key=lambda r: r["ts"])
        return [{"ts": r["ts"], "price": r["price"], "score": r["score"], "raw": r["raw"]} for r in rows]

    try:
        if USE_POSTGRES:
            sql = """
            SELECT ts, price, score, raw
            FROM observations
            WHERE product_id = %s AND ts >= NOW() - INTERVAL '%s days'
            ORDER BY ts ASC;
            """
            with get_conn() as conn:
                assert conn is not None
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:  # type: ignore[name-defined]
                    cur.execute(sql, (product_id, days))
                    rows = cur.fetchall()
            return [dict(r) for r in rows]

        sql = """
        SELECT ts, price, score, raw
        FROM observations
        WHERE product_id = ? AND ts >= ?
        ORDER BY ts ASC;
        """
        with get_conn() as conn:
            assert conn is not None
            cur = conn.cursor()
            cur.execute(sql, (product_id, _iso(cutoff)))
            rows = cur.fetchall()

        out=[]
        for r in rows:
            d=dict(r)
            d["ts"]=_parse_iso(d["ts"])
            out.append(d)
        return out
    except Exception:
        return []

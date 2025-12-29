from __future__ import annotations

import os
import time
import typing as t
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests


CB_BASE_URL = os.getenv("COINBASE_BASE_URL", "https://api.exchange.coinbase.com")


@dataclass(frozen=True)
class ProductVolume:
    product_id: str
    base_currency: str
    quote_currency: str
    display_name: str
    market_types: list[str]
    spot_volume_24h: float | None  # base units


class CoinbaseClient:
    """
    Minimal Coinbase Exchange API market-data client (public endpoints; no API key required).

    Exchange API docs:
    https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/
    """

    def __init__(self, base_url: str = CB_BASE_URL, timeout_s: int = 20) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "coinbase-upscore-dashboard/1.3",
            "Accept": "application/json",
        })
        # light health metrics for the UI
        self.metrics: dict[str, t.Any] = {
            # canonical (new) keys used by the UI
            "requests_total": 0,
            "retries_total": 0,
            "rate_limit_429": 0,
            "errors_total": 0,
            "avg_latency_ms": 0.0,
            # legacy/back-compat keys
            "requests": 0,
            "retries": 0,
            "status_429": 0,
            "errors": 0,
            "last_latency_ms": None,
            "last_ok_at": None,
            "last_error": None,
        }

    def _get(self, path: str, params: dict[str, t.Any] | None = None) -> t.Any:
        url = f"{self.base_url}{path}"

        # Exponential backoff with mild jitter for transient 5xx / 429.
        # Respect Retry-After on 429 when present.
        backoffs = [0.0, 0.8, 1.6, 3.2, 6.4]
        last_err: Exception | None = None

        for attempt, base_delay in enumerate(backoffs, start=1):
            if base_delay:
                time.sleep(base_delay * (0.6 + 0.8 * ((attempt % 5) / 5.0)))

            t0 = time.perf_counter()
            self.metrics["requests"] += 1
            self.metrics["requests_total"] += 1
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout_s)
                latency_ms = float((time.perf_counter() - t0) * 1000)
                self.metrics["last_latency_ms"] = int(latency_ms)
                # exponential moving average for display
                self.metrics["avg_latency_ms"] = float(self.metrics.get("avg_latency_ms", 0.0)) * 0.9 + latency_ms * 0.1

                if resp.status_code == 429:
                    self.metrics["status_429"] += 1
                    self.metrics["rate_limit_429"] += 1
                    self.metrics["retries"] += 1
                    self.metrics["retries_total"] += 1
                    ra = resp.headers.get("Retry-After")
                    if ra:
                        try:
                            time.sleep(float(ra))
                        except Exception:
                            pass
                    last_err = RuntimeError(f"429 rate limited on {path}")
                    continue

                if 500 <= resp.status_code < 600:
                    self.metrics["retries"] += 1
                    self.metrics["retries_total"] += 1
                    last_err = RuntimeError(f"{resp.status_code} server error on {path}")
                    continue

                resp.raise_for_status()
                self.metrics["last_ok_at"] = datetime.now(timezone.utc).isoformat()
                return resp.json()

            except Exception as e:
                last_err = e
                self.metrics["errors"] += 1
                self.metrics["errors_total"] += 1
                self.metrics["last_error"] = str(e)
                # retry on next backoff slot
                if attempt < len(backoffs):
                    self.metrics["retries"] += 1
                    self.metrics["retries_total"] += 1
                    continue
                break

        raise last_err if last_err else RuntimeError("Unknown request failure")

    @staticmethod
    def _flatten(obj: t.Any) -> list[dict[str, t.Any]]:
        # /products/volume-summary comes back as nested lists (list[list[dict]]).
        out: list[dict[str, t.Any]] = []
        if isinstance(obj, list):
            for x in obj:
                out.extend(CoinbaseClient._flatten(x))
        elif isinstance(obj, dict):
            out.append(obj)
        return out

    def get_metrics(self) -> dict[str, t.Any]:
        """Return a shallow copy of client health metrics (with back-compat keys)."""
        m = dict(self.metrics)
        # ensure both naming schemes exist
        m.setdefault("requests_total", m.get("requests", 0))
        m.setdefault("retries_total", m.get("retries", 0))
        m.setdefault("rate_limit_429", m.get("status_429", 0))
        m.setdefault("errors_total", m.get("errors", 0))
        # legacy aliases
        m.setdefault("requests", m.get("requests_total", 0))
        m.setdefault("retries", m.get("retries_total", 0))
        m.setdefault("status_429", m.get("rate_limit_429", 0))
        m.setdefault("errors", m.get("errors_total", 0))
        return m

    def get_products(self) -> list[dict[str, t.Any]]:
        """
        Endpoint: GET /products
        Returns list of products (trading pairs).
        """
        data = self._get("/products")
        return data if isinstance(data, list) else []

    def get_product_stats(self, product_id: str) -> dict[str, t.Any]:
        """
        Endpoint: GET /products/{product_id}/stats
        Returns 24h + 30d stats. 'volume' is base units; 'last' is quote units.
        """
        data = self._get(f"/products/{product_id}/stats")
        return data if isinstance(data, dict) else {}

    def get_product_ticker(self, product_id: str) -> dict[str, t.Any]:
        """
        Endpoint: GET /products/{product_id}/ticker
        Includes best bid/ask and 24h volume.
        """
        data = self._get(f"/products/{product_id}/ticker")
        return data if isinstance(data, dict) else {}

    def get_volume_summary(self) -> list[ProductVolume]:
        """
        Endpoint: GET /products/volume-summary
        Returns 24h spot volume for all products (as strings, base units).
        """
        data = self._get("/products/volume-summary")
        rows = self._flatten(data)
        res: list[ProductVolume] = []
        for row in rows:
            try:
                product_id = str(row.get("id") or row.get("product_id") or "")
                if not product_id:
                    continue
                spot_vol = row.get("spot_volume_24hour")
                spot_volume_24h: float | None
                try:
                    spot_volume_24h = float(spot_vol) if spot_vol not in (None, "", "0") else None
                except Exception:
                    spot_volume_24h = None

                mt = row.get("market_types") or []
                market_types = [str(x) for x in mt] if isinstance(mt, list) else []

                res.append(ProductVolume(
                    product_id=product_id,
                    base_currency=str(row.get("base_currency") or ""),
                    quote_currency=str(row.get("quote_currency") or ""),
                    display_name=str(row.get("display_name") or product_id),
                    market_types=market_types,
                    spot_volume_24h=spot_volume_24h,
                ))
            except Exception:
                continue
        return res

    def get_candles(
        self,
        product_id: str,
        granularity_seconds: int,
        lookback_bars: int,
        end: datetime | None = None,
    ) -> list[dict[str, t.Any]]:
        """
        Endpoint: GET /products/{product_id}/candles?start=...&end=...&granularity=...
        Returns buckets like: [time, low, high, open, close, volume]
        """
        if end is None:
            end = datetime.now(timezone.utc)
        start = end - timedelta(seconds=granularity_seconds * lookback_bars)
        params = {
            "granularity": str(granularity_seconds),
            "start": start.isoformat().replace("+00:00", "Z"),
            "end": end.isoformat().replace("+00:00", "Z"),
        }
        data = self._get(f"/products/{product_id}/candles", params=params)

        out: list[dict[str, t.Any]] = []
        if not isinstance(data, list):
            return out

        for row in data:
            if not isinstance(row, list) or len(row) < 5:
                continue
            ts = int(row[0])
            low = float(row[1])
            high = float(row[2])
            open_ = float(row[3])
            close = float(row[4])
            vol = float(row[5]) if len(row) >= 6 and row[5] is not None else None
            out.append({
                "time": datetime.fromtimestamp(ts, tz=timezone.utc),
                "low": low,
                "high": high,
                "open": open_,
                "close": close,
                "volume": vol,
            })

        # API returns reverse chronological; sort ascending
        out.sort(key=lambda x: x["time"])
        return out

    # Back-compat alias (older app versions call this)
    def get_product_candles(
        self,
        product_id: str,
        granularity_seconds: int,
        lookback_bars: int,
        end: datetime | None = None,
    ) -> list[dict[str, t.Any]]:
        return self.get_candles(product_id, granularity_seconds, lookback_bars, end=end)

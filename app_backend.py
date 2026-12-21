import base64
import gc
import hashlib
import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
GITHUB_REPO = os.getenv("GITHUB_REPO", "niteshver367-bot/Ai-trading-robot").strip()
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

IST = timezone(timedelta(hours=5, minutes=30))
LOCK_DURATION_SECONDS = 12 * 3600  # 12-hour immutable lock
MIN_ML_SCORE = 65.0
MAX_ACTIVE_SIGNALS = 16
MAX_MEMORY_RULES_STORED = 900  # Keeps memory.json compact & well under GitHub limits

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CryptoFuturesAI/2.0)",
    "Accept": "application/json",
}

RSS_SOURCES = [
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Decrypt", "https://decrypt.co/feed"),
]

# Public YouTube RSS channels (no YouTube API key required)
YOUTUBE_CHANNELS = [
    ("Coin Bureau", "UCqK_GSMbpiV8spgD3ZGloSw"),
    ("Benjamin Cowen", "UCRvqjQPSeaWn-uEx-w0XOIg"),
    ("DataDash", "UCCatR7nWbYrkVXdxXb4cGXw"),
    ("Altcoin Daily", "UCbLhGKVY-bJPcawebgtNfbw"),
    ("The Moon", "UCc4Rz_T9Sb1w5rqqo9pL1mw"),
    ("Crypto Banter", "UCN9Nj4tjXbVTLYWN0EKly_Q"),
]

GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

TIMEFRAME_LIST = ["00s", "5m", "15m", "1H", "4H", "1D", "1W", "1M", "1Y"]

BULLISH_KW = {
    "surge", "rally", "breakout", "bullish", "etf", "inflow", "adoption",
    "accumulation", "upgrade", "partnership", "record", "soar", "support",
    "rebound", "approval", "institutional", "halving", "buy", "long", "pump",
}
BEARISH_KW = {
    "crash", "dump", "hack", "exploit", "lawsuit", "sec", "ban", "bearish",
    "outflow", "liquidation", "selloff", "plunge", "resistance", "fear",
    "insolvency", "fraud", "delay", "reject", "short", "drop",
}

# ==============================================================================
# GLOBAL THREAD-SAFE STATE
# ==============================================================================
STATE_LOCK = threading.RLock()

STATE: Dict[str, Any] = {
    "signals": [],                # Locked 12H intraday signals
    "memory_rules": [],           # Saved learned strategies from GitHub memory.json
    "memory_raw_meta": {},        # Preserve any extra metadata from existing memory.json
    "robot_stats": {
        "total_strategies_learned": 232,
        "last_learned_utc": "",
        "last_scan_utc": "",
        "youtube_videos_analyzed": 0,
        "news_articles_analyzed": 0,
        "gemini_status": "standby",
    },
    "macro": {
        "btc_price": 0.0,
        "btc_change_24h": 0.0,
        "btc_d": 54.5,
        "usdt_d": 5.2,
        "eth_btc": 0.036,
        "fear_greed_value": 52,
        "fear_greed_label": "Neutral",
        "usd_inr": 85.2,
        "news_sentiment_score": 0.0,
        "news_sentiment_label": "Neutral",
        "updated_ist": "",
    },
    "news": [],
    "learning_log": [],
    "github_loaded": {
        "live_trades": False,
        "memory": False,
        "robot_stats": False,
    },
    "github_shas": {},
    "is_scanning": False,
    "is_learning": False,
    "last_ticker_map": {},        # Normalized symbol -> live ticker snapshot
    "candle_cache": {},           # (symbol, exchange, tf) -> (ts, candles)
}


# ==============================================================================
# UTILITIES & TIME HELPERS
# ==============================================================================
def now_ts() -> float:
    return time.time()


def format_ist(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else now_ts(), tz=IST)
    return dt.strftime("%d %b, %I:%M %p IST")


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def round_price(price: float) -> float:
    if price <= 0:
        return 0.0
    if price >= 1000:
        return round(price, 2)
    if price >= 10:
        return round(price, 3)
    if price >= 1:
        return round(price, 4)
    if price >= 0.01:
        return round(price, 5)
    return round(price, 7)


def normalize_symbol(raw: str) -> str:
    s = raw.upper().replace("-USDT-SWAP", "USDT").replace("_USDT", "USDT").replace("-", "")
    if not s.endswith("USDT"):
        s = re.sub(r"USDT.*$", "", s) + "USDT"
    return s


def add_learning_log(source: str, title: str, rule: str) -> None:
    with STATE_LOCK:
        STATE["learning_log"].insert(0, {
            "time_ist": format_ist(),
            "source": source,
            "title": title[:110],
            "rule": rule[:240],
        })
        STATE["learning_log"] = STATE["learning_log"][:25]


# ==============================================================================
# GITHUB STORAGE HELPERS (NON-BLOCKING & SIZE-SAFE)
# ==============================================================================
def github_read_json(path: str) -> Tuple[Optional[Any], Optional[str]]:
    """Reads JSON file from GitHub Contents API, falling back to raw.githubusercontent.com."""
    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}?ref={GITHUB_BRANCH}"
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    try:
        r = requests.get(api_url, headers=headers, timeout=8)
        if r.status_code == 200:
            payload = r.json()
            sha = payload.get("sha")
            content_b64 = payload.get("content", "")
            if content_b64:
                decoded = base64.b64decode(content_b64).decode("utf-8", errors="replace")
                return json.loads(decoded), sha
            dl_url = payload.get("download_url")
            if dl_url:
                r2 = requests.get(dl_url, headers=headers, timeout=8)
                if r2.status_code == 200:
                    return r2.json(), sha
    except Exception:
        pass

    # Raw fallback for public repos
    try:
        raw_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{path}"
        r = requests.get(raw_url, headers={"User-Agent": "CryptoAI-Bot"}, timeout=6)
        if r.status_code == 200:
            return r.json(), None
    except Exception:
        pass

    return None, None


def github_write_json(path: str, data: Any, commit_msg: str) -> bool:
    """Safely writes JSON to GitHub via Contents API if GITHUB_TOKEN is configured."""
    if not GITHUB_TOKEN:
        return False

    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "CryptoAI-Bot",
    }

    serialized = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    b64_content = base64.b64encode(serialized.encode("utf-8")).decode("ascii")

    for attempt in range(2):
        with STATE_LOCK:
            sha = STATE["github_shas"].get(path)

        if not sha:
            try:
                g = requests.get(f"{api_url}?ref={GITHUB_BRANCH}", headers=headers, timeout=8)
                if g.status_code == 200:
                    sha = g.json().get("sha")
            except Exception:
                sha = None

        body: Dict[str, Any] = {
            "message": commit_msg,
            "content": b64_content,
            "branch": GITHUB_BRANCH,
        }
        if sha:
            body["sha"] = sha

        try:
            res = requests.put(api_url, headers=headers, json=body, timeout=12)
            if res.status_code in (200, 201):
                new_sha = res.json().get("content", {}).get("sha")
                if new_sha:
                    with STATE_LOCK:
                        STATE["github_shas"][path] = new_sha
                return True
            if res.status_code == 409 and attempt == 0:
                with STATE_LOCK:
                    STATE["github_shas"].pop(path, None)
                continue
            return False
        except Exception:
            return False
    return False


def _normalize_memory_rule(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, str):
        txt = item.strip()
        if not txt:
            return None
        return {
            "id": hashlib.md5(txt.lower().encode()).hexdigest()[:12],
            "rule": txt[:260],
            "source": "legacy",
            "bias": _infer_bias_from_text(txt),
            "keywords": _extract_keywords(txt),
            "added_utc": "",
        }
    if isinstance(item, dict):
        rule_txt = str(
            item.get("rule") or item.get("strategy") or item.get("text") or item.get("summary") or ""
        ).strip()
        if not rule_txt:
            return None
        rid = str(item.get("id") or hashlib.md5(rule_txt.lower().encode()).hexdigest()[:12])
        return {
            "id": rid,
            "rule": rule_txt[:260],
            "source": str(item.get("source") or item.get("channel") or "learned")[:60],
            "bias": str(item.get("bias") or _infer_bias_from_text(rule_txt)).upper(),
            "keywords": item.get("keywords") or _extract_keywords(rule_txt),
            "added_utc": str(item.get("added_utc") or item.get("timestamp") or ""),
        }
    return None


def _infer_bias_from_text(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("short", "bearish", "supply", "breakdown", "resistance", "reject")):
        if not any(w in low for w in ("long", "bullish", "demand")):
            return "SHORT"
    if any(w in low for w in ("long", "bullish", "demand", "breakout", "support", "pullback")):
        return "LONG"
    return "BOTH"


def _extract_keywords(text: str) -> List[str]:
    vocab = [
        "ema", "rsi", "macd", "atr", "order block", "supply", "demand", "liquidity",
        "btc.d", "usdt.d", "divergence", "volume", "breakout", "pullback", "funding",
        "support", "resistance", "fvg", "imbalance", "swing", "trend", "vwap",
    ]
    low = text.lower()
    found = [k for k in vocab if k in low]
    return found[:5] if found else ["momentum", "structure"]


def load_initial_github_state() -> None:
    """Fast load on startup so dashboard opens immediately with zero 'Scanning...' blocker."""
    # 1. Load live_trades.json
    trades_data, trades_sha = github_read_json("live_trades.json")
    if trades_data is not None:
        raw_list = trades_data if isinstance(trades_data, list) else trades_data.get("signals", trades_data.get("trades", []))
        now = now_ts()
        valid_signals = []
        for s in raw_list:
            if not isinstance(s, dict) or not s.get("symbol"):
                continue
            locked_at = safe_float(s.get("locked_at_ts"), now)
            expires_at = safe_float(s.get("lock_expires_ts"), locked_at + LOCK_DURATION_SECONDS)
            if expires_at > now:
                s["locked_at_ts"] = locked_at
                s["lock_expires_ts"] = expires_at
                valid_signals.append(s)
        with STATE_LOCK:
            STATE["signals"] = valid_signals[:MAX_ACTIVE_SIGNALS]
            STATE["github_loaded"]["live_trades"] = True
            if trades_sha:
                STATE["github_shas"]["live_trades.json"] = trades_sha

    # 2. Load memory.json
    mem_data, mem_sha = github_read_json("memory.json")
    if mem_data is not None:
        rules_raw = []
        meta = {}
        if isinstance(mem_data, list):
            rules_raw = mem_data
        elif isinstance(mem_data, dict):
            rules_raw = mem_data.get("strategies") or mem_data.get("rules") or mem_data.get("memories") or []
            meta = {k: v for k, v in mem_data.items() if k not in ("strategies", "rules", "memories")}
        parsed_rules = []
        seen_ids = set()
        for item in rules_raw:
            norm = _normalize_memory_rule(item)
            if norm and norm["id"] not in seen_ids:
                seen_ids.add(norm["id"])
                parsed_rules.append(norm)
        with STATE_LOCK:
            STATE["memory_rules"] = parsed_rules[-MAX_MEMORY_RULES_STORED:]
            STATE["memory_raw_meta"] = meta
            STATE["github_loaded"]["memory"] = True
            if mem_sha:
                STATE["github_shas"]["memory.json"] = mem_sha

    # 3. Load robot_stats.json
    stats_data, stats_sha = github_read_json("robot_stats.json")
    if isinstance(stats_data, dict):
        with STATE_LOCK:
            existing_count = max(
                int(safe_float(stats_data.get("total_strategies_learned"), 0)),
                int(safe_float(stats_data.get("strategies_learned"), 0)),
                int(safe_float(stats_data.get("learned_count"), 0)),
                int(safe_float(stats_data.get("total_strategies"), 0)),
                len(STATE["memory_rules"]),
                232,
            )
            STATE["robot_stats"].update({
                "total_strategies_learned": existing_count,
                "last_learned_utc": str(stats_data.get("last_learned_utc", "")),
                "youtube_videos_analyzed": int(safe_float(stats_data.get("youtube_videos_analyzed"), 0)),
                "news_articles_analyzed": int(safe_float(stats_data.get("news_articles_analyzed"), 0)),
            })
            STATE["github_loaded"]["robot_stats"] = True
            if stats_sha:
                STATE["github_shas"]["robot_stats.json"] = stats_sha
    else:
        with STATE_LOCK:
            STATE["robot_stats"]["total_strategies_learned"] = max(232, len(STATE["memory_rules"]))


def save_signals_to_github() -> None:
    with STATE_LOCK:
        # Only write if we loaded successfully or didn't have a prior file, to prevent wiping
        payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "updated_ist": format_ist(),
            "count": len(STATE["signals"]),
            "signals": STATE["signals"],
        }
    github_write_json("live_trades.json", payload, f"Update locked 12H signals ({len(payload['signals'])} active)")


def save_memory_and_stats_to_github(new_count: int) -> None:
    with STATE_LOCK:
        rules_to_save = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]
        stats = dict(STATE["robot_stats"])
        meta = dict(STATE["memory_raw_meta"])

    mem_payload = {
        **meta,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "total_strategies_learned": stats["total_strategies_learned"],
        "stored_count": len(rules_to_save),
        "strategies": rules_to_save,
    }
    github_write_json("memory.json", mem_payload, f"Learn +{new_count} crypto strategies (Total: {stats['total_strategies_learned']})")
    github_write_json("robot_stats.json", stats, f"Robot stats update (Total learned: {stats['total_strategies_learned']})")


# ==============================================================================
# EXCHANGE DATA FETCHERS (OKX & GATE.IO PUBLIC FUTURES APIs)
# ==============================================================================
def fetch_okx_swap_tickers() -> List[Dict[str, Any]]:
    url = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
    out = []
    try:
        r = requests.get(url, headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        data = r.json().get("data", [])
        for row in data:
            inst = row.get("instId", "")
            if not inst.endswith("-USDT-SWAP"):
                continue
            last = safe_float(row.get("last"))
            open24 = safe_float(row.get("open24h"))
            vol_ccy = safe_float(row.get("volCcy24h"))
            if last <= 0 or open24 <= 0:
                continue
            vol_usdt = vol_ccy * last if vol_ccy > 0 else safe_float(row.get("vol24h")) * last
            if vol_usdt < 500_000:  # liquidity floor
                continue
            chg_pct = ((last - open24) / open24) * 100.0
            out.append({
                "symbol": normalize_symbol(inst),
                "raw_symbol": inst,
                "exchange": "OKX",
                "last": last,
                "change_24h": chg_pct,
                "high_24h": safe_float(row.get("high24h"), last),
                "low_24h": safe_float(row.get("low24h"), last),
                "vol_usdt": vol_usdt,
            })
    except Exception:
        pass
    return out


def fetch_gate_futures_tickers() -> List[Dict[str, Any]]:
    url = "https://api.gateio.ws/api/v4/futures/usdt/tickers"
    out = []
    try:
        r = requests.get(url, headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        data = r.json()
        if not isinstance(data, list):
            return out
        for row in data:
            contract = row.get("contract", "")
            if not contract.endswith("_USDT"):
                continue
            last = safe_float(row.get("last"))
            chg_pct = safe_float(row.get("change_percentage"))
            vol_usdt = safe_float(row.get("volume_24h_quote")) or safe_float(row.get("volume_24h_settle"))
            if last <= 0 or vol_usdt < 500_000:
                continue
            out.append({
                "symbol": normalize_symbol(contract),
                "raw_symbol": contract,
                "exchange": "GATE",
                "last": last,
                "change_24h": chg_pct,
                "high_24h": safe_float(row.get("high_24h"), last),
                "low_24h": safe_float(row.get("low_24h"), last),
                "vol_usdt": vol_usdt,
            })
    except Exception:
        pass
    return out


def fetch_top50_futures_gainers() -> List[Dict[str, Any]]:
    okx_list = fetch_okx_swap_tickers()
    gate_list = fetch_gate_futures_tickers()

    merged: Dict[str, Dict[str, Any]] = {}
    for item in okx_list + gate_list:
        sym = item["symbol"]
        if sym not in merged or item["vol_usdt"] > merged[sym]["vol_usdt"]:
            merged[sym] = item

    with STATE_LOCK:
        for sym, item in merged.items():
            STATE["last_ticker_map"][sym] = item

    ranked = sorted(merged.values(), key=lambda x: x["change_24h"], reverse=True)
    return ranked[:50]


def _aggregate_candles(candles: List[Dict[str, float]], factor: int) -> List[Dict[str, float]]:
    if not candles or factor <= 1:
        return candles
    agg = []
    for i in range(0, len(candles), factor):
        chunk = candles[i : i + factor]
        if not chunk:
            continue
        agg.append({
            "t": chunk[0]["t"],
            "o": chunk[0]["o"],
            "h": max(c["h"] for c in chunk),
            "l": min(c["l"] for c in chunk),
            "c": chunk[-1]["c"],
            "v": sum(c["v"] for c in chunk),
        })
    return agg


def fetch_candles(symbol: str, exchange: str, raw_symbol: str, tf: str, limit: int = 120) -> List[Dict[str, float]]:
    """
    Fetches OHLCV candles in chronological order (oldest -> newest).
    Supports: 00s (1m), 5m, 15m, 1H, 4H, 1D, 1W, 1M, 1Y.
    Uses 30s-60s cache to stay polite on public APIs while keeping 00s fresh.
    """
    norm_sym = normalize_symbol(symbol)
    cache_key = (norm_sym, exchange, tf)
    ttl = 12 if tf == "00s" else (45 if tf in ("5m", "15m") else 180)
    now = now_ts()

    with STATE_LOCK:
        cached = STATE["candle_cache"].get(cache_key)
        if cached and (now - cached[0]) < ttl:
            return [dict(c) for c in cached[1]]

    candles: List[Dict[str, float]] = []

    def try_okx(okx_sym: str, bar: str, req_limit: int) -> List[Dict[str, float]]:
        url = f"https://www.okx.com/api/v5/market/candles?instId={okx_sym}&bar={bar}&limit={req_limit}"
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=8)
            if r.status_code != 200:
                return []
            rows = r.json().get("data", [])
            if not rows:
                return []
            parsed = []
            # OKX returns newest first -> reverse to chronological
            for row in reversed(rows):
                parsed.append({
                    "t": int(safe_float(row[0]) / 1000.0),
                    "o": safe_float(row[1]),
                    "h": safe_float(row[2]),
                    "l": safe_float(row[3]),
                    "c": safe_float(row[4]),
                    "v": safe_float(row[5]),
                })
            return [c for c in parsed if c["c"] > 0]
        except Exception:
            return []

    def try_gate(gate_sym: str, interval: str, req_limit: int) -> List[Dict[str, float]]:
        url = f"https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={gate_sym}&interval={interval}&limit={req_limit}"
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=8)
            if r.status_code != 200:
                return []
            rows = r.json()
            if not isinstance(rows, list):
                return []
            parsed = []
            for row in rows:
                parsed.append({
                    "t": int(safe_float(row.get("t"))),
                    "o": safe_float(row.get("o")),
                    "h": safe_float(row.get("h")),
                    "l": safe_float(row.get("l")),
                    "c": safe_float(row.get("c")),
                    "v": safe_float(row.get("v")),
                })
            parsed.sort(key=lambda x: x["t"])
            return [c for c in parsed if c["c"] > 0]
        except Exception:
            return []

    okx_bar_map = {
        "00s": ("1m", limit),
        "5m": ("5m", limit),
        "15m": ("15m", limit),
        "1H": ("1H", limit),
        "4H": ("4H", limit),
        "1D": ("1Dutc", limit),
        "1W": ("1Wutc", 104),
        "1M": ("1Mutc", 48),
        "1Y": ("1Mutc", 60),
    }
    gate_bar_map = {
        "00s": ("1m", limit),
        "5m": ("5m", limit),
        "15m": ("15m", limit),
        "1H": ("1h", limit),
        "4H": ("4h", limit),
        "1D": ("1d", limit),
        "1W": ("7d", 104),
        "1M": ("30d", 48),
        "1Y": ("30d", 60),
    }

    okx_sym = raw_symbol if exchange == "OKX" and "-SWAP" in raw_symbol else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_symbol if exchange == "GATE" and "_USDT" in raw_symbol else f"{norm_sym[:-4]}_USDT"

    if exchange == "OKX":
        bar, lim = okx_bar_map.get(tf, ("1H", limit))
        candles = try_okx(okx_sym, bar, lim)
        if not candles:
            gbar, glim = gate_bar_map.get(tf, ("1h", limit))
            candles = try_gate(gate_sym, gbar, glim)
    else:
        gbar, glim = gate_bar_map.get(tf, ("1h", limit))
        candles = try_gate(gate_sym, gbar, glim)
        if not candles:
            bar, lim = okx_bar_map.get(tf, ("1H", limit))
            candles = try_okx(okx_sym, bar, lim)

    # Fallback: synthesize 1W / 1M / 1Y from 1D if exchange returned sparse points
    if tf in ("1W", "1M", "1Y") and len(candles) < 6:
        daily = try_okx(okx_sym, "1Dutc", 300) or try_gate(gate_sym, "1d", 300)
        if daily:
            if tf == "1W":
                candles = _aggregate_candles(daily, 7)
            elif tf == "1M":
                candles = _aggregate_candles(daily, 30)
            else:
                candles = _aggregate_candles(daily, 90)  # Quarterly / Yearly macro view

    if tf == "1Y" and len(candles) >= 12:
        candles = _aggregate_candles(candles, 12) or candles

    # Update latest candle close with live ticker if available
    if candles:
        with STATE_LOCK:
            tk = STATE["last_ticker_map"].get(norm_sym)
            if tk and tk["last"] > 0:
                candles[-1]["c"] = tk["last"]
                candles[-1]["h"] = max(candles[-1]["h"], tk["last"])
                candles[-1]["l"] = min(candles[-1]["l"], tk["last"])
            STATE["candle_cache"][cache_key] = (now, [dict(c) for c in candles])
            if len(STATE["candle_cache"]) > 300:
                # Prune oldest cache entries to keep RAM < 512MB
                oldest = sorted(STATE["candle_cache"].items(), key=lambda kv: kv[1][0])[:100]
                for k, _ in oldest:
                    STATE["candle_cache"].pop(k, None)

    return candles


# ==============================================================================
# MACRO CHARTS, FEAR & GREED, INR & LIVE CRYPTO NEWS RSS
# ==============================================================================
def fetch_news_rss() -> Tuple[List[Dict[str, Any]], float]:
    articles: List[Dict[str, Any]] = []
    pos_hits = 0
    neg_hits = 0

    for source_name, rss_url in RSS_SOURCES:
        try:
            r = requests.get(rss_url, headers={"User-Agent": "CryptoAI-Bot/2.0"}, timeout=7)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            items = root.findall(".//item")[:8]
            for item in items:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                if not title:
                    continue
                low = (title + " " + desc).lower()
                b_cnt = sum(1 for w in BULLISH_KW if w in low)
                s_cnt = sum(1 for w in BEARISH_KW if w in low)
                pos_hits += b_cnt
                neg_hits += s_cnt
                sent = "BULLISH" if b_cnt > s_cnt else ("BEARISH" if s_cnt > b_cnt else "NEUTRAL")
                articles.append({
                    "source": source_name,
                    "title": title[:140],
                    "summary": desc[:220],
                    "link": link,
                    "published": pub[:25],
                    "sentiment": sent,
                })
        except Exception:
            continue

    total = pos_hits + neg_hits
    score = ((pos_hits - neg_hits) / total) if total > 0 else 0.0
    return articles[:18], round(clamp(score, -1.0, 1.0), 3)


def refresh_macro_and_news() -> None:
    btc_price = 0.0
    btc_chg = 0.0
    eth_btc = 0.036
    btc_d = 54.5
    usdt_d = 5.2
    fng_val = 52
    fng_lbl = "Neutral"
    usd_inr = 85.2

    # OKX BTC & ETH tickers for BTC price & ETH/BTC ratio
    try:
        r = requests.get("https://www.okx.com/api/v5/market/tickers?instType=SPOT", headers=HTTP_HEADERS, timeout=7)
        if r.status_code == 200:
            by_id = {x.get("instId"): x for x in r.json().get("data", [])}
            if "BTC-USDT" in by_id:
                btc_price = safe_float(by_id["BTC-USDT"].get("last"))
                op = safe_float(by_id["BTC-USDT"].get("open24h"))
                if op > 0:
                    btc_chg = ((btc_price - op) / op) * 100.0
            if "ETH-BTC" in by_id:
                eth_btc = safe_float(by_id["ETH-BTC"].get("last"), 0.036)
            elif "ETH-USDT" in by_id and btc_price > 0:
                eth_btc = safe_float(by_id["ETH-USDT"].get("last")) / btc_price
    except Exception:
        pass

    # CoinGecko Global for BTC.D & USDT.D
    try:
        r = requests.get("https://api.coingecko.com/api/v3/global", headers=HTTP_HEADERS, timeout=7)
        if r.status_code == 200:
            mcap_pct = r.json().get("data", {}).get("market_cap_percentage", {})
            if "btc" in mcap_pct:
                btc_d = round(safe_float(mcap_pct["btc"], 54.5), 2)
            if "usdt" in mcap_pct:
                usdt_d = round(safe_float(mcap_pct["usdt"], 5.2), 2)
    except Exception:
        pass

    # Alternative.me Fear & Greed
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", headers=HTTP_HEADERS, timeout=6)
        if r.status_code == 200:
            d = r.json().get("data", [{}])[0]
            fng_val = int(safe_float(d.get("value"), 52))
            fng_lbl = str(d.get("value_classification") or "Neutral")
    except Exception:
        pass

    # Live USD -> INR
    try:
        r = requests.get("https://open.er-api.com/v6/latest/USD", headers=HTTP_HEADERS, timeout=6)
        if r.status_code == 200:
            inr = safe_float(r.json().get("rates", {}).get("INR"))
            if 70.0 < inr < 110.0:
                usd_inr = round(inr, 2)
    except Exception:
        pass

    news_items, news_score = fetch_news_rss()
    news_label = "Bullish" if news_score > 0.15 else ("Bearish" if news_score < -0.15 else "Neutral")

    with STATE_LOCK:
        if btc_price > 0:
            STATE["macro"]["btc_price"] = round(btc_price, 2)
            STATE["macro"]["btc_change_24h"] = round(btc_chg, 2)
        STATE["macro"]["btc_d"] = btc_d
        STATE["macro"]["usdt_d"] = usdt_d
        STATE["macro"]["eth_btc"] = round(eth_btc, 5)
        STATE["macro"]["fear_greed_value"] = fng_val
        STATE["macro"]["fear_greed_label"] = fng_lbl
        STATE["macro"]["usd_inr"] = usd_inr
        STATE["macro"]["news_sentiment_score"] = news_score
        STATE["macro"]["news_sentiment_label"] = news_label
        STATE["macro"]["updated_ist"] = format_ist()
        if news_items:
            STATE["news"] = news_items


# ==============================================================================
# TECHNICAL INDICATORS & BMP ORDER-BLOCK DETECTION
# ==============================================================================
def calc_ema(values: np.ndarray, period: int) -> np.ndarray:
    if len(values) == 0:
        return values
    alpha = 2.0 / (period + 1.0)
    out = np.empty_like(values, dtype=np.float64)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def calc_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return rsi
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g = np.mean(gains[:period])
    avg_l = np.mean(losses[:period])
    for i in range(period, n - 1):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        if avg_l < 1e-12:
            rsi[i + 1] = 100.0
        else:
            rs = avg_g / avg_l
            rsi[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def calc_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    return calc_ema(tr, period)


def detect_bmp_zones(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    """Detects Demand & Supply BMP (Breakout/Mitigation Order-Block) zones + EMA9."""
    if len(candles) < 12:
        return {"ema9": [c["c"] for c in candles], "demand_zones": [], "supply_zones": []}

    closes = np.array([c["c"] for c in candles], dtype=np.float64)
    opens = np.array([c["o"] for c in candles], dtype=np.float64)
    highs = np.array([c["h"] for c in candles], dtype=np.float64)
    lows = np.array([c["l"] for c in candles], dtype=np.float64)
    ema9 = calc_ema(closes, 9)
    atr = calc_atr(highs, lows, closes, 14)

    demand_zones = []
    supply_zones = []
    start_idx = max(2, len(candles) - 45)

    for i in range(start_idx, len(candles) - 2):
        body = abs(closes[i + 1] - opens[i + 1])
        local_atr = max(atr[i], closes[i] * 0.002)
        # Bullish Demand Order-Block BMP
        if closes[i] < opens[i] and closes[i + 1] > opens[i + 1] and body > 1.15 * local_atr:
            demand_zones.append({
                "low": round_price(lows[i]),
                "high": round_price(max(opens[i], lows[i] + (highs[i] - lows[i]) * 0.6)),
                "idx": i,
                "label": "DEMAND BMP",
            })
        # Bearish Supply Order-Block BMP
        if closes[i] > opens[i] and closes[i + 1] < opens[i + 1] and body > 1.15 * local_atr:
            supply_zones.append({
                "low": round_price(min(opens[i], highs[i] - (highs[i] - lows[i]) * 0.6)),
                "high": round_price(highs[i]),
                "idx": i,
                "label": "SUPPLY BMP",
            })

    # Fallback structural zones from recent swing high/low if none triggered
    if not demand_zones:
        sl_idx = int(np.argmin(lows[-24:])) + max(0, len(lows) - 24)
        demand_zones.append({
            "low": round_price(lows[sl_idx]),
            "high": round_price(lows[sl_idx] * 1.006),
            "idx": sl_idx,
            "label": "DEMAND BMP",
        })
    if not supply_zones:
        sh_idx = int(np.argmax(highs[-24:])) + max(0, len(highs) - 24)
        supply_zones.append({
            "low": round_price(highs[sh_idx] * 0.994),
            "high": round_price(highs[sh_idx]),
            "idx": sh_idx,
            "label": "SUPPLY BMP",
        })

    return {
        "ema9": [round_price(float(x)) for x in ema9],
        "demand_zones": demand_zones[-2:],
        "supply_zones": supply_zones[-2:],
    }


# ==============================================================================
# 20-ML ENSEMBLE & PEER DEBATE ENGINE (10 RF + 10 ET + REGRESSORS + META-BRAIN)
# ==============================================================================
def _build_feature_matrix(
    candles_1h: List[Dict[str, float]],
    macro_bias: float,
    memory_alignment: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds features X, binary direction target y_dir, forward excursion y_move_pct,
    and optimal hold hours y_hold_hrs using an 8H intraday horizon.
    """
    n = len(candles_1h)
    opens = np.array([c["o"] for c in candles_1h], dtype=np.float64)
    highs = np.array([c["h"] for c in candles_1h], dtype=np.float64)
    lows = np.array([c["l"] for c in candles_1h], dtype=np.float64)
    closes = np.array([c["c"] for c in candles_1h], dtype=np.float64)
    vols = np.array([max(c["v"], 1.0) for c in candles_1h], dtype=np.float64)

    ema9 = calc_ema(closes, 9)
    ema21 = calc_ema(closes, 21)
    ema12 = calc_ema(closes, 12)
    ema26 = calc_ema(closes, 26)
    rsi14 = calc_rsi(closes, 14)
    atr14 = calc_atr(highs, lows, closes, 14)
    vol_sma = calc_ema(vols, 20)

    horizon = 8  # 8-hour intraday target window
    feats = []
    y_dir = []
    y_move = []
    y_hours = []

    for i in range(26, n):
        c = closes[i]
        rng = max(highs[i] - lows[i], c * 1e-6)
        r1 = (c - closes[i - 1]) / closes[i - 1]
        r3 = (c - closes[i - 3]) / closes[i - 3]
        r6 = (c - closes[i - 6]) / closes[i - 6]
        r12 = (c - closes[i - 12]) / closes[i - 12]
        d_ema9 = (c - ema9[i]) / c
        d_ema21 = (c - ema21[i]) / c
        r_norm = (rsi14[i] - 50.0) / 50.0
        atr_pct = atr14[i] / c
        v_ratio = clamp(vols[i] / max(vol_sma[i], 1.0), 0.1, 8.0)
        body_r = (c - opens[i]) / rng
        up_wick = (highs[i] - max(opens[i], c)) / rng
        lo_wick = (min(opens[i], c) - lows[i]) / rng
        hi12 = np.max(highs[i - 12 : i + 1])
        lo12 = np.min(lows[i - 12 : i + 1])
        pos12 = (c - lo12) / max(hi12 - lo12, c * 1e-6)
        macd = (ema12[i] - ema26[i]) / c

        row = [
            r1, r3, r6, r12, d_ema9, d_ema21, r_norm, atr_pct,
            v_ratio, body_r, up_wick, lo_wick, pos12, macd,
            macro_bias, memory_alignment,
        ]
        feats.append(row)

        if i + horizon < n:
            fut_slice_h = highs[i + 1 : i + 1 + horizon]
            fut_slice_l = lows[i + 1 : i + 1 + horizon]
            fut_close = closes[i + horizon]
            ret_end = (fut_close - c) / c
            up_exc = (np.max(fut_slice_h) - c) / c
            dn_exc = (c - np.min(fut_slice_l)) / c
            y_dir.append(1 if ret_end > 0.004 else 0)
            best_exc = max(up_exc, dn_exc)
            y_move.append(clamp(best_exc * 100.0, 4.0, 18.0))
            if up_exc >= dn_exc:
                peak_idx = int(np.argmax(fut_slice_h)) + 1
            else:
                peak_idx = int(np.argmin(fut_slice_l)) + 1
            y_hours.append(clamp(float(peak_idx) + 3.0, 6.0, 12.0))

    X_all = np.nan_to_num(np.array(feats, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    return X_all, np.array(y_dir), np.array(y_move), np.array(y_hours)


def match_memory_strategies(
    direction_hint: str,
    rsi_val: float,
    ema9_dist: float,
    macro: Dict[str, Any],
) -> Tuple[float, List[str]]:
    with STATE_LOCK:
        rules = list(STATE["memory_rules"])

    if not rules:
        return 0.05, ["Core EMA-9 + Order-Block Intraday Rule"]

    matched = []
    tags_active = set()
    if abs(ema9_dist) < 0.015:
        tags_active.update(["ema", "pullback", "order block"])
    if rsi_val > 62 or rsi_val < 38:
        tags_active.update(["rsi", "momentum", "divergence"])
    if macro.get("btc_d", 55) < 55:
        tags_active.add("btc.d")
    tags_active.update(["trend", "volume", "liquidity", "support", "resistance", "atr"])

    for r in reversed(rules[-180:]):
        r_bias = r.get("bias", "BOTH")
        if r_bias in (direction_hint, "BOTH"):
            kws = set(r.get("keywords", []))
            if kws & tags_active:
                matched.append(r["rule"])
        if len(matched) >= 3:
            break

    if not matched:
        matched = [rules[-1]["rule"]]

    alignment = clamp(len(matched) * 0.08, 0.05, 0.25)
    return alignment, matched


def run_20ml_analysis(
    ticker: Dict[str, Any],
    macro: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Runs 10 RandomForest + 10 ExtraTrees + Price Regressor + Time Regressor + LogisticRegression Meta-Brain
    across multi-timeframe context (15m, 1H, 4H, 1D).
    """
    sym = ticker["symbol"]
    ex = ticker["exchange"]
    raw_sym = ticker["raw_symbol"]

    c_1h = fetch_candles(sym, ex, raw_sym, "1H", limit=130)
    if len(c_1h) < 65:
        return None
    c_15m = fetch_candles(sym, ex, raw_sym, "15m", limit=80)
    c_4h = fetch_candles(sym, ex, raw_sym, "4H", limit=60)
    c_1d = fetch_candles(sym, ex, raw_sym, "1D", limit=45)

    # Multi-TF Trend Alignment
    closes_1h = np.array([c["c"] for c in c_1h], dtype=np.float64)
    highs_1h = np.array([c["h"] for c in c_1h], dtype=np.float64)
    lows_1h = np.array([c["l"] for c in c_1h], dtype=np.float64)
    ema9_1h = calc_ema(closes_1h, 9)
    ema21_1h = calc_ema(closes_1h, 21)
    rsi_1h = calc_rsi(closes_1h, 14)
    atr_1h = calc_atr(highs_1h, lows_1h, closes_1h, 14)

    tf_score = 0
    if closes_1h[-1] > ema9_1h[-1]:
        tf_score += 1
    if len(c_15m) >= 15:
        c15 = np.array([c["c"] for c in c_15m], dtype=np.float64)
        tf_score += 1 if c15[-1] > calc_ema(c15, 9)[-1] else -1
    if len(c_4h) >= 15:
        c4h = np.array([c["c"] for c in c_4h], dtype=np.float64)
        tf_score += 1 if c4h[-1] > calc_ema(c4h, 9)[-1] else -1
    if len(c_1d) >= 12:
        c1d = np.array([c["c"] for c in c_1d], dtype=np.float64)
        tf_score += 1 if c1d[-1] > calc_ema(c1d, 9)[-1] else -1

    # Macro composite bias [-0.5, +0.5]
    macro_bias = 0.0
    if macro["btc_change_24h"] > 0.5:
        macro_bias += 0.15
    elif macro["btc_change_24h"] < -1.5:
        macro_bias -= 0.15
    if macro["btc_d"] < 55.0:
        macro_bias += 0.10
    if macro["usdt_d"] < 5.5:
        macro_bias += 0.08
    if macro["eth_btc"] > 0.034:
        macro_bias += 0.07
    macro_bias += macro.get("news_sentiment_score", 0.0) * 0.20
    macro_bias += ((macro.get("fear_greed_value", 50) - 50) / 100.0) * 0.15

    hint_dir = "LONG" if tf_score >= 0 else "SHORT"
    ema9_dist = (closes_1h[-1] - ema9_1h[-1]) / closes_1h[-1]
    mem_align, matched_rules = match_memory_strategies(hint_dir, float(rsi_1h[-1]), float(ema9_dist), macro)

    X_all, y_dir, y_move, y_hours = _build_feature_matrix(c_1h, macro_bias, mem_align)
    n_labeled = len(y_dir)
    if n_labeled < 28 or len(np.unique(y_dir)) < 2:
        return None

    X_train_full = X_all[:n_labeled]
    X_live = X_all[-1:].copy()

    # Split 75% base training / 25% meta-brain calibration
    split = max(18, int(n_labeled * 0.75))
    X_base, y_base = X_train_full[:split], y_dir[:split]
    X_meta, y_meta = X_train_full[split:], y_dir[split:]

    if len(np.unique(y_base)) < 2:
        X_base, y_base = X_train_full, y_dir
        X_meta, y_meta = X_train_full[-12:], y_dir[-12:]

    scaler = StandardScaler()
    X_base_s = scaler.fit_transform(X_base)
    X_meta_s = scaler.transform(X_meta)
    X_live_s = scaler.transform(X_live)

    rf_probs_live = []
    et_probs_live = []
    meta_features_val = []

    # 10 Random Forest Models
    for i in range(10):
        clf = RandomForestClassifier(
            n_estimators=16 + (i % 4) * 2,
            max_depth=3 + (i % 4),
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=100 + i,
            n_jobs=1,
        )
        clf.fit(X_base_s, y_base)
        p_val = clf.predict_proba(X_meta_s)[:, 1]
        p_live = float(clf.predict_proba(X_live_s)[0, 1])
        meta_features_val.append(p_val)
        rf_probs_live.append(p_live)

    # 10 Extra Trees Models
    for i in range(10):
        clf = ExtraTreesClassifier(
            n_estimators=16 + (i % 4) * 2,
            max_depth=3 + (i % 4),
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=200 + i,
            n_jobs=1,
        )
        clf.fit(X_base_s, y_base)
        p_val = clf.predict_proba(X_meta_s)[:, 1]
        p_live = float(clf.predict_proba(X_live_s)[0, 1])
        meta_features_val.append(p_val)
        et_probs_live.append(p_live)

    # LogisticRegression Meta-Brain
    all_live_probs = np.array(rf_probs_live + et_probs_live).reshape(1, -1)
    if len(np.unique(y_meta)) >= 2 and len(y_meta) >= 6:
        meta_X = np.column_stack(meta_features_val)
        meta_clf = LogisticRegression(C=0.8, max_iter=300, random_state=42)
        meta_clf.fit(meta_X, y_meta)
        meta_prob_long = float(meta_clf.predict_proba(all_live_probs)[0, 1])
    else:
        meta_prob_long = float(np.mean(all_live_probs))

    # Blend Meta-Brain + Multi-TF & Macro Alignment
    raw_ensemble_long = float(np.mean(all_live_probs))
    calibrated_long = 0.65 * meta_prob_long + 0.35 * raw_ensemble_long + (tf_score * 0.025) + (macro_bias * 0.06)
    calibrated_long = clamp(calibrated_long, 0.05, 0.95)

    if calibrated_long >= 0.50:
        direction = "LONG"
        ml_score = round(calibrated_long * 100.0, 1)
        rf_agree = sum(1 for p in rf_probs_live if p >= 0.50)
        et_agree = sum(1 for p in et_probs_live if p >= 0.50)
    else:
        direction = "SHORT"
        ml_score = round((1.0 - calibrated_long) * 100.0, 1)
        rf_agree = sum(1 for p in rf_probs_live if p < 0.50)
        et_agree = sum(1 for p in et_probs_live if p < 0.50)

    if ml_score < MIN_ML_SCORE:
        return None

    # Price Regressor & Time Regressor (6H - 12H Full-Day Intraday Levels)
    X_full_s = scaler.transform(X_train_full)
    price_reg = ExtraTreesRegressor(n_estimators=20, max_depth=5, random_state=301, n_jobs=1)
    price_reg.fit(X_full_s, y_move)
    pred_move_pct = float(price_reg.predict(X_live_s)[0])

    time_reg = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=302, n_jobs=1)
    time_reg.fit(X_full_s, y_hours)
    pred_hold_hours = round(clamp(float(time_reg.predict(X_live_s)[0]), 6.0, 12.0), 1)

    # Exact Order-Block / EMA-9 Pullback Entry, Structural SL (2.0%-3.2%), Big Target (+6%-+15%)
    live_price = ticker["last"]
    atr_val = float(atr_1h[-1])
    ema9_val = float(ema9_1h[-1])
    bmp_1h = detect_bmp_zones(c_1h)
    swing_low_12h = float(np.min(lows_1h[-12:]))
    swing_high_12h = float(np.max(highs_1h[-12:]))

    if direction == "LONG":
        ob_mid = bmp_1h["demand_zones"][-1]["high"] if bmp_1h["demand_zones"] else ema9_val
        pullback_ref = 0.55 * ema9_val + 0.45 * ob_mid
        entry_price = clamp(pullback_ref, live_price * 0.985, live_price * 1.002)
        if abs(entry_price - live_price) / live_price < 0.002:
            entry_price = live_price * 0.996

        struct_sl = min(swing_low_12h * 0.998, entry_price - 1.5 * atr_val)
        sl_dist = clamp((entry_price - struct_sl) / entry_price, 0.020, 0.032)
        stop_loss = entry_price * (1.0 - sl_dist)

        atr_target_pct = (atr_val * 5.2 / entry_price) * 100.0
        tgt_pct = clamp(0.6 * pred_move_pct + 0.4 * atr_target_pct, 6.0, 15.0)
        target_price = entry_price * (1.0 + tgt_pct / 100.0)
    else:
        ob_mid = bmp_1h["supply_zones"][-1]["low"] if bmp_1h["supply_zones"] else ema9_val
        pullback_ref = 0.55 * ema9_val + 0.45 * ob_mid
        entry_price = clamp(pullback_ref, live_price * 0.998, live_price * 1.015)
        if abs(entry_price - live_price) / live_price < 0.002:
            entry_price = live_price * 1.004

        struct_sl = max(swing_high_12h * 1.002, entry_price + 1.5 * atr_val)
        sl_dist = clamp((struct_sl - entry_price) / entry_price, 0.020, 0.032)
        stop_loss = entry_price * (1.0 + sl_dist)

        atr_target_pct = (atr_val * 5.2 / entry_price) * 100.0
        tgt_pct = clamp(0.6 * pred_move_pct + 0.4 * atr_target_pct, 6.0, 15.0)
        target_price = entry_price * (1.0 - tgt_pct / 100.0)

    entry_price = round_price(entry_price)
    stop_loss = round_price(stop_loss)
    target_price = round_price(target_price)
    sl_pct = round(sl_dist * 100.0, 2)
    target_pct = round(tgt_pct, 2)
    rr_ratio = round(target_pct / max(sl_pct, 0.1), 2)

    now = now_ts()
    usd_inr = macro["usd_inr"]
    exit_ts = now + pred_hold_hours * 3600.0

    # Peer Debate & 20-ML Written Reasoning
    debate = {
        "rf_consensus": f"{rf_agree}/10 Random Forest trees voted {direction}",
        "et_consensus": f"{et_agree}/10 Extra Trees models confirmed {direction}",
        "meta_brain": f"LogisticRegression Meta-Brain calibrated {ml_score}% probability across 20 models",
        "risk_judge": f"1H ATR (${round_price(atr_val)}) & 12H Swing {'Low' if direction=='LONG' else 'High'} support a {sl_pct}% structural SL vs +{target_pct}% full-day target ({rr_ratio}:1 R:R)",
        "macro_news_judge": f"BTC.D {macro['btc_d']}% | USDT.D {macro['usdt_d']}% | ETH/BTC {macro['eth_btc']} | F&G {macro['fear_greed_value']} ({macro['fear_greed_label']}) | News: {macro['news_sentiment_label']}",
        "memory_matched": matched_rules,
    }

    reasoning_text = (
        f"20-ML Peer Debate ({rf_agree+et_agree}/20 models aligned {direction}): "
        f"{debate['rf_consensus']} and {debate['et_consensus']}. "
        f"Price Regressor projects a +{target_pct}% full-day intraday expansion over ~{pred_hold_hours}h "
        f"from the EMA-9 / {'Demand' if direction=='LONG' else 'Supply'} Order-Block pullback (${entry_price}). "
        f"Structural Stop-Loss placed safely {sl_pct}% away (${stop_loss}) beyond 12H swing structure. "
        f"Macro & News alignment: {macro['news_sentiment_label']} RSS sentiment, Fear & Greed {macro['fear_greed_value']}. "
        f"Applied learned memory rule: \"{matched_rules[0][:120]}\""
    )

    return {
        "symbol": sym,
        "raw_symbol": raw_sym,
        "exchange": ex,
        "direction": direction,
        "ml_score": ml_score,
        "rf_votes": rf_agree,
        "et_votes": et_agree,
        "live_price": round_price(live_price),
        "live_price_inr": round(live_price * usd_inr, 2),
        "change_24h": round(ticker["change_24h"], 2),
        "entry_price": entry_price,
        "entry_price_inr": round(entry_price * usd_inr, 2),
        "stop_loss": stop_loss,
        "stop_loss_inr": round(stop_loss * usd_inr, 2),
        "target_price": target_price,
        "target_price_inr": round(target_price * usd_inr, 2),
        "sl_pct": sl_pct,
        "target_pct": target_pct,
        "rr_ratio": rr_ratio,
        "hold_hours": pred_hold_hours,
        "entry_time_ist": format_ist(now),
        "exit_time_ist": format_ist(exit_ts),
        "locked_at_ts": now,
        "lock_expires_ts": now + LOCK_DURATION_SECONDS,
        "live_pnl_pct": 0.0,
        "reasoning": reasoning_text,
        "peer_debate": debate,
    }


# ==============================================================================
# 12H IMMUTABLE LOCK SCANNER & LIVE PRICE UPDATER
# ==============================================================================
def update_live_prices_only() -> None:
    """Updates ONLY live price & live PnL on 12H-locked coins without touching locked levels."""
    okx = fetch_okx_swap_tickers()
    gate = fetch_gate_futures_tickers()
    price_map: Dict[str, Dict[str, Any]] = {}
    for item in okx + gate:
        s = item["symbol"]
        if s not in price_map or item["vol_usdt"] > price_map[s]["vol_usdt"]:
            price_map[s] = item

    now = now_ts()
    with STATE_LOCK:
        usd_inr = STATE["macro"]["usd_inr"]
        for k, v in price_map.items():
            STATE["last_ticker_map"][k] = v

        kept = []
        for sig in STATE["signals"]:
            # Remove only after 12H lock expires
            if sig.get("lock_expires_ts", 0) <= now:
                continue
            tk = price_map.get(sig["symbol"])
            if tk and tk["last"] > 0:
                lp = round_price(tk["last"])
                sig["live_price"] = lp
                sig["live_price_inr"] = round(lp * usd_inr, 2)
                sig["change_24h"] = round(tk["change_24h"], 2)
                ent = safe_float(sig.get("entry_price"), lp)
                if ent > 0:
                    if sig.get("direction") == "SHORT":
                        sig["live_pnl_pct"] = round(((ent - lp) / ent) * 100.0, 2)
                    else:
                        sig["live_pnl_pct"] = round(((lp - ent) / ent) * 100.0, 2)
            kept.append(sig)
        STATE["signals"] = kept


def run_full_market_scan() -> int:
    with STATE_LOCK:
        if STATE["is_scanning"]:
            return 0
        STATE["is_scanning"] = True

    added_count = 0
    try:
        refresh_macro_and_news()
        top50 = fetch_top50_futures_gainers()
        now = now_ts()

        with STATE_LOCK:
            # Prune expired signals (>12H) and keep all active 12H-locked coins untouched
            active = [s for s in STATE["signals"] if s.get("lock_expires_ts", 0) > now]
            STATE["signals"] = active
            locked_symbols = {s["symbol"] for s in active}
            macro_snap = dict(STATE["macro"])

        # Evaluate candidates not already locked (limit scan depth so Render CPU stays snappy)
        new_candidates = []
        for ticker in top50:
            if ticker["symbol"] in locked_symbols:
                continue
            if len(locked_symbols) + len(new_candidates) >= MAX_ACTIVE_SIGNALS:
                break
            try:
                sig = run_20ml_analysis(ticker, macro_snap)
                if sig and sig["ml_score"] >= MIN_ML_SCORE:
                    new_candidates.append(sig)
                    locked_symbols.add(sig["symbol"])
            except Exception:
                continue

        if new_candidates:
            with STATE_LOCK:
                STATE["signals"].extend(new_candidates)
                STATE["signals"] = STATE["signals"][:MAX_ACTIVE_SIGNALS]
                added_count = len(new_candidates)

        update_live_prices_only()
        with STATE_LOCK:
            STATE["robot_stats"]["last_scan_utc"] = datetime.now(timezone.utc).isoformat()

        if added_count > 0:
            save_signals_to_github()

        gc.collect()
    finally:
        with STATE_LOCK:
            STATE["is_scanning"] = False
    return added_count


# ==============================================================================
# 24/7 YOUTUBE & CRYPTO NEWS STRATEGY LEARNER (GEMINI + GITHUB MEMORY)
# ==============================================================================
def fetch_youtube_candidates() -> List[Dict[str, str]]:
    videos = []
    for ch_name, ch_id in YOUTUBE_CHANNELS:
        url = f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}"
        try:
            r = requests.get(url, headers={"User-Agent": "CryptoAI-Bot/2.0"}, timeout=7)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "media": "http://search.yahoo.com/mrss/",
            }
            for entry in root.findall("atom:entry", ns)[:3]:
                title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                link_el = entry.find("atom:link", ns)
                link = link_el.attrib.get("href", "") if link_el is not None else ""
                desc = (entry.findtext("media:group/media:description", default="", namespaces=ns) or "").strip()
                if title:
                    videos.append({
                        "channel": ch_name,
                        "title": title[:140],
                        "summary": desc[:320],
                        "url": link,
                    })
        except Exception:
            continue
    return videos[:12]


def call_gemini_extract_rules(items_text: str) -> List[Dict[str, str]]:
    if not GEMINI_API_KEY:
        return []

    prompt = (
        "You are an institutional crypto futures quantitative researcher.\n"
        "Extract 3 concise, high-signal intraday futures trading rules (6H-12H hold) from the following "
        "live YouTube crypto analysis videos and crypto news headlines.\n"
        "Return ONLY valid JSON array of objects with keys: "
        '\"rule\" (max 180 chars, actionable trigger), \"bias\" (\"LONG\", \"SHORT\", or \"BOTH\"), '
        '\"source\" (short channel or news outlet name).\n\n'
        f"INPUT DATA:\n{items_text[:3500]}"
    )

    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.35, "maxOutputTokens": 500},
        }
        try:
            r = requests.post(url, json=body, timeout=14)
            if r.status_code != 200:
                continue
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            match = re.search(r"\[[\s\S]*\]", text)
            if not match:
                continue
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                with STATE_LOCK:
                    STATE["robot_stats"]["gemini_status"] = f"active ({model})"
                return [x for x in parsed if isinstance(x, dict) and x.get("rule")]
        except Exception:
            continue

    with STATE_LOCK:
        STATE["robot_stats"]["gemini_status"] = "fallback-nlp"
    return []


def run_learning_cycle() -> int:
    with STATE_LOCK:
        if STATE["is_learning"]:
            return 0
        STATE["is_learning"] = True

    learned_now = 0
    try:
        videos = fetch_youtube_candidates()
        with STATE_LOCK:
            news = list(STATE["news"])
        if not news:
            news, _ = fetch_news_rss()

        digest_lines = []
        for v in videos[:6]:
            digest_lines.append(f"[YouTube - {v['channel']}] {v['title']} :: {v['summary'][:160]}")
        for n in news[:6]:
            digest_lines.append(f"[News - {n['source']} ({n['sentiment']})] {n['title']}")

        if not digest_lines:
            return 0

        extracted = call_gemini_extract_rules("\n".join(digest_lines))

        # Deterministic fallback rule synthesis if Gemini key missing or rate-limited
        if not extracted:
            for v in videos[:2]:
                extracted.append({
                    "rule": f"Monitor {v['channel']} structure theme: '{v['title'][:95]}' with 1H EMA-9 pullback & ATR SL.",
                    "bias": _infer_bias_from_text(v["title"] + " " + v["summary"]),
                    "source": f"YT:{v['channel']}",
                })
            for n in news[:1]:
                extracted.append({
                    "rule": f"News catalyst ({n['sentiment']}): '{n['title'][:95]}' — align 6H-12H direction with BTC.D & volume.",
                    "bias": "LONG" if n["sentiment"] == "BULLISH" else ("SHORT" if n["sentiment"] == "BEARISH" else "BOTH"),
                    "source": f"RSS:{n['source']}",
                })

        utc_now = datetime.now(timezone.utc).isoformat()
        with STATE_LOCK:
            existing_ids = {r["id"] for r in STATE["memory_rules"]}
            for item in extracted:
                norm = _normalize_memory_rule({
                    "rule": item.get("rule", ""),
                    "bias": item.get("bias", "BOTH"),
                    "source": item.get("source", "Gemini-AI"),
                    "added_utc": utc_now,
                })
                if norm and norm["id"] not in existing_ids:
                    existing_ids.add(norm["id"])
                    STATE["memory_rules"].append(norm)
                    learned_now += 1
                    add_learning_log(norm["source"], "Learned Strategy Rule", norm["rule"])

            # Keep stored list capped to avoid GitHub size limits while monotonic counter grows past 232+
            if len(STATE["memory_rules"]) > MAX_MEMORY_RULES_STORED:
                STATE["memory_rules"] = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]

            STATE["robot_stats"]["total_strategies_learned"] = max(
                232,
                STATE["robot_stats"]["total_strategies_learned"] + learned_now,
            )
            STATE["robot_stats"]["youtube_videos_analyzed"] += len(videos)
            STATE["robot_stats"]["news_articles_analyzed"] += len(news)
            STATE["robot_stats"]["last_learned_utc"] = utc_now

        if learned_now > 0:
            save_memory_and_stats_to_github(learned_now)
    finally:
        with STATE_LOCK:
            STATE["is_learning"] = False
    return learned_now


# ==============================================================================
# BACKGROUND DAEMON THREADS
# ==============================================================================
def _live_price_loop() -> None:
    while True:
        time.sleep(20)
        try:
            update_live_prices_only()
        except Exception:
            pass


def _scanner_loop() -> None:
    time.sleep(3)  # Immediate background scan right after server binds port
    while True:
        try:
            run_full_market_scan()
        except Exception:
            pass
        time.sleep(720)  # Scan every 12 minutes for new >=65% worthy coins


def _learner_loop() -> None:
    time.sleep(10)
    while True:
        try:
            run_learning_cycle()
        except Exception:
            pass
        time.sleep(600)  # Learn continuously every 10 minutes 24/7


# ==============================================================================
# FASTAPI APP & ENDPOINTS
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load GitHub JSON immediately so dashboard renders without any 'Scanning...' blocker
    load_initial_github_state()
    threading.Thread(target=refresh_macro_and_news, daemon=True).start()
    threading.Thread(target=_live_price_loop, daemon=True).start()
    threading.Thread(target=_scanner_loop, daemon=True).start()
    threading.Thread(target=_learner_loop, daemon=True).start()
    yield


app = FastAPI(title="Crypto Futures 20-ML AI Trader", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_home():
    if os.path.exists("index.html"):
        return FileResponse("index.html", media_type="text/html")
    return JSONResponse({"status": "ok", "message": "Place index.html alongside app_backend.py"})


@app.get("/api/health")
def health():
    with STATE_LOCK:
        return {
            "ok": True,
            "active_signals": len(STATE["signals"]),
            "total_strategies_learned": STATE["robot_stats"]["total_strategies_learned"],
            "is_scanning": STATE["is_scanning"],
            "is_learning": STATE["is_learning"],
        }


@app.get("/api/dashboard")
def get_dashboard():
    now = now_ts()
    with STATE_LOCK:
        signals_out = []
        for s in STATE["signals"]:
            rem = max(0, int(s.get("lock_expires_ts", now) - now))
            item = dict(s)
            item["lock_remaining_sec"] = rem
            signals_out.append(item)

        return {
            "server_ist": format_ist(now),
            "macro": dict(STATE["macro"]),
            "robot_stats": dict(STATE["robot_stats"]),
            "signals": signals_out,
            "news": list(STATE["news"][:12]),
            "recent_strategies": list(reversed(STATE["memory_rules"][-8:])),
            "learning_log": list(STATE["learning_log"][:12]),
            "is_scanning": STATE["is_scanning"],
            "is_learning": STATE["is_learning"],
        }


@app.get("/api/candles")
def get_candles(
    symbol: str = Query(...),
    exchange: str = Query("OKX"),
    raw_symbol: str = Query(""),
    tf: str = Query("1H"),
):
    if tf not in TIMEFRAME_LIST:
        tf = "1H"
    candles = fetch_candles(symbol, exchange.upper(), raw_symbol, tf, limit=100)
    bmp = detect_bmp_zones(candles)
    return {
        "symbol": normalize_symbol(symbol),
        "tf": tf,
        "candles": candles,
        "ema9": bmp["ema9"],
        "demand_zones": bmp["demand_zones"],
        "supply_zones": bmp["supply_zones"],
    }


@app.post("/api/scan")
def trigger_scan():
    with STATE_LOCK:
        already = STATE["is_scanning"]
    if not already:
        threading.Thread(target=run_full_market_scan, daemon=True).start()
    return {"started": not already, "is_scanning": True}


@app.post("/api/learn")
def trigger_learn():
    with STATE_LOCK:
        already = STATE["is_learning"]
    if not already:
        threading.Thread(target=run_learning_cycle, daemon=True).start()
    return {"started": not already, "is_learning": True}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app_backend:app", host="0.0.0.0", port=port)

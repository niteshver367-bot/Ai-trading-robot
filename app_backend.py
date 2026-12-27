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
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from requests.adapters import HTTPAdapter
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

GITHUB_REPO = os.getenv("GITHUB_REPO", "niteshver367-bot/Ai-trading-robot").strip()
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip()
GITHUB_DATA_BRANCH = os.getenv("GITHUB_DATA_BRANCH", "bot-data").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

IST = timezone(timedelta(hours=5, minutes=30))
LOCK_DURATION_SECONDS = 12 * 3600
BASE_MIN_ML_SCORE = 58.0
MAX_ACTIVE_SIGNALS = 20
MAX_SCAN_CANDIDATES = 180
MAX_MEMORY_RULES_STORED = 900
MAX_MISTAKES_STORED = 250

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CryptoFuturesAI/4.1-SMC)",
    "Accept": "application/json",
}

HTTP_SESSION = requests.Session()
HTTP_SESSION.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=64))
HTTP_SESSION.mount("http://", HTTPAdapter(pool_connections=8, pool_maxsize=16))

RSS_SOURCES = [
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Decrypt", "https://decrypt.co/feed"),
]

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

STATE_LOCK = threading.RLock()
GITHUB_LOCK = threading.Lock()
BRANCH_LOCK = threading.Lock()
INIT_DONE = threading.Event()
_DATA_BRANCH_READY = False

STATE: Dict[str, Any] = {
    "signals": [],
    "memory_rules": [],
    "memory_raw_meta": {},
    "mistakes": [],
    "recent_outcomes": [],
    "scan_mode": "gainers",
    "robot_stats": {
        "total_strategies_learned": 232,
        "last_learned_utc": "",
        "last_scan_utc": "",
        "coins_scanned_universe": 0,
        "youtube_videos_analyzed": 0,
        "news_articles_analyzed": 0,
        "gemini_status": "standby",
        "github_sync_ok": bool(GITHUB_TOKEN),
        "audit_wins": 0,
        "audit_losses": 0,
        "audit_neutral": 0,
        "win_rate_pct": 0.0,
        "active_min_ml_score": BASE_MIN_ML_SCORE,
        "active_min_trees": 11,
        "accuracy_status": "CALIBRATING",
        "mistakes_count": 0,
    },
    "macro": {
        "btc_price": 0.0,
        "btc_change_24h": 0.0,
        "btc_change_2h": 0.0,
        "btc_d": 54.5,
        "usdt_d": 5.2,
        "eth_btc": 0.036,
        "fear_greed_value": 52,
        "fear_greed_label": "Neutral",
        "market_regime": "NEUTRAL",
        "usd_inr": 85.2,
        "news_sentiment_score": 0.0,
        "news_sentiment_label": "Neutral",
        "updated_ist": "",
    },
    "news": [],
    "learning_log": [],
    "seen_media_ids": [],
    "github_loaded": {
        "live_trades": False,
        "memory": False,
        "robot_stats": False,
        "mistakes": False,
    },
    "github_safe_to_write": {
        "live_trades": False,
        "memory": False,
        "robot_stats": False,
        "mistakes": False,
    },
    "github_shas": {},
    "is_scanning": False,
    "is_learning": False,
    "last_ticker_map": {},
    "candle_cache": {},
    "last_slow_macro_ts": 0.0,
    "last_news_fetch_ts": 0.0,
}


def now_ts() -> float:
    return time.time()


def now_ms() -> int:
    return int(time.time() * 1000)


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
    s = str(raw or "").upper().strip()
    s = s.split(":")[0]
    s = s.replace(".P", "").replace("/", "").replace(" ", "")
    s = s.replace("-USDT-SWAP", "USDT").replace("_USDT", "USDT").replace("-", "")
    if not s.endswith("USDT"):
        s = re.sub(r"USDT.*$", "", s) + "USDT"
    return s


def is_valid_ascii_symbol(sym: str) -> bool:
    return bool(sym) and sym.isascii() and len(sym) > 4 and sym[:-4].isalnum()


def add_learning_log(source: str, title: str, rule: str) -> None:
    with STATE_LOCK:
        STATE["learning_log"].insert(0, {
            "time_ist": format_ist(),
            "source": source,
            "title": title[:110],
            "rule": rule[:240],
        })
        STATE["learning_log"] = STATE["learning_log"][:25]


def recompute_calibration() -> None:
    with STATE_LOCK:
        rs = STATE["robot_stats"]
        wins = int(rs.get("audit_wins", 0))
        losses = int(rs.get("audit_losses", 0))
        total = wins + losses
        win_rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
        rs["win_rate_pct"] = win_rate
        rs["mistakes_count"] = len(STATE["mistakes"])

        if total < 3:
            rs["active_min_ml_score"] = BASE_MIN_ML_SCORE
            rs["active_min_trees"] = 11
            rs["accuracy_status"] = "CALIBRATING"
        elif win_rate < 55.0:
            rs["active_min_ml_score"] = 63.0
            rs["active_min_trees"] = 12
            rs["accuracy_status"] = "STRICT AUTO-FIX"
        elif win_rate < 62.0:
            rs["active_min_ml_score"] = 60.0
            rs["active_min_trees"] = 11
            rs["accuracy_status"] = "AUTO-TUNING"
        elif total < 8:
            rs["active_min_ml_score"] = 58.0
            rs["active_min_trees"] = 11
            rs["accuracy_status"] = "PROMISING (NEED 8+ TRADES)"
        else:
            rs["active_min_ml_score"] = 58.0
            rs["active_min_trees"] = 11
            rs["accuracy_status"] = "VERIFIED ACCURATE"


def _ensure_data_branch_exists() -> bool:
    global _DATA_BRANCH_READY
    with BRANCH_LOCK:
        if _DATA_BRANCH_READY or not GITHUB_TOKEN or GITHUB_DATA_BRANCH == GITHUB_BRANCH:
            _DATA_BRANCH_READY = True
            return True

        headers = {
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "CryptoAI-Bot",
        }
        try:
            chk = HTTP_SESSION.get(
                f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_DATA_BRANCH}",
                headers=headers, timeout=6,
            )
            if chk.status_code == 200:
                _DATA_BRANCH_READY = True
                return True

            main_ref = HTTP_SESSION.get(
                f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_BRANCH}",
                headers=headers, timeout=6,
            )
            if main_ref.status_code == 200:
                main_sha = main_ref.json().get("object", {}).get("sha")
                if main_sha:
                    cr = HTTP_SESSION.post(
                        f"https://api.github.com/repos/{GITHUB_REPO}/git/refs",
                        headers=headers,
                        json={"ref": f"refs/heads/{GITHUB_DATA_BRANCH}", "sha": main_sha},
                        timeout=8,
                    )
                    if cr.status_code in (200, 201, 422):
                        _DATA_BRANCH_READY = True
                        return True
        except Exception:
            pass
        return False


def _github_read_from_branch(path: str, branch: str) -> Tuple[Optional[Any], Optional[str], str]:
    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}?ref={branch}"
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    try:
        r = HTTP_SESSION.get(api_url, headers=headers, timeout=6)
        if r.status_code == 200:
            payload = r.json()
            sha = payload.get("sha")
            content_b64 = payload.get("content", "")
            if content_b64:
                decoded = base64.b64decode(content_b64).decode("utf-8", errors="replace")
                return json.loads(decoded), sha, "ok"
            dl_url = payload.get("download_url")
            if dl_url:
                r2 = HTTP_SESSION.get(dl_url, headers=headers, timeout=6)
                if r2.status_code == 200:
                    return r2.json(), sha, "ok"
        elif r.status_code == 404:
            return None, None, "not_found"
    except Exception:
        pass

    try:
        raw_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{path}"
        r = HTTP_SESSION.get(raw_url, headers={"User-Agent": "CryptoAI-Bot"}, timeout=5)
        if r.status_code == 200:
            return r.json(), None, "ok"
        if r.status_code == 404:
            return None, None, "not_found"
    except Exception:
        pass

    return None, None, "error"


def github_read_json(path: str) -> Tuple[Optional[Any], Optional[str], str]:
    data, sha, status = _github_read_from_branch(path, GITHUB_DATA_BRANCH)
    if status == "ok":
        return data, sha, status
    if status == "not_found" and GITHUB_DATA_BRANCH != GITHUB_BRANCH:
        m_data, _, m_status = _github_read_from_branch(path, GITHUB_BRANCH)
        return m_data, None, m_status
    return data, sha, status


def github_write_json(path: str, data: Any, commit_msg: str) -> bool:
    if not GITHUB_TOKEN or not _ensure_data_branch_exists():
        return False

    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "CryptoAI-Bot",
    }

    serialized = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    b64_content = base64.b64encode(serialized.encode("utf-8")).decode("ascii")

    with GITHUB_LOCK:
        for attempt in range(2):
            with STATE_LOCK:
                sha = STATE["github_shas"].get(path)

            if not sha:
                try:
                    g = HTTP_SESSION.get(f"{api_url}?ref={GITHUB_DATA_BRANCH}", headers=headers, timeout=8)
                    if g.status_code == 200:
                        sha = g.json().get("sha")
                except Exception:
                    sha = None

            body: Dict[str, Any] = {
                "message": commit_msg,
                "content": b64_content,
                "branch": GITHUB_DATA_BRANCH,
            }
            if sha:
                body["sha"] = sha

            try:
                res = HTTP_SESSION.put(api_url, headers=headers, json=body, timeout=12)
                if res.status_code in (200, 201):
                    new_sha = res.json().get("content", {}).get("sha")
                    if new_sha:
                        with STATE_LOCK:
                            STATE["github_shas"][path] = new_sha
                            STATE["robot_stats"]["github_sync_ok"] = True
                    return True
                if res.status_code == 409 and attempt == 0:
                    with STATE_LOCK:
                        STATE["github_shas"].pop(path, None)
                    continue
                return False
            except Exception:
                return False
    return False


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
        "choch", "bos", "fibonacci", "morning star", "doji",
    ]
    low = text.lower()
    found = [k for k in vocab if k in low]
    return found[:5] if found else ["momentum", "structure"]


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


def _migrate_or_validate_signal(s: Any, usd_inr: float) -> Optional[Dict[str, Any]]:
    if not isinstance(s, dict) or not s.get("symbol"):
        return None

    sym = normalize_symbol(str(s["symbol"]))
    if not is_valid_ascii_symbol(sym):
        return None

    entry_px = safe_float(s.get("entry_price") or s.get("entry") or s.get("buy_price") or s.get("open_price"))
    target_px = safe_float(s.get("target_price") or s.get("target") or s.get("tp") or s.get("take_profit"))
    sl_px = safe_float(s.get("stop_loss") or s.get("sl"))

    if entry_px <= 0 or target_px <= 0 or sl_px <= 0:
        return None

    locked_at = safe_float(s.get("locked_at_ts") or s.get("timestamp"), 0.0)
    if locked_at <= 0:
        return None

    sl_pct = safe_float(
        s.get("sl_pct") or s.get("sl_percent"),
        round(abs(entry_px - sl_px) / entry_px * 100.0, 2),
    )
    target_pct = safe_float(
        s.get("target_pct") or s.get("target_percent"),
        round(abs(target_px - entry_px) / entry_px * 100.0, 2),
    )

    if s.get("audited") and s.get("outcome_status") == "WIN" and safe_float(s.get("live_pnl_pct"), 0.0) <= 0.0:
        return None
    if sl_pct < 0.8 and not s.get("tp1_hit", False):
        return None

    hold_hrs = safe_float(s.get("hold_hours"), 8.0)
    expires_at = safe_float(s.get("lock_expires_ts"), locked_at + LOCK_DURATION_SECONDS)
    direction = str(s.get("direction") or ("LONG" if target_px > entry_px else "SHORT")).upper()
    live_px = safe_float(s.get("live_price"), entry_px)

    tp1_pct = safe_float(s.get("tp1_pct"), 6.0)
    default_tp1 = entry_px * (1.0 + tp1_pct / 100.0) if direction == "LONG" else entry_px * (1.0 - tp1_pct / 100.0)
    tp1_px = safe_float(s.get("tp1_price"), default_tp1)

    ex = str(s.get("exchange") or "OKX").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", ""):
        ex = "OKX"
    raw_sym = str(s.get("raw_symbol") or "")
    if raw_sym.lower() in ("undefined", "null", "none", ""):
        if ex == "OKX":
            raw_sym = f"{sym[:-4]}-USDT-SWAP"
        elif ex == "GATE":
            raw_sym = f"{sym[:-4]}_USDT"
        else:
            raw_sym = sym

    s["symbol"] = sym
    s["raw_symbol"] = raw_sym
    s["exchange"] = ex
    s["direction"] = direction
    s["ml_score"] = round(safe_float(s.get("ml_score"), 60.0), 1)
    s["rf_votes"] = int(safe_float(s.get("rf_votes"), 6))
    s["et_votes"] = int(safe_float(s.get("et_votes"), 6))
    s["change_24h"] = round(safe_float(s.get("change_24h") or s.get("change_24h_pct") or s.get("chg_24h"), 0.0), 2)
    s["entry_price"] = round_price(entry_px)
    s["tp1_price"] = round_price(tp1_px)
    s["tp1_price_inr"] = safe_float(s.get("tp1_price_inr"), round(tp1_px * usd_inr, 2))
    s["tp1_pct"] = round(tp1_pct, 2)
    s.setdefault("tp1_hit", False)
    s["target_price"] = round_price(target_px)
    s["stop_loss"] = round_price(sl_px)
    s["live_price"] = round_price(live_px)
    s["entry_price_inr"] = safe_float(s.get("entry_price_inr"), round(entry_px * usd_inr, 2))
    s["target_price_inr"] = safe_float(s.get("target_price_inr"), round(target_px * usd_inr, 2))
    s["stop_loss_inr"] = safe_float(s.get("stop_loss_inr"), round(sl_px * usd_inr, 2))
    s["live_price_inr"] = safe_float(s.get("live_price_inr"), round(live_px * usd_inr, 2))
    s["sl_pct"] = round(sl_pct, 2)
    s["target_pct"] = round(target_pct, 2)
    s["rr_ratio"] = safe_float(s.get("rr_ratio"), round(target_pct / max(sl_pct, 0.1), 2))
    s["hold_hours"] = hold_hrs
    s["entry_time_ist"] = str(s.get("entry_time_ist") or format_ist(locked_at))
    s["exit_time_ist"] = str(s.get("exit_time_ist") or format_ist(locked_at + hold_hrs * 3600.0))
    s["locked_at_ts"] = locked_at
    s["lock_expires_ts"] = expires_at
    s.setdefault("smc_tags", [])
    s.setdefault("scan_mode", "gainers")
    s.setdefault("setup_type", "EARLY 20% SMC")
    s.setdefault("outcome_status", "ACTIVE")
    s.setdefault("audited", False)
    s.setdefault("entry_filled", True)
    s.setdefault("live_pnl_pct", 0.0)
    return s


def load_initial_github_state() -> None:
    trades_data, trades_sha, trades_status = github_read_json("live_trades.json")
    if trades_status == "ok" and trades_data is not None:
        raw_list = trades_data if isinstance(trades_data, list) else trades_data.get("signals", trades_data.get("trades", []))
        now = now_ts()
        with STATE_LOCK:
            usd_inr = STATE["macro"]["usd_inr"]
        loaded_signals = []
        had_corrupt = False
        for raw_s in raw_list:
            migrated = _migrate_or_validate_signal(raw_s, usd_inr)
            if migrated is None:
                had_corrupt = True
                continue
            if migrated["lock_expires_ts"] > now or not migrated["audited"]:
                loaded_signals.append(migrated)
        with STATE_LOCK:
            STATE["signals"] = loaded_signals[:MAX_ACTIVE_SIGNALS]
            STATE["github_loaded"]["live_trades"] = True
            STATE["github_safe_to_write"]["live_trades"] = True
            if trades_sha:
                STATE["github_shas"]["live_trades.json"] = trades_sha
        if had_corrupt:
            threading.Thread(target=save_signals_to_github, daemon=True).start()
    elif trades_status == "not_found":
        with STATE_LOCK:
            STATE["github_safe_to_write"]["live_trades"] = True

    mem_data, mem_sha, mem_status = github_read_json("memory.json")
    if mem_status == "ok" and mem_data is not None:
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
            merged_rules = parsed_rules + [r for r in STATE["memory_rules"] if r["id"] not in seen_ids]
            STATE["memory_rules"] = merged_rules[-MAX_MEMORY_RULES_STORED:]
            STATE["memory_raw_meta"] = meta
            STATE["github_loaded"]["memory"] = True
            STATE["github_safe_to_write"]["memory"] = True
            if mem_sha:
                STATE["github_shas"]["memory.json"] = mem_sha
    elif mem_status == "not_found":
        with STATE_LOCK:
            STATE["github_safe_to_write"]["memory"] = True

    mis_data, mis_sha, mis_status = github_read_json("mistakes.json")
    if mis_status == "ok" and mis_data is not None:
        raw_mis = mis_data if isinstance(mis_data, list) else mis_data.get("mistakes", [])
        if isinstance(raw_mis, list):
            with STATE_LOCK:
                STATE["mistakes"] = [m for m in raw_mis if isinstance(m, dict)][-MAX_MISTAKES_STORED:]
                STATE["github_loaded"]["mistakes"] = True
                STATE["github_safe_to_write"]["mistakes"] = True
                if mis_sha:
                    STATE["github_shas"]["mistakes.json"] = mis_sha
    elif mis_status == "not_found":
        with STATE_LOCK:
            STATE["github_safe_to_write"]["mistakes"] = True

    stats_data, stats_sha, stats_status = github_read_json("robot_stats.json")
    if stats_status == "ok" and isinstance(stats_data, dict):
        with STATE_LOCK:
            existing_count = max(
                int(safe_float(stats_data.get("total_strategies_learned"), 0)),
                int(safe_float(stats_data.get("strategies_learned"), 0)),
                int(safe_float(stats_data.get("learned_count"), 0)),
                int(safe_float(stats_data.get("total_strategies"), 0)),
                len(STATE["memory_rules"]),
                232,
            )
            wins_val = int(safe_float(stats_data.get("audit_wins") or stats_data.get("wins"), 0))
            loss_val = int(safe_float(stats_data.get("audit_losses") or stats_data.get("losses"), 0))
            neut_val = int(safe_float(stats_data.get("audit_neutral") or stats_data.get("neutral"), 0))
            STATE["robot_stats"].update({
                "total_strategies_learned": existing_count,
                "last_learned_utc": str(stats_data.get("last_learned_utc", "")),
                "youtube_videos_analyzed": int(safe_float(stats_data.get("youtube_videos_analyzed"), 0)),
                "news_articles_analyzed": int(safe_float(stats_data.get("news_articles_analyzed"), 0)),
                "audit_wins": max(STATE["robot_stats"]["audit_wins"], wins_val),
                "audit_losses": max(STATE["robot_stats"]["audit_losses"], loss_val),
                "audit_neutral": max(STATE["robot_stats"]["audit_neutral"], neut_val),
            })
            if isinstance(stats_data.get("recent_outcomes"), list):
                STATE["recent_outcomes"] = stats_data["recent_outcomes"][-20:]
            STATE["github_loaded"]["robot_stats"] = True
            STATE["github_safe_to_write"]["robot_stats"] = True
            if stats_sha:
                STATE["github_shas"]["robot_stats.json"] = stats_sha
    elif stats_status == "not_found":
        with STATE_LOCK:
            STATE["robot_stats"]["total_strategies_learned"] = max(232, len(STATE["memory_rules"]))
            STATE["github_safe_to_write"]["robot_stats"] = True

    recompute_calibration()


def _ensure_github_loaded_before_write(key: str) -> bool:
    with STATE_LOCK:
        if STATE["github_safe_to_write"].get(key, False):
            return True
    load_initial_github_state()
    with STATE_LOCK:
        return STATE["github_safe_to_write"].get(key, False)


def save_signals_to_github() -> None:
    if not _ensure_github_loaded_before_write("live_trades"):
        return
    with STATE_LOCK:
        payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "updated_ist": format_ist(),
            "count": len(STATE["signals"]),
            "signals": STATE["signals"],
        }
    github_write_json("live_trades.json", payload, f"Update locked 12H signals ({len(payload['signals'])} active)")


def save_memory_and_stats_to_github(commit_note: str) -> None:
    can_write_mem = _ensure_github_loaded_before_write("memory")
    can_write_stats = _ensure_github_loaded_before_write("robot_stats")
    with STATE_LOCK:
        rules_to_save = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]
        stats = dict(STATE["robot_stats"])
        stats["recent_outcomes"] = list(STATE["recent_outcomes"][-20:])
        meta = dict(STATE["memory_raw_meta"])

    if can_write_mem:
        mem_payload = {
            **meta,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "total_strategies_learned": stats["total_strategies_learned"],
            "stored_count": len(rules_to_save),
            "strategies": rules_to_save,
        }
        github_write_json("memory.json", mem_payload, commit_note)
    if can_write_stats:
        github_write_json("robot_stats.json", stats, f"Stats update (WinRate: {stats['win_rate_pct']}%, Strategies: {stats['total_strategies_learned']})")


def save_audit_and_mistakes_to_github() -> None:
    can_write_mis = _ensure_github_loaded_before_write("mistakes")
    can_write_stats = _ensure_github_loaded_before_write("robot_stats")
    with STATE_LOCK:
        mistakes_copy = list(STATE["mistakes"][-MAX_MISTAKES_STORED:])
        stats = dict(STATE["robot_stats"])
        stats["recent_outcomes"] = list(STATE["recent_outcomes"][-20:])

    if can_write_mis:
        mis_payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "count": len(mistakes_copy),
            "mistakes": mistakes_copy,
        }
        github_write_json("mistakes.json", mis_payload, f"Self-audit update ({len(mistakes_copy)} mistakes logged)")
    if can_write_stats:
        github_write_json("robot_stats.json", stats, f"Audit WinRate: {stats['win_rate_pct']}% ({stats['audit_wins']}W/{stats['audit_losses']}L)")
    save_signals_to_github()


def fetch_okx_swap_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    url = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
    out = []
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        data = r.json().get("data", [])
        for row in data:
            inst = row.get("instId", "")
            if not inst.endswith("-USDT-SWAP"):
                continue
            sym = normalize_symbol(inst)
            if not is_valid_ascii_symbol(sym):
                continue
            last = safe_float(row.get("last"))
            open24 = safe_float(row.get("open24h"))
            vol_ccy = safe_float(row.get("volCcy24h"))
            if last <= 0 or open24 <= 0:
                continue
            vol_usdt = vol_ccy * last if vol_ccy > 0 else 0.0
            if vol_usdt < min_vol_usdt:
                continue
            chg_pct = ((last - open24) / open24) * 100.0
            out.append({
                "symbol": sym,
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


def fetch_gate_futures_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    url = "https://api.gateio.ws/api/v4/futures/usdt/tickers"
    out = []
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        data = r.json()
        if not isinstance(data, list):
            return out
        for row in data:
            contract = row.get("contract", "")
            if not contract.endswith("_USDT"):
                continue
            sym = normalize_symbol(contract)
            if not is_valid_ascii_symbol(sym):
                continue
            last = safe_float(row.get("last"))
            chg_pct = safe_float(row.get("change_percentage"))
            vol_usdt = safe_float(row.get("volume_24h_quote")) or safe_float(row.get("volume_24h_settle"))
            if last <= 0 or vol_usdt < min_vol_usdt:
                continue
            out.append({
                "symbol": sym,
                "raw_symbol": contract,
                "exchange": "GATE",
                "last": last,
                "change_24h": chg_pct,
                "high_24h": safe_float(row.get("high_24h"), last),
                "low_24h": safe_float(row.get("low24h"), last),
                "vol_usdt": vol_usdt,
            })
    except Exception:
        pass
    return out


def fetch_binance_futures_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
    out = []
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        data = r.json()
        if not isinstance(data, list):
            return out
        for row in data:
            raw_s = row.get("symbol", "")
            if not raw_s.endswith("USDT"):
                continue
            sym = normalize_symbol(raw_s)
            if not is_valid_ascii_symbol(sym):
                continue
            last = safe_float(row.get("lastPrice"))
            chg_pct = safe_float(row.get("priceChangePercent"))
            vol_usdt = safe_float(row.get("quoteVolume"))
            if last <= 0 or vol_usdt < min_vol_usdt:
                continue
            out.append({
                "symbol": sym,
                "raw_symbol": raw_s,
                "exchange": "BINANCE",
                "last": last,
                "change_24h": chg_pct,
                "high_24h": safe_float(row.get("highPrice"), last),
                "low_24h": safe_float(row.get("lowPrice"), last),
                "vol_usdt": vol_usdt,
            })
    except Exception:
        pass
    return out


def fetch_top_futures_universe(scan_mode: str = "gainers", market_regime: str = "NEUTRAL") -> List[Dict[str, Any]]:
    min_vol = 1_000_000.0 if scan_mode == "sniper" else 600_000.0
    okx_list = fetch_okx_swap_tickers(min_vol_usdt=min_vol)
    gate_list = fetch_gate_futures_tickers(min_vol_usdt=min_vol)
    bin_list = fetch_binance_futures_tickers(min_vol_usdt=min_vol)

    merged: Dict[str, Dict[str, Any]] = {}
    for item in okx_list + gate_list + bin_list:
        sym = item["symbol"]
        if not is_valid_ascii_symbol(sym):
            continue
        if sym not in merged or item["vol_usdt"] > merged[sym]["vol_usdt"]:
            merged[sym] = item

    with STATE_LOCK:
        for sym, item in merged.items():
            STATE["last_ticker_map"][sym] = item
        STATE["robot_stats"]["coins_scanned_universe"] = len(merged)

    all_coins = list(merged.values())

    def _early_breakout_rank(x: Dict[str, Any]) -> float:
        chg = x["change_24h"]
        liq = min(math.log10(max(x["vol_usdt"], 1.0)), 10.0) * 3.0
        hi = max(x.get("high_24h", x["last"]), x["last"])
        lo = min(x.get("low_24h", x["last"]), x["last"])
        rng_pct = ((hi - lo) / max(lo, 1e-9)) * 100.0
        if -8.5 <= chg <= 8.5:
            regime_bonus = 25.0 if (market_regime == "BEAR" and chg <= 0) or (market_regime != "BEAR" and chg >= 0) else 0.0
            return 120.0 + regime_bonus + min(rng_pct, 16.0) * 1.2 + liq
        return liq - abs(chg) * 2.0

    return sorted(all_coins, key=_early_breakout_rank, reverse=True)[:MAX_SCAN_CANDIDATES]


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


def fetch_single_live_ticker(symbol: str, exchange: str = "OKX", raw_symbol: str = "") -> Optional[float]:
    norm_sym = normalize_symbol(symbol)
    ex = str(exchange or "OKX").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", ""):
        ex = "OKX"
    raw_clean = str(raw_symbol or "")
    if raw_clean.lower() in ("undefined", "null", "none"):
        raw_clean = ""

    okx_sym = raw_clean if ex == "OKX" and "-SWAP" in raw_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_clean if ex == "GATE" and "_USDT" in raw_clean else f"{norm_sym[:-4]}_USDT"

    price = 0.0
    if ex == "BINANCE":
        try:
            r = HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={norm_sym}", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200:
                price = safe_float(r.json().get("price"))
        except Exception:
            pass
    elif ex == "OKX":
        try:
            r = HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/ticker?instId={okx_sym}", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200:
                rows = r.json().get("data", [])
                if rows:
                    price = safe_float(rows[0].get("last"))
        except Exception:
            pass

    if price <= 0 and ex == "GATE":
        try:
            r = HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/tickers?contract={gate_sym}", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200 and isinstance(r.json(), list) and r.json():
                price = safe_float(r.json()[0].get("last"))
        except Exception:
            pass

    if price <= 0:
        for fn in (
            lambda: HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/ticker?instId={okx_sym}", headers=HTTP_HEADERS, timeout=4),
            lambda: HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={norm_sym}", headers=HTTP_HEADERS, timeout=4),
            lambda: HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/tickers?contract={gate_sym}", headers=HTTP_HEADERS, timeout=4),
        ):
            try:
                r = fn()
                if r.status_code == 200:
                    j = r.json()
                    if isinstance(j, dict) and "data" in j and j["data"]:
                        price = safe_float(j["data"][0].get("last"))
                    elif isinstance(j, dict) and "price" in j:
                        price = safe_float(j.get("price"))
                    elif isinstance(j, list) and j:
                        price = safe_float(j[0].get("last"))
                    if price > 0:
                        break
            except Exception:
                continue

    if price > 0:
        with STATE_LOCK:
            cur = STATE["last_ticker_map"].get(norm_sym, {
                "symbol": norm_sym, "exchange": ex, "raw_symbol": raw_clean,
                "change_24h": 0.0, "vol_usdt": 0.0,
            })
            cur["last"] = price
            STATE["last_ticker_map"][norm_sym] = cur
            usd_inr = STATE["macro"]["usd_inr"]
            for sig in STATE["signals"]:
                if sig["symbol"] == norm_sym:
                    sig["live_price"] = round_price(price)
                    sig["live_price_inr"] = round(price * usd_inr, 2)
        return price
    return None


def fetch_candles(symbol: str, exchange: str, raw_symbol: str, tf: str, limit: int = 120) -> List[Dict[str, float]]:
    norm_sym = normalize_symbol(symbol)
    ex = str(exchange or "OKX").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", ""):
        ex = "OKX"
    raw_sym_clean = str(raw_symbol or "")
    if raw_sym_clean.lower() in ("undefined", "null", "none"):
        raw_sym_clean = ""

    cache_key = (norm_sym, ex, tf, limit)
    ttl = 1 if tf == "00s" else (2 if tf == "5m" else (5 if tf == "15m" else 15))
    now = now_ts()

    with STATE_LOCK:
        cached = STATE["candle_cache"].get(cache_key)
        if cached and (now - cached[0]) < ttl:
            out = [dict(c) for c in cached[1]]
            tk = STATE["last_ticker_map"].get(norm_sym)
            if out and tk and tk["last"] > 0:
                out[-1]["c"] = tk["last"]
                out[-1]["h"] = max(out[-1]["h"], tk["last"])
                out[-1]["l"] = min(out[-1]["l"], tk["last"])
            return out

    candles: List[Dict[str, float]] = []

    def try_okx(okx_sym: str, bar: str, req_limit: int) -> List[Dict[str, float]]:
        url = f"https://www.okx.com/api/v5/market/candles?instId={okx_sym}&bar={bar}&limit={req_limit}"
        try:
            r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=8)
            if r.status_code != 200:
                return []
            rows = r.json().get("data", [])
            if not rows:
                return []
            parsed = []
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
            r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=8)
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

    def try_binance(sym_usdt: str, interval: str, req_limit: int) -> List[Dict[str, float]]:
        url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym_usdt}&interval={interval}&limit={req_limit}"
        try:
            r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=8)
            if r.status_code != 200:
                return []
            rows = r.json()
            if not isinstance(rows, list):
                return []
            parsed = []
            for row in rows:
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

    okx_bar_map = {
        "00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit),
        "1H": ("1H", limit), "4H": ("4H", limit), "1D": ("1Dutc", limit),
        "1W": ("1Wutc", 104), "1M": ("1Mutc", 48), "1Y": ("1Mutc", 60),
    }
    gate_bar_map = {
        "00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit),
        "1H": ("1h", limit), "4H": ("4h", limit), "1D": ("1d", limit),
        "1W": ("7d", 104), "1M": ("30d", 48), "1Y": ("30d", 60),
    }
    bin_bar_map = {
        "00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit),
        "1H": ("1h", limit), "4H": ("4h", limit), "1D": ("1d", limit),
        "1W": ("1w", 104), "1M": ("1M", 48), "1Y": ("1M", 60),
    }

    okx_sym = raw_sym_clean if ex == "OKX" and "-SWAP" in raw_sym_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_sym_clean if ex == "GATE" and "_USDT" in raw_sym_clean else f"{norm_sym[:-4]}_USDT"

    if ex == "BINANCE":
        candles = (
            try_binance(norm_sym, *bin_bar_map.get(tf, ("1h", limit)))
            or try_okx(okx_sym, *okx_bar_map.get(tf, ("1H", limit)))
            or try_gate(gate_sym, *gate_bar_map.get(tf, ("1h", limit)))
        )
    elif ex == "OKX":
        candles = (
            try_okx(okx_sym, *okx_bar_map.get(tf, ("1H", limit)))
            or try_binance(norm_sym, *bin_bar_map.get(tf, ("1h", limit)))
            or try_gate(gate_sym, *gate_bar_map.get(tf, ("1h", limit)))
        )
    else:
        candles = (
            try_gate(gate_sym, *gate_bar_map.get(tf, ("1h", limit)))
            or try_binance(norm_sym, *bin_bar_map.get(tf, ("1h", limit)))
            or try_okx(okx_sym, *okx_bar_map.get(tf, ("1H", limit)))
        )

    if tf in ("1W", "1M", "1Y") and len(candles) < 6:
        daily = (
            try_okx(okx_sym, "1Dutc", 300)
            or try_binance(norm_sym, "1d", 300)
            or try_gate(gate_sym, "1d", 300)
        )
        if daily:
            if tf == "1W":
                candles = _aggregate_candles(daily, 7)
            elif tf == "1M":
                candles = _aggregate_candles(daily, 30)
            else:
                candles = _aggregate_candles(daily, 300)

    if tf == "1Y" and len(candles) >= 12:
        candles = _aggregate_candles(candles, 12) or candles

    if candles:
        with STATE_LOCK:
            tk = STATE["last_ticker_map"].get(norm_sym)
            if tk and tk["last"] > 0:
                candles[-1]["c"] = tk["last"]
                candles[-1]["h"] = max(candles[-1]["h"], tk["last"])
                candles[-1]["l"] = min(candles[-1]["l"], tk["last"])
            STATE["candle_cache"][cache_key] = (now, [dict(c) for c in candles])
            if len(STATE["candle_cache"]) > 450:
                oldest = sorted(STATE["candle_cache"].items(), key=lambda kv: kv[1][0])[:150]
                for k, _ in oldest:
                    STATE["candle_cache"].pop(k, None)

    return candles


def fetch_news_rss() -> Tuple[List[Dict[str, Any]], float]:
    articles: List[Dict[str, Any]] = []
    pos_hits = 0
    neg_hits = 0

    for source_name, rss_url in RSS_SOURCES:
        try:
            r = HTTP_SESSION.get(rss_url, headers={"User-Agent": "CryptoAI-Bot/4.1"}, timeout=7)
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
    now = now_ts()
    with STATE_LOCK:
        btc_price = STATE["macro"]["btc_price"]
        btc_chg = STATE["macro"]["btc_change_24h"]
        eth_btc = STATE["macro"]["eth_btc"]
        btc_d = STATE["macro"]["btc_d"]
        usdt_d = STATE["macro"]["usdt_d"]
        fng_val = STATE["macro"]["fear_greed_value"]
        fng_lbl = STATE["macro"]["fear_greed_label"]
        usd_inr = STATE["macro"]["usd_inr"]
        last_slow = STATE["last_slow_macro_ts"]
        last_news = STATE["last_news_fetch_ts"]
        news_score = STATE["macro"]["news_sentiment_score"]

    btc_chg_2h = 0.0
    try:
        r = HTTP_SESSION.get("https://www.okx.com/api/v5/market/tickers?instType=SPOT", headers=HTTP_HEADERS, timeout=7)
        if r.status_code == 200:
            by_id = {x.get("instId"): x for x in r.json().get("data", [])}
            if "BTC-USDT" in by_id:
                btc_price = safe_float(by_id["BTC-USDT"].get("last"), btc_price)
                op = safe_float(by_id["BTC-USDT"].get("open24h"))
                if op > 0 and btc_price > 0:
                    btc_chg = ((btc_price - op) / op) * 100.0
            if "ETH-BTC" in by_id:
                eth_btc = safe_float(by_id["ETH-BTC"].get("last"), eth_btc)
            elif "ETH-USDT" in by_id and btc_price > 0:
                eth_btc = safe_float(by_id["ETH-USDT"].get("last")) / btc_price
    except Exception:
        pass

    try:
        btc_1h = fetch_candles("BTCUSDT", "OKX", "BTC-USDT-SWAP", "1H", limit=10)
        if len(btc_1h) >= 3:
            c_now = btc_price if btc_price > 0 else btc_1h[-1]["c"]
            c_2h = btc_1h[-3]["c"]
            if c_2h > 0:
                btc_chg_2h = ((c_now - c_2h) / c_2h) * 100.0
    except Exception:
        pass

    if (now - last_slow) >= 300:
        try:
            r = HTTP_SESSION.get("https://api.coingecko.com/api/v3/global", headers=HTTP_HEADERS, timeout=7)
            if r.status_code == 200:
                mcap_pct = r.json().get("data", {}).get("market_cap_percentage", {})
                if "btc" in mcap_pct:
                    btc_d = round(safe_float(mcap_pct["btc"], btc_d), 2)
                if "usdt" in mcap_pct:
                    usdt_d = round(safe_float(mcap_pct["usdt"], usdt_d), 2)
        except Exception:
            pass

        try:
            r = HTTP_SESSION.get("https://api.alternative.me/fng/?limit=1", headers=HTTP_HEADERS, timeout=6)
            if r.status_code == 200:
                d = r.json().get("data", [{}])[0]
                fng_val = int(safe_float(d.get("value"), fng_val))
                fng_lbl = str(d.get("value_classification") or fng_lbl)
        except Exception:
            pass

        try:
            r = HTTP_SESSION.get("https://open.er-api.com/v6/latest/USD", headers=HTTP_HEADERS, timeout=6)
            if r.status_code == 200:
                inr = safe_float(r.json().get("rates", {}).get("INR"))
                if 70.0 < inr < 110.0:
                    usd_inr = round(inr, 2)
        except Exception:
            pass
        last_slow = now

    news_items: List[Dict[str, Any]] = []
    if (now - last_news) >= 300:
        news_items, news_score = fetch_news_rss()
        last_news = now

    news_label = "Bullish" if news_score > 0.15 else ("Bearish" if news_score < -0.15 else "Neutral")

    if fng_val <= 28 or usdt_d >= 6.8 or btc_chg_2h <= -0.8:
        regime = "BEAR"
    elif fng_val >= 58 and usdt_d < 6.0 and btc_chg_2h >= 0.0:
        regime = "BULL"
    else:
        regime = "NEUTRAL"

    with STATE_LOCK:
        if btc_price > 0:
            STATE["macro"]["btc_price"] = round(btc_price, 2)
            STATE["macro"]["btc_change_24h"] = round(btc_chg, 2)
        STATE["macro"]["btc_change_2h"] = round(btc_chg_2h, 2)
        STATE["macro"]["btc_d"] = btc_d
        STATE["macro"]["usdt_d"] = usdt_d
        STATE["macro"]["eth_btc"] = round(eth_btc, 5)
        STATE["macro"]["fear_greed_value"] = fng_val
        STATE["macro"]["fear_greed_label"] = fng_lbl
        STATE["macro"]["market_regime"] = regime
        STATE["macro"]["usd_inr"] = usd_inr
        STATE["macro"]["news_sentiment_score"] = news_score
        STATE["macro"]["news_sentiment_label"] = news_label
        STATE["macro"]["updated_ist"] = format_ist(now)
        STATE["last_slow_macro_ts"] = last_slow
        STATE["last_news_fetch_ts"] = last_news
        if news_items:
            STATE["news"] = news_items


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
    if len(candles) < 12:
        return {
            "ema9": [round_price(c["c"]) for c in candles],
            "demand_zones": [],
            "supply_zones": [],
        }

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
        if closes[i] < opens[i] and closes[i + 1] > opens[i + 1] and body > 1.15 * local_atr:
            demand_zones.append({
                "low": round_price(lows[i]),
                "high": round_price(max(opens[i], lows[i] + (highs[i] - lows[i]) * 0.6)),
                "idx": i,
                "label": "DEMAND OB",
            })
        if closes[i] > opens[i] and closes[i + 1] < opens[i + 1] and body > 1.15 * local_atr:
            supply_zones.append({
                "low": round_price(min(opens[i], highs[i] - (highs[i] - lows[i]) * 0.6)),
                "high": round_price(highs[i]),
                "idx": i,
                "label": "SUPPLY OB",
            })

    if not demand_zones:
        sl_idx = int(np.argmin(lows[-24:])) + max(0, len(lows) - 24)
        demand_zones.append({
            "low": round_price(lows[sl_idx]),
            "high": round_price(lows[sl_idx] * 1.006),
            "idx": sl_idx,
            "label": "DEMAND OB",
        })
    if not supply_zones:
        sh_idx = int(np.argmax(highs[-24:])) + max(0, len(highs) - 24)
        supply_zones.append({
            "low": round_price(highs[sh_idx] * 0.994),
            "high": round_price(highs[sh_idx]),
            "idx": sh_idx,
            "label": "SUPPLY OB",
        })

    return {
        "ema9": [round_price(float(x)) for x in ema9],
        "demand_zones": demand_zones[-1:],
        "supply_zones": supply_zones[-1:],
    }


def detect_smc_analysis(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    """Detects BOS, CHoCH, FVG, Sell/Buy-side Liquidity Sweeps, Fib Golden Zone, and Morning/Evening Star & Doji."""
    n = len(candles)
    if n < 20:
        return {
            "bos": [], "choch": [], "fvgs": [], "liquidity": [],
            "fib": None, "patterns": [], "bull_score": 0, "bear_score": 0,
            "bull_tags": [], "bear_tags": [],
        }

    opens = np.array([c["o"] for c in candles], dtype=np.float64)
    highs = np.array([c["h"] for c in candles], dtype=np.float64)
    lows = np.array([c["l"] for c in candles], dtype=np.float64)
    closes = np.array([c["c"] for c in candles], dtype=np.float64)

    swing_highs: List[Dict[str, Any]] = []
    swing_lows: List[Dict[str, Any]] = []
    for i in range(2, n - 2):
        if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            swing_highs.append({"idx": i, "price": float(highs[i])})
        if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            swing_lows.append({"idx": i, "price": float(lows[i])})

    bos_list: List[Dict[str, Any]] = []
    choch_list: List[Dict[str, Any]] = []
    trend: Optional[str] = None
    last_sh: Optional[Dict[str, Any]] = None
    last_sl: Optional[Dict[str, Any]] = None
    broken_sh = set()
    broken_sl = set()

    sh_map = {x["idx"]: x for x in swing_highs}
    sl_map = {x["idx"]: x for x in swing_lows}

    for i in range(2, n):
        if i - 2 in sh_map:
            last_sh = sh_map[i - 2]
        if i - 2 in sl_map:
            last_sl = sl_map[i - 2]

        if last_sh and last_sh["idx"] not in broken_sh and closes[i] > last_sh["price"]:
            broken_sh.add(last_sh["idx"])
            item = {
                "dir": "BULL",
                "price": round_price(last_sh["price"]),
                "start_idx": last_sh["idx"],
                "end_idx": i,
            }
            if trend == "BEAR":
                choch_list.append({**item, "label": "CHoCH"})
            else:
                bos_list.append({**item, "label": "BOS"})
            trend = "BULL"
        elif last_sl and last_sl["idx"] not in broken_sl and closes[i] < last_sl["price"]:
            broken_sl.add(last_sl["idx"])
            item = {
                "dir": "BEAR",
                "price": round_price(last_sl["price"]),
                "start_idx": last_sl["idx"],
                "end_idx": i,
            }
            if trend == "BULL":
                choch_list.append({**item, "label": "CHoCH"})
            else:
                bos_list.append({**item, "label": "BOS"})
            trend = "BEAR"

    # Unmitigated Fair Value Gaps (FVG)
    fvgs: List[Dict[str, Any]] = []
    fvg_start = max(1, n - 40)
    for i in range(fvg_start, n - 2):
        if lows[i + 2] > highs[i] and (lows[i + 2] - highs[i]) / max(closes[i + 1], 1e-9) >= 0.0015:
            mitigated = any(closes[j] < highs[i] for j in range(i + 3, n))
            if not mitigated:
                fvgs.append({
                    "dir": "BULL",
                    "low": round_price(float(highs[i])),
                    "high": round_price(float(lows[i + 2])),
                    "idx": i + 1,
                    "label": "FVG",
                })
        elif highs[i + 2] < lows[i] and (lows[i] - highs[i + 2]) / max(closes[i + 1], 1e-9) >= 0.0015:
            mitigated = any(closes[j] > lows[i] for j in range(i + 3, n))
            if not mitigated:
                fvgs.append({
                    "dir": "BEAR",
                    "low": round_price(float(highs[i + 2])),
                    "high": round_price(float(lows[i])),
                    "idx": i + 1,
                    "label": "FVG",
                })

    # Liquidity Sweeps (SSL below swing low, BSL above swing high)
    liquidity: List[Dict[str, Any]] = []
    recent_start = max(0, n - 25)
    for sl in swing_lows[-4:]:
        if sl["idx"] < n - 3:
            for j in range(max(sl["idx"] + 1, recent_start), n):
                if lows[j] < sl["price"] and closes[j] > sl["price"]:
                    liquidity.append({
                        "dir": "BULL",
                        "price": round_price(sl["price"]),
                        "start_idx": sl["idx"],
                        "end_idx": j,
                        "label": "Sell-side Liq",
                    })
                    break
    for sh in swing_highs[-4:]:
        if sh["idx"] < n - 3:
            for j in range(max(sh["idx"] + 1, recent_start), n):
                if highs[j] > sh["price"] and closes[j] < sh["price"]:
                    liquidity.append({
                        "dir": "BEAR",
                        "price": round_price(sh["price"]),
                        "start_idx": sh["idx"],
                        "end_idx": j,
                        "label": "Buy-side Liq",
                    })
                    break

    # Fibonacci Retracement (0.382 / 0.5 / 0.618 Golden Zone) on last 45 candles
    look = min(45, n)
    sub_h = highs[-look:]
    sub_l = lows[-look:]
    idx_hi = int(np.argmax(sub_h)) + (n - look)
    idx_lo = int(np.argmin(sub_l)) + (n - look)
    hi_val = float(highs[idx_hi])
    lo_val = float(lows[idx_lo])
    rng_val = max(hi_val - lo_val, 1e-9)
    latest_c = float(closes[-1])

    if idx_lo < idx_hi:
        fib_dir = "BULL"
        f382 = round_price(hi_val - 0.382 * rng_val)
        f500 = round_price(hi_val - 0.500 * rng_val)
        f618 = round_price(hi_val - 0.618 * rng_val)
        in_golden = (f618 * 0.996 <= latest_c <= f382 * 1.004)
    else:
        fib_dir = "BEAR"
        f382 = round_price(lo_val + 0.382 * rng_val)
        f500 = round_price(lo_val + 0.500 * rng_val)
        f618 = round_price(lo_val + 0.618 * rng_val)
        in_golden = (f382 * 0.996 <= latest_c <= f618 * 1.004)

    fib_obj = {
        "dir": fib_dir,
        "high": round_price(hi_val),
        "low": round_price(lo_val),
        "f382": f382,
        "f500": f500,
        "f618": f618,
        "in_golden": in_golden,
    }

    # Candlestick Reversal Patterns (Morning Star, Evening Star, Doji) in last 10 bars
    patterns: List[Dict[str, Any]] = []
    for i in range(max(2, n - 10), n):
        b0_body = abs(closes[i - 2] - opens[i - 2])
        b0_rng = max(highs[i - 2] - lows[i - 2], 1e-9)
        b1_body = abs(closes[i - 1] - opens[i - 1])
        b_curr_body = abs(closes[i] - opens[i])
        b_curr_rng = max(highs[i] - lows[i], 1e-9)

        # Morning Star
        if (
            closes[i - 2] < opens[i - 2]
            and b0_body >= 0.45 * b0_rng
            and b1_body <= 0.40 * b0_body
            and closes[i] > opens[i]
            and closes[i] >= (opens[i - 2] + closes[i - 2]) / 2.0
        ):
            patterns.append({"idx": i, "price": round_price(float(lows[i - 1])), "label": "Morning Star", "dir": "BULL"})
        # Evening Star
        elif (
            closes[i - 2] > opens[i - 2]
            and b0_body >= 0.45 * b0_rng
            and b1_body <= 0.40 * b0_body
            and closes[i] < opens[i]
            and closes[i] <= (opens[i - 2] + closes[i - 2]) / 2.0
        ):
            patterns.append({"idx": i, "price": round_price(float(highs[i - 1])), "label": "Evening Star", "dir": "BEAR"})
        # Doji at extreme
        elif b_curr_body <= 0.14 * b_curr_rng:
            pos = (closes[i] - lo_val) / rng_val
            if pos >= 0.75:
                patterns.append({"idx": i, "price": round_price(float(highs[i])), "label": "Doji Bearish", "dir": "BEAR"})
            elif pos <= 0.25:
                patterns.append({"idx": i, "price": round_price(float(lows[i])), "label": "Doji Bullish", "dir": "BULL"})

    bull_tags: List[str] = []
    bear_tags: List[str] = []
    if any(b["dir"] == "BULL" for b in bos_list[-2:]):
        bull_tags.append("BOS")
    if any(c["dir"] == "BULL" for c in choch_list[-2:]):
        bull_tags.append("CHoCH")
    if any(l["dir"] == "BULL" for l in liquidity[-2:]):
        bull_tags.append("SSL Sweep")
    if any(f["dir"] == "BULL" for f in fvgs[-2:]):
        bull_tags.append("Bull FVG")
    if fib_dir == "BULL" and in_golden:
        bull_tags.append("Fib 0.5-0.618")
    for p in patterns[-2:]:
        if p["dir"] == "BULL" and p["label"] not in bull_tags:
            bull_tags.append(p["label"])

    if any(b["dir"] == "BEAR" for b in bos_list[-2:]):
        bear_tags.append("BOS")
    if any(c["dir"] == "BEAR" for c in choch_list[-2:]):
        bear_tags.append("CHoCH")
    if any(l["dir"] == "BEAR" for l in liquidity[-2:]):
        bear_tags.append("BSL Sweep")
    if any(f["dir"] == "BEAR" for f in fvgs[-2:]):
        bear_tags.append("Bear FVG")
    if fib_dir == "BEAR" and in_golden:
        bear_tags.append("Fib 0.5-0.618")
    for p in patterns[-2:]:
        if p["dir"] == "BEAR" and p["label"] not in bear_tags:
            bear_tags.append(p["label"])

    return {
        "bos": bos_list[-2:],
        "choch": choch_list[-2:],
        "fvgs": fvgs[-3:],
        "liquidity": liquidity[-2:],
        "fib": fib_obj,
        "patterns": patterns[-3:],
        "bull_score": len(bull_tags),
        "bear_score": len(bear_tags),
        "bull_tags": bull_tags[:4],
        "bear_tags": bear_tags[:4],
    }


def _triple_barrier_label(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    idx: int,
    horizon: int,
    direction: str,
    tp_pct: float,
    sl_pct: float,
) -> Tuple[int, float, float]:
    entry = closes[idx]
    up_max = 0.0
    dn_max = 0.0
    best_hr = 8.0

    for k in range(1, horizon + 1):
        h = highs[idx + k]
        l = lows[idx + k]
        up_ret = (h - entry) / entry
        dn_ret = (entry - l) / entry
        if up_ret > up_max:
            up_max = up_ret
            if direction == "LONG":
                best_hr = float(k)
        if dn_ret > dn_max:
            dn_max = dn_ret
            if direction == "SHORT":
                best_hr = float(k)

        if direction == "LONG":
            if l <= entry * (1.0 - sl_pct):
                return 0, clamp(up_max * 100.0, 2.0, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)
            if h >= entry * (1.0 + tp_pct):
                return 1, clamp(up_max * 100.0, 5.0, 22.0), clamp(float(k) + 1.0, 6.0, 12.0)
        else:
            if h >= entry * (1.0 + sl_pct):
                return 0, clamp(dn_max * 100.0, 2.0, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)
            if l <= entry * (1.0 - tp_pct):
                return 1, clamp(dn_max * 100.0, 5.0, 22.0), clamp(float(k) + 1.0, 6.0, 12.0)

    end_ret = (closes[idx + horizon] - entry) / entry
    if direction == "LONG":
        lbl = 1 if end_ret >= tp_pct * 0.50 else 0
        move = up_max * 100.0
    else:
        lbl = 1 if end_ret <= -tp_pct * 0.50 else 0
        move = dn_max * 100.0
    return lbl, clamp(move, 3.0, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)


def _build_feature_matrix(
    candles_closed: List[Dict[str, float]],
    direction: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    n = len(candles_closed)
    opens = np.array([c["o"] for c in candles_closed], dtype=np.float64)
    highs = np.array([c["h"] for c in candles_closed], dtype=np.float64)
    lows = np.array([c["l"] for c in candles_closed], dtype=np.float64)
    closes = np.array([c["c"] for c in candles_closed], dtype=np.float64)
    vols = np.array([max(c["v"], 1.0) for c in candles_closed], dtype=np.float64)

    ema9 = calc_ema(closes, 9)
    ema21 = calc_ema(closes, 21)
    ema50 = calc_ema(closes, 50)
    ema12 = calc_ema(closes, 12)
    ema26 = calc_ema(closes, 26)
    rsi14 = calc_rsi(closes, 14)
    atr14 = calc_atr(highs, lows, closes, 14)
    vol_sma = calc_ema(vols, 20)

    med_atr_pct = float(np.median(atr14[35:] / np.maximum(closes[35:], 1e-9)))
    tb_tp = clamp(med_atr_pct * 3.5, 0.045, 0.080)
    tb_sl = clamp(med_atr_pct * 2.0, 0.022, 0.036)

    horizon = 14
    feats = []
    y_win = []
    y_move = []
    y_hours = []

    for i in range(35, n):
        c = closes[i]
        rng = max(highs[i] - lows[i], c * 1e-6)
        r1 = (c - closes[i - 1]) / closes[i - 1]
        r3 = (c - closes[i - 3]) / closes[i - 3]
        r6 = (c - closes[i - 6]) / closes[i - 6]
        r12 = (c - closes[i - 12]) / closes[i - 12]
        d_ema9 = (c - ema9[i]) / c
        d_ema21 = (c - ema21[i]) / c
        d_ema50 = (c - ema50[i]) / c
        r_norm = (rsi14[i] - 50.0) / 50.0
        atr_pct = atr14[i] / c
        v_ratio = clamp(vols[i] / max(vol_sma[i], 1.0), 0.1, 8.0)
        body_r = (c - opens[i]) / rng
        up_wick = (highs[i] - max(opens[i], c)) / rng
        lo_wick = (min(opens[i], c) - lows[i]) / rng
        hi24 = np.max(highs[i - 24 : i + 1])
        lo24 = np.min(lows[i - 24 : i + 1])
        pos24 = (c - lo24) / max(hi24 - lo24, c * 1e-6)
        macd = (ema12[i] - ema26[i]) / c

        row = [
            r1, r3, r6, r12, d_ema9, d_ema21, d_ema50, r_norm, atr_pct,
            v_ratio, body_r, up_wick, lo_wick, pos24, macd,
        ]
        feats.append(row)

        if i + horizon < n:
            lbl, mv, hr = _triple_barrier_label(highs, lows, closes, i, horizon, direction, tb_tp, tb_sl)
            y_win.append(lbl)
            y_move.append(mv)
            y_hours.append(hr)

    X_all = np.nan_to_num(np.array(feats, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    return X_all, np.array(y_win), np.array(y_move), np.array(y_hours), tb_tp, tb_sl


def match_memory_strategies(
    direction_hint: str,
    rsi_val: float,
    ema9_dist: float,
    macro: Dict[str, Any],
) -> Tuple[float, List[str]]:
    with STATE_LOCK:
        rules = list(STATE["memory_rules"])

    if not rules:
        return 0.02, ["SMC CHoCH/BOS + FVG + Fib Golden Zone + Morning/Evening Star Rule"]

    matched = []
    tags_active = {"choch", "bos", "fvg", "fibonacci", "order block", "liquidity"}
    if abs(ema9_dist) < 0.02:
        tags_active.update(["ema", "pullback", "vwap"])
    if rsi_val > 58 or rsi_val < 42:
        tags_active.update(["rsi", "momentum", "divergence"])
    if macro.get("btc_d", 55) < 55:
        tags_active.add("btc.d")
    if macro.get("usdt_d", 5.5) < 5.3:
        tags_active.add("usdt.d")

    for r in reversed(rules[-200:]):
        r_bias = r.get("bias", "BOTH")
        if r_bias in (direction_hint, "BOTH"):
            kws = set(r.get("keywords", []))
            if kws & tags_active:
                matched.append(r["rule"])
        if len(matched) >= 3:
            break

    if not matched:
        matched = [rules[-1]["rule"]]

    alignment = clamp(len(matched) * 0.015, 0.01, 0.045)
    return alignment, matched


def run_20ml_analysis(
    ticker: Dict[str, Any],
    macro: Dict[str, Any],
    scan_mode: str = "gainers",
) -> Optional[Dict[str, Any]]:
    sym = ticker["symbol"]
    ex = ticker["exchange"]
    raw_sym = ticker["raw_symbol"]
    chg24 = ticker["change_24h"]
    is_sniper = (scan_mode == "sniper")

    # Soft filter (pehle hard 8.5% tha) - strong gainers bhi allow
    max_allowed_chg = 18.0 if is_sniper else 15.5
    if abs(chg24) > max_allowed_chg:
        return None

    c_1h_all = fetch_candles(sym, ex, raw_sym, "1H", limit=200)
    c_15m_all = fetch_candles(sym, ex, raw_sym, "15m", limit=100)
    if len(c_1h_all) < 90 or len(c_15m_all) < 30:
        return None

    c_1h = c_1h_all[:-1]
    c_15m = c_15m_all[:-1]
    live_15m_bar = c_15m_all[-1]

    c_4h_all = fetch_candles(sym, ex, raw_sym, "4H", limit=50)
    bull_4h = True
    bear_4h = True
    if len(c_4h_all) >= 14:
        c_4h = c_4h_all[:-1]
        c4h_closes = np.array([c["c"] for c in c_4h], dtype=np.float64)
        ema9_4h = float(calc_ema(c4h_closes, 9)[-1])
        ema21_4h = float(calc_ema(c4h_closes, 21)[-1])
        bull_4h = c4h_closes[-1] >= ema9_4h * 0.995 and ema9_4h >= ema21_4h * 0.994
        bear_4h = c4h_closes[-1] <= ema9_4h * 1.005 and ema9_4h <= ema21_4h * 1.006
    elif is_sniper:
        return None

    closes_1h = np.array([c["c"] for c in c_1h], dtype=np.float64)
    highs_1h = np.array([c["h"] for c in c_1h], dtype=np.float64)
    lows_1h = np.array([c["l"] for c in c_1h], dtype=np.float64)
    vols_1h = np.array([max(c["v"], 1.0) for c in c_1h], dtype=np.float64)

    ema9_1h = calc_ema(closes_1h, 9)
    ema21_1h = calc_ema(closes_1h, 21)
    ema12_1h = calc_ema(closes_1h, 12)
    ema26_1h = calc_ema(closes_1h, 26)
    rsi_1h = calc_rsi(closes_1h, 14)
    atr_1h = calc_atr(highs_1h, lows_1h, closes_1h, 14)
    vol_sma_1h = calc_ema(vols_1h, 20)

    live_price = ticker["last"]
    latest_close = float(closes_1h[-1])
    latest_rsi = float(rsi_1h[-1])
    latest_ema9 = float(ema9_1h[-1])
    latest_ema21 = float(ema21_1h[-1])
    macd_bull = float(ema12_1h[-1]) > float(ema26_1h[-1])
    dist_ema21 = (live_price - latest_ema21) / latest_ema21
    dist_ema9 = (live_price - latest_ema9) / latest_ema9
    vol_surge = vols_1h[-1] >= 1.25 * max(vol_sma_1h[-1], 1.0)
    atr_pct = float(atr_1h[-1]) / max(live_price, 1e-9)

    hi24 = float(np.max(highs_1h[-24:]))
    lo24 = float(np.min(lows_1h[-24:]))
    pos24 = (live_price - lo24) / max(hi24 - lo24, live_price * 1e-6)

    last_15m = c_15m[-1]
    prev_15m = c_15m[-2]
    c15_closes = np.array([c["c"] for c in c_15m], dtype=np.float64)
    ema9_15m = float(calc_ema(c15_closes, 9)[-1])

    live_15m_open = safe_float(live_15m_bar.get("o"), live_price)
    live_15m_ok_long = live_price >= live_15m_open * 0.997
    live_15m_ok_short = live_price <= live_15m_open * 1.003

    smc_15m = detect_smc_analysis(c_15m)
    smc_1h = detect_smc_analysis(c_1h[-70:])

    btc_2h = macro.get("btc_change_2h", 0.0)
    regime = macro.get("market_regime", "NEUTRAL")
    is_bear_regime = (regime == "BEAR")

    candidate_dir = None

    bull_15m = (
        last_15m["c"] > last_15m["o"]
        and last_15m["c"] >= ema9_15m * 0.997
        and last_15m["l"] >= prev_15m["l"] * 0.993
        and live_15m_ok_long
    )
    bear_15m = (
        last_15m["c"] < last_15m["o"]
        and last_15m["c"] <= ema9_15m * 1.003
        and last_15m["h"] <= prev_15m["h"] * 1.007
        and live_15m_ok_short
    )

    bull_smc_strong = (smc_15m["bull_score"] + smc_1h["bull_score"]) >= 2
    bear_smc_strong = (smc_15m["bear_score"] + smc_1h["bear_score"]) >= 2

    if (
        (not is_bear_regime or bull_smc_strong or (bull_4h and macd_bull))
        and (not is_sniper or bull_4h)
        and (macd_bull or bull_smc_strong)
        and latest_close > latest_ema21 * 0.988
        and bull_15m
        and 34.0 <= latest_rsi <= 72.0
        and 0.12 <= pos24 <= 0.88
        and -0.040 <= dist_ema21 <= 0.065
        and btc_2h > -1.2
    ):
        candidate_dir = "LONG"
    elif (
        (not is_sniper or bear_4h)
        and (not macd_bull or bear_smc_strong)
        and latest_close < latest_ema21 * 1.012
        and bear_15m
        and 28.0 <= latest_rsi <= 66.0
        and 0.12 <= pos24 <= 0.88
        and -0.065 <= dist_ema21 <= 0.040
        and btc_2h < 1.0
    ):
        candidate_dir = "SHORT"

    if not candidate_dir:
        return None

    smc_tags = []
    if candidate_dir == "LONG":
        for t in smc_15m["bull_tags"] + smc_1h["bull_tags"]:
            if t not in smc_tags:
                smc_tags.append(t)
    else:
        for t in smc_15m["bear_tags"] + smc_1h["bear_tags"]:
            if t not in smc_tags:
                smc_tags.append(t)
    smc_tags = smc_tags[:5]

    if is_sniper and len(smc_tags) < 1:
        return None

    now = now_ts()
    with STATE_LOCK:
        req_score = float(STATE["robot_stats"].get("active_min_ml_score", BASE_MIN_ML_SCORE))
        req_trees = int(STATE["robot_stats"].get("active_min_trees", 11))
        recent_outcomes = list(STATE["recent_outcomes"][-6:])

    if is_sniper:
        req_score = max(req_score, 61.0)
        req_trees = max(req_trees, 12)
    if is_bear_regime and candidate_dir == "LONG":
        req_score = max(req_score, 64.0)

    dir_outcomes = [o for o in recent_outcomes if o.get("direction") == candidate_dir and (now - o.get("ts", 0)) < 6 * 3600]
    if len(dir_outcomes) >= 2 and all(o.get("outcome") == "LOSS" for o in dir_outcomes[-2:]):
        req_score = min(67.0, req_score + 3.5)

    # ========== SMART ENTRY ==========
    bmp_1h = detect_bmp_zones(c_1h)
    fib_info = smc_15m.get("fib") or {}

    if candidate_dir == "LONG":
        demand = bmp_1h["demand_zones"][-1] if bmp_1h["demand_zones"] else None
        candidates_entry = [latest_ema9]
        if demand:
            candidates_entry.append(demand["high"])
        if fib_info.get("f500"):
            candidates_entry.append(float(fib_info["f500"]))
        if fib_info.get("f618"):
            candidates_entry.append(float(fib_info["f618"]))
        ideal_entry = max(min(candidates_entry), live_price * 0.965)
        ideal_entry = 0.58 * ideal_entry + 0.42 * live_price
    else:
        supply = bmp_1h["supply_zones"][-1] if bmp_1h["supply_zones"] else None
        candidates_entry = [latest_ema9]
        if supply:
            candidates_entry.append(supply["low"])
        if fib_info.get("f500"):
            candidates_entry.append(float(fib_info["f500"]))
        if fib_info.get("f382"):
            candidates_entry.append(float(fib_info["f382"]))
        ideal_entry = min(max(candidates_entry), live_price * 1.035)
        ideal_entry = 0.58 * ideal_entry + 0.42 * live_price

    ideal_entry = round_price(ideal_entry)
    dist_from_ideal = abs(live_price - ideal_entry) / max(live_price, 1e-9)
    max_extension = 0.017 if is_sniper else 0.027

    entry_filled = True
    entry_price = live_price

    if dist_from_ideal > max_extension:
        entry_filled = False
        entry_price = ideal_entry
        if dist_from_ideal > 0.048:
            return None

    # ========== ML Ensemble ==========
    X_all, y_win, y_move, y_hours, tb_tp, tb_sl = _build_feature_matrix(c_1h, candidate_dir)
    n_labeled = len(y_win)
    if n_labeled < 34 or len(np.unique(y_win)) < 2:
        return None

    X_train_full = X_all[:n_labeled]
    X_live = X_all[-1:].copy()

    purge = 10
    split = max(24, int(n_labeled * 0.72))
    base_end = max(18, split - purge)
    X_base, y_base = X_train_full[:base_end], y_win[:base_end]
    X_meta, y_meta = X_train_full[split:], y_win[split:]

    if len(np.unique(y_base)) < 2:
        return None

    scaler = StandardScaler()
    X_base_s = scaler.fit_transform(X_base)
    X_meta_s = scaler.transform(X_meta)
    X_live_s = scaler.transform(X_live)

    rf_probs_live = []
    et_probs_live = []
    meta_features_val = []

    for i in range(10):
        clf = RandomForestClassifier(
            n_estimators=18 + (i % 4) * 2, max_depth=3 + (i % 4),
            min_samples_leaf=3, max_features="sqrt", class_weight="balanced",
            random_state=100 + i, n_jobs=1,
        )
        clf.fit(X_base_s, y_base)
        meta_features_val.append(clf.predict_proba(X_meta_s)[:, 1])
        rf_probs_live.append(float(clf.predict_proba(X_live_s)[0, 1]))

    for i in range(10):
        clf = ExtraTreesClassifier(
            n_estimators=18 + (i % 4) * 2, max_depth=3 + (i % 4),
            min_samples_leaf=3, max_features="sqrt", class_weight="balanced",
            random_state=200 + i, n_jobs=1,
        )
        clf.fit(X_base_s, y_base)
        meta_features_val.append(clf.predict_proba(X_meta_s)[:, 1])
        et_probs_live.append(float(clf.predict_proba(X_live_s)[0, 1]))

    all_live_probs = np.array(rf_probs_live + et_probs_live).reshape(1, -1)
    if len(np.unique(y_meta)) >= 2 and len(y_meta) >= 8:
        meta_clf = LogisticRegression(C=0.55, max_iter=400, class_weight="balanced", random_state=42)
        meta_clf.fit(np.column_stack(meta_features_val), y_meta)
        meta_prob_win = float(meta_clf.predict_proba(all_live_probs)[0, 1])
    else:
        meta_prob_win = float(np.mean(all_live_probs))

    raw_ensemble_win = float(np.mean(all_live_probs))
    proximity_bonus = clamp(0.035 - dist_from_ideal * 1.15, 0.0, 0.035)
    smc_bonus = clamp(len(smc_tags) * 0.012, 0.0, 0.05)
    vol_bonus = 0.018 if vol_surge else 0.0

    macro_bias = 0.0
    if macro["btc_change_24h"] > 0.4: macro_bias += 0.12
    elif macro["btc_change_24h"] < -1.2: macro_bias -= 0.14
    if macro["btc_d"] < 54.5: macro_bias += 0.09
    if macro["usdt_d"] < 5.4: macro_bias += 0.07
    elif macro["usdt_d"] >= 6.8: macro_bias -= 0.22
    macro_bias += macro.get("news_sentiment_score", 0.0) * 0.18
    macro_bias += ((macro.get("fear_greed_value", 50) - 50) / 100.0) * 0.22

    mem_align, matched_rules = match_memory_strategies(candidate_dir, latest_rsi, dist_ema9, macro)
    regime_adj = 0.035 if (is_bear_regime and candidate_dir == "SHORT") else (-0.045 if (is_bear_regime and candidate_dir == "LONG") else 0.0)
    dir_macro_adj = macro_bias * 0.07 if candidate_dir == "LONG" else -macro_bias * 0.07

    calibrated_win = clamp(
        0.55 * meta_prob_win + 0.45 * raw_ensemble_win + dir_macro_adj + mem_align + regime_adj + smc_bonus + proximity_bonus + vol_bonus,
        0.05, 0.95
    )
    ml_score = round(calibrated_win * 100.0, 1)

    tree_cut = 0.48 if is_sniper else 0.46
    rf_agree = sum(1 for p in rf_probs_live if p >= tree_cut)
    et_agree = sum(1 for p in et_probs_live if p >= tree_cut)

    if ml_score < req_score or (rf_agree + et_agree) < req_trees:
        return None

    X_full_s = scaler.transform(X_train_full)
    win_mask = y_win == 1
    X_reg = X_full_s[win_mask] if int(np.sum(win_mask)) >= 8 else X_full_s
    y_hr_reg = y_hours[win_mask] if int(np.sum(win_mask)) >= 8 else y_hours
    time_reg = RandomForestRegressor(n_estimators=22, max_depth=4, random_state=302, n_jobs=1)
    time_reg.fit(X_reg, y_hr_reg)
    pred_hold_hours = round(clamp(float(time_reg.predict(X_live_s)[0]), 6.5, 11.5), 1)

    # ========== DYNAMIC SL + TP ==========
    atr_val = float(atr_1h[-1])
    swing_low_12h = float(np.min(lows_1h[-14:]))
    swing_high_12h = float(np.max(highs_1h[-14:]))

    base_tp_pct = clamp(atr_pct * 100 * 4.3, 13.0, 26.5)
    if len(smc_tags) >= 3:
        base_tp_pct = min(base_tp_pct + 3.0, 28.0)
    if vol_surge:
        base_tp_pct = min(base_tp_pct + 2.0, 28.0)

    target_pct = round(clamp(base_tp_pct, 14.0, 28.0), 1)
    tp1_pct = round(clamp(target_pct * 0.33, 5.0, 8.8), 2)

    sl_lo = max(0.017, tb_sl * 0.88)
    sl_hi = min(0.037, tb_sl * 1.22)

    if candidate_dir == "LONG":
        struct_sl = min(swing_low_12h * 0.997, entry_price - 1.6 * atr_val)
        if bmp_1h["demand_zones"]:
            struct_sl = min(struct_sl, bmp_1h["demand_zones"][-1]["low"] * 0.998)
        sl_dist = clamp((entry_price - struct_sl) / entry_price, sl_lo, sl_hi)
        stop_loss = entry_price * (1.0 - sl_dist)
        tp1_price = entry_price * (1.0 + tp1_pct / 100.0)
        target_price = entry_price * (1.0 + target_pct / 100.0)
    else:
        struct_sl = max(swing_high_12h * 1.003, entry_price + 1.6 * atr_val)
        if bmp_1h["supply_zones"]:
            struct_sl = max(struct_sl, bmp_1h["supply_zones"][-1]["high"] * 1.002)
        sl_dist = clamp((struct_sl - entry_price) / entry_price, sl_lo, sl_hi)
        stop_loss = entry_price * (1.0 + sl_dist)
        tp1_price = entry_price * (1.0 - tp1_pct / 100.0)
        target_price = entry_price * (1.0 - target_pct / 100.0)

    entry_price = round_price(entry_price)
    stop_loss = round_price(stop_loss)
    tp1_price = round_price(tp1_price)
    target_price = round_price(target_price)
    sl_pct = round(sl_dist * 100.0, 2)
    rr_ratio = round(target_pct / max(sl_pct, 0.1), 2)

    if rr_ratio < 3.9:
        return None

    usd_inr = macro["usd_inr"]
    exit_ts = now + pred_hold_hours * 3600.0

    smc_label = f" + {'/'.join(smc_tags[:2])}" if smc_tags else ""
    setup_type = ("SNIPER SMC" if is_sniper else "SMART 20% ENTRY") + smc_label

    debate = {
        "rf_consensus": f"{rf_agree}/10 RF trees {candidate_dir}",
        "et_consensus": f"{et_agree}/10 Extra Trees {candidate_dir}",
        "meta_brain": f"Meta {ml_score}% (Min {req_score}%, Trees {req_trees}/20)",
        "smc_judge": f"SMC [{', '.join(smc_tags)}] | Ideal ${ideal_entry} | Dist {dist_from_ideal*100:.1f}%",
        "risk_judge": f"SL {sl_pct}% | TP1 +{tp1_pct}% | TP2 +{target_pct}% ({rr_ratio}:1)",
        "macro_news_judge": f"{regime} | BTC2H {btc_2h:+.2f}% | USDT.D {macro['usdt_d']}% | F&G {macro['fear_greed_value']}",
        "memory_matched": matched_rules,
        "entry_type": "LIMIT (waiting)" if not entry_filled else "MARKET (value zone)",
    }

    reasoning_text = (
        f"[{setup_type}] Entry ${entry_price} ({'LIMIT' if not entry_filled else 'LIVE'}). "
        f"SMC [{', '.join(smc_tags[:3])}] RSI {round(latest_rsi,1)} | "
        f"SL {sl_pct}% â†’ TP1 +{tp1_pct}% â†’ TP2 +{target_pct}% ({rr_ratio}:1)"
    )

    return {
        "symbol": sym,
        "raw_symbol": raw_sym,
        "exchange": ex,
        "direction": candidate_dir,
        "scan_mode": scan_mode,
        "setup_type": setup_type,
        "smc_tags": smc_tags,
        "ml_score": ml_score,
        "rf_votes": rf_agree,
        "et_votes": et_agree,
        "rsi_at_signal": round(latest_rsi, 1),
        "btc_2h_at_signal": round(btc_2h, 2),
        "live_price": round_price(live_price),
        "live_price_inr": round(live_price * usd_inr, 2),
        "change_24h": round(chg24, 2),
        "entry_price": entry_price,
        "entry_price_inr": round(entry_price * usd_inr, 2),
        "stop_loss": stop_loss,
        "stop_loss_inr": round(stop_loss * usd_inr, 2),
        "tp1_price": tp1_price,
        "tp1_price_inr": round(tp1_price * usd_inr, 2),
        "tp1_pct": tp1_pct,
        "tp1_hit": False,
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
        "entry_filled": entry_filled,
        "filled_at_ts": now if entry_filled else 0.0,
        "ideal_entry": ideal_entry,
        "exit_price": None,
        "live_pnl_pct": 0.0,
        "outcome_status": "ACTIVE",
        "audited": False,
        "reasoning": reasoning_text,
        "peer_debate": debate,
    }


def _record_mistake_and_rule(sig: Dict[str, Any], exit_px: float, pnl_pct: float) -> None:
    utc_now = datetime.now(timezone.utc).isoformat()
    mistake_entry = {
        "time_ist": format_ist(),
        "utc": utc_now,
        "symbol": sig["symbol"],
        "direction": sig["direction"],
        "ml_score": sig.get("ml_score"),
        "entry_price": sig.get("entry_price"),
        "stop_loss": sig.get("stop_loss"),
        "exit_price": exit_px,
        "pnl_pct": pnl_pct,
        "rsi_at_signal": sig.get("rsi_at_signal", 50.0),
        "btc_2h_at_signal": sig.get("btc_2h_at_signal", 0.0),
        "lesson": f"Avoid {sig['direction']} on {sig['symbol']} at RSI {sig.get('rsi_at_signal', '--')} / BTC2H {sig.get('btc_2h_at_signal', '--')}% after SL hit.",
    }
    STATE["mistakes"].append(mistake_entry)
    STATE["mistakes"] = STATE["mistakes"][-MAX_MISTAKES_STORED:]

    avoid_rule = _normalize_memory_rule({
        "rule": mistake_entry["lesson"],
        "bias": "SHORT" if sig["direction"] == "LONG" else "LONG",
        "source": "Self-Audit",
        "added_utc": utc_now,
    })
    if avoid_rule:
        existing_ids = {r["id"] for r in STATE["memory_rules"]}
        if avoid_rule["id"] not in existing_ids:
            STATE["memory_rules"].append(avoid_rule)
            STATE["memory_rules"] = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]
            STATE["robot_stats"]["total_strategies_learned"] += 1
            add_learning_log("Self-Audit", f"SL Lesson: {sig['symbol']}", avoid_rule["rule"])


def update_live_prices_only() -> None:
    okx = fetch_okx_swap_tickers(min_vol_usdt=0.0)
    gate = fetch_gate_futures_tickers(min_vol_usdt=0.0)
    binance = fetch_binance_futures_tickers(min_vol_usdt=0.0)
    price_map: Dict[str, Dict[str, Any]] = {}
    for item in okx + gate + binance:
        s = item["symbol"]
        if s not in price_map or item["vol_usdt"] > price_map[s]["vol_usdt"]:
            price_map[s] = item

    now = now_ts()
    expired_to_check: List[Tuple[str, str, str, float, float]] = []
    with STATE_LOCK:
        for sig in STATE["signals"]:
            if not sig.get("audited", False) and sig.get("lock_expires_ts", 0) <= now:
                expired_to_check.append((
                    sig["symbol"],
                    sig.get("exchange", "OKX"),
                    sig.get("raw_symbol", ""),
                    safe_float(sig.get("locked_at_ts"), now - LOCK_DURATION_SECONDS),
                    safe_float(sig.get("lock_expires_ts"), now),
                ))

    candle_history_map: Dict[str, List[Dict[str, float]]] = {}
    for sym, ex, raw_sym, _, _ in expired_to_check:
        try:
            c15 = fetch_candles(sym, ex, raw_sym, "15m", limit=60)
            if c15:
                candle_history_map[sym] = c15
        except Exception:
            pass

    newly_audited = 0
    newly_changed = False

    with STATE_LOCK:
        usd_inr = STATE["macro"]["usd_inr"]
        for k, v in price_map.items():
            STATE["last_ticker_map"][k] = v

        kept = []
        for sig in STATE["signals"]:
            tk = price_map.get(sig["symbol"])
            if tk and tk["last"] > 0:
                lp = round_price(tk["last"])
                sig["live_price"] = lp
                sig["live_price_inr"] = round(lp * usd_inr, 2)
                sig["change_24h"] = round(tk["change_24h"], 2)

            lp = safe_float(sig.get("live_price"))
            ent = safe_float(sig.get("entry_price"))
            tp1 = safe_float(sig.get("tp1_price"))
            tgt = safe_float(sig.get("target_price"))
            sl = safe_float(sig.get("stop_loss"))
            d = sig.get("direction", "LONG")
            expired = sig.get("lock_expires_ts", 0) <= now

            if not sig.get("audited", False) and lp > 0 and ent > 0 and tgt > 0 and sl > 0:
                if expired and sig["symbol"] in candle_history_map:
                    l_ts = safe_float(sig.get("locked_at_ts"), 0.0)
                    e_ts = safe_float(sig.get("lock_expires_ts"), now)
                    filled_hist = bool(sig.get("entry_filled", True))
                    for bar in candle_history_map[sig["symbol"]]:
                        if bar["t"] < l_ts or bar["t"] > e_ts:
                            continue
                        if not filled_hist:
                            if (d == "LONG" and bar["l"] <= ent) or (d == "SHORT" and bar["h"] >= ent):
                                filled_hist = True
                                sig["entry_filled"] = True
                                sig["filled_at_ts"] = bar["t"]
                        if filled_hist:
                            if tp1 > 0 and not sig.get("tp1_hit", False):
                                if (d == "LONG" and bar["h"] >= tp1) or (d == "SHORT" and bar["l"] <= tp1):
                                    sig["tp1_hit"] = True
                                    sig["stop_loss"] = sig["entry_price"]
                                    sig["stop_loss_inr"] = sig["entry_price_inr"]
                                    sig["sl_pct"] = 0.0
                                    sl = ent
                            if (d == "LONG" and bar["l"] <= sl) or (d == "SHORT" and bar["h"] >= sl):
                                if sig.get("tp1_hit", False):
                                    realized = round(safe_float(sig.get("tp1_pct"), 6.0) * 0.5, 2)
                                    sig["outcome_status"] = "WIN"
                                    sig["audited"] = True
                                    sig["exit_price"] = ent
                                    sig["live_pnl_pct"] = realized
                                    STATE["robot_stats"]["audit_wins"] += 1
                                    STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                                else:
                                    sig["outcome_status"] = "LOSS"
                                    sig["audited"] = True
                                    sig["exit_price"] = sl
                                    sig["live_pnl_pct"] = round(-abs((sl - ent) / ent) * 100.0, 2)
                                    STATE["robot_stats"]["audit_losses"] += 1
                                    STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now})
                                    _record_mistake_and_rule(sig, sl, sig["live_pnl_pct"])
                                STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]
                                newly_audited += 1
                                break
                            if (d == "LONG" and bar["h"] >= tgt) or (d == "SHORT" and bar["l"] <= tgt):
                                sig["outcome_status"] = "WIN"
                                sig["audited"] = True
                                sig["exit_price"] = tgt
                                sig["live_pnl_pct"] = round(abs((tgt - ent) / ent) * 100.0, 2)
                                STATE["robot_stats"]["audit_wins"] += 1
                                STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                                STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]
                                newly_audited += 1
                                add_learning_log("Self-Audit", f"WIN +20%: {sig['symbol']}", f"{d} hit TP2 ${tgt}")
                                break

                if not sig.get("audited", False):
                    if not sig.get("entry_filled", True):
                        filled_now = (lp <= ent) if d == "LONG" else (lp >= ent)
                        if filled_now:
                            sig["entry_filled"] = True
                            sig["filled_at_ts"] = now
                            newly_changed = True

                    if sig.get("entry_filled", True):
                        if d == "SHORT":
                            sig["live_pnl_pct"] = round(((ent - lp) / ent) * 100.0, 2)
                        else:
                            sig["live_pnl_pct"] = round(((lp - ent) / ent) * 100.0, 2)

                        if tp1 > 0 and not sig.get("tp1_hit", False):
                            hit_tp1 = (lp >= tp1) if d == "LONG" else (lp <= tp1)
                            if hit_tp1:
                                sig["tp1_hit"] = True
                                sig["stop_loss"] = sig["entry_price"]
                                sig["stop_loss_inr"] = sig["entry_price_inr"]
                                sig["sl_pct"] = 0.0
                                sl = ent
                                newly_changed = True
                                add_learning_log("TP1 Lock", f"TP1 Hit: {sig['symbol']}", f"{d} locked +{sig.get('tp1_pct')}% â€” SL moved to Breakeven, trailing +20%")

                        hit_win = (lp >= tgt) if d == "LONG" else (lp <= tgt)
                        hit_loss = (lp <= sl) if d == "LONG" else (lp >= sl)

                        if hit_win:
                            sig["outcome_status"] = "WIN"
                            sig["audited"] = True
                            sig["exit_price"] = tgt
                            sig["live_pnl_pct"] = round(abs((tgt - ent) / ent) * 100.0, 2)
                            STATE["robot_stats"]["audit_wins"] += 1
                            STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                            STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]
                            newly_audited += 1
                            add_learning_log("Self-Audit", f"WIN +20%: {sig['symbol']}", f"{d} hit Target ${tgt} (+{sig.get('target_pct')}%)")
                        elif hit_loss:
                            if sig.get("tp1_hit", False):
                                realized = round(safe_float(sig.get("tp1_pct"), 6.0) * 0.5, 2)
                                sig["outcome_status"] = "WIN"
                                sig["audited"] = True
                                sig["exit_price"] = ent
                                sig["live_pnl_pct"] = realized
                                STATE["robot_stats"]["audit_wins"] += 1
                                STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                            else:
                                sig["outcome_status"] = "LOSS"
                                sig["audited"] = True
                                sig["exit_price"] = sl
                                sig["live_pnl_pct"] = round(-abs((sl - ent) / ent) * 100.0, 2)
                                STATE["robot_stats"]["audit_losses"] += 1
                                STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now})
                                _record_mistake_and_rule(sig, sl, sig["live_pnl_pct"])
                            STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]
                            newly_audited += 1
                        elif expired:
                            pnl = safe_float(sig.get("live_pnl_pct"), 0.0)
                            sig["audited"] = True
                            sig["exit_price"] = lp
                            if pnl >= 1.5 or sig.get("tp1_hit", False):
                                sig["outcome_status"] = "WIN"
                                STATE["robot_stats"]["audit_wins"] += 1
                                STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                            elif pnl <= -1.0:
                                sig["outcome_status"] = "LOSS"
                                STATE["robot_stats"]["audit_losses"] += 1
                                STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now})
                                _record_mistake_and_rule(sig, lp, pnl)
                            else:
                                sig["outcome_status"] = "NEUTRAL"
                                STATE["robot_stats"]["audit_neutral"] += 1
                            STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]
                            newly_audited += 1
                    else:
                        sig["live_pnl_pct"] = 0.0
                        if expired:
                            sig["outcome_status"] = "NEUTRAL"
                            sig["audited"] = True
                            STATE["robot_stats"]["audit_neutral"] += 1
                            newly_audited += 1

            if sig.get("lock_expires_ts", 0) > now:
                kept.append(sig)

        STATE["signals"] = kept

    if newly_audited > 0:
        recompute_calibration()
        threading.Thread(target=save_audit_and_mistakes_to_github, daemon=True).start()
    elif newly_changed:
        threading.Thread(target=save_signals_to_github, daemon=True).start()


def run_full_market_scan(fresh: bool = False, mode: str = "") -> int:
    with STATE_LOCK:
        if STATE["is_scanning"]:
            return 0
        STATE["is_scanning"] = True
        if mode in ("gainers", "sniper"):
            STATE["scan_mode"] = mode
        active_mode = STATE["scan_mode"]

    added_count = 0
    try:
        update_live_prices_only()
        recompute_calibration()

        refresh_macro_and_news()
        with STATE_LOCK:
            macro_snap = dict(STATE["macro"])
        universe = fetch_top_futures_universe(
            scan_mode=active_mode,
            market_regime=macro_snap.get("market_regime", "NEUTRAL"),
        )
        now = now_ts()

        with STATE_LOCK:
            if fresh:
                still_open = []
                closed_recent = []
            else:
                still_open = [s for s in STATE["signals"] if not s.get("audited", False) and s.get("lock_expires_ts", 0) > now]
                closed_recent = [s for s in STATE["signals"] if s.get("audited", False) and s.get("lock_expires_ts", 0) > now]
            STATE["signals"] = still_open + closed_recent
            locked_symbols = {s["symbol"] for s in STATE["signals"]}

        slots_left = MAX_ACTIVE_SIGNALS - len(still_open)
        candidates_to_scan = [t for t in universe if t["symbol"] not in locked_symbols]
        new_candidates: List[Dict[str, Any]] = []

        if slots_left > 0 and candidates_to_scan:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(run_20ml_analysis, t, macro_snap, active_mode) for t in candidates_to_scan]
                for fut in as_completed(futures):
                    try:
                        sig = fut.result()
                        if sig:
                            new_candidates.append(sig)
                    except Exception:
                        continue

            new_candidates.sort(key=lambda x: (len(x.get("smc_tags", [])) + 1) * x["ml_score"], reverse=True)

            picked = []
            for sig in new_candidates:
                if sig["symbol"] not in locked_symbols:
                    picked.append(sig)
                    locked_symbols.add(sig["symbol"])
                if len(picked) >= slots_left:
                    break
            new_candidates = picked

        if new_candidates or fresh:
            with STATE_LOCK:
                combined = still_open + new_candidates + closed_recent
                STATE["signals"] = combined[:MAX_ACTIVE_SIGNALS]
                added_count = len(new_candidates)

        update_live_prices_only()
        with STATE_LOCK:
            STATE["robot_stats"]["last_scan_utc"] = datetime.now(timezone.utc).isoformat()

        if added_count > 0 or fresh:
            save_signals_to_github()

        gc.collect()
    finally:
        with STATE_LOCK:
            STATE["is_scanning"] = False
    return added_count


def fetch_youtube_candidates() -> List[Dict[str, str]]:
    videos = []
    for ch_name, ch_id in YOUTUBE_CHANNELS:
        url = f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}"
        try:
            r = HTTP_SESSION.get(url, headers={"User-Agent": "CryptoAI-Bot/4.1"}, timeout=7)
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
        "Return ONLY a valid JSON array of objects with keys: "
        '"rule" (max 180 chars, actionable trigger), "bias" ("LONG", "SHORT", or "BOTH"), '
        '"source" (short channel or news outlet name).\n\n'
        f"INPUT DATA:\n{items_text[:3500]}"
    )

    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.35,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
            },
        }
        try:
            r = HTTP_SESSION.post(url, json=body, timeout=18)
            if r.status_code != 200:
                continue
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            text = re.sub(r"```(?:json)?", "", text).strip()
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
            last_news_ts = STATE["last_news_fetch_ts"]
        if not news or (now_ts() - last_news_ts) >= 600:
            fresh_news, _ = fetch_news_rss()
            if fresh_news:
                news = fresh_news
                with STATE_LOCK:
                    STATE["news"] = fresh_news
                    STATE["last_news_fetch_ts"] = now_ts()

        digest_lines = []
        for v in videos[:6]:
            digest_lines.append(f"[YouTube - {v['channel']}] {v['title']} :: {v['summary'][:160]}")
        for n in news[:6]:
            digest_lines.append(f"[News - {n['source']} ({n['sentiment']})] {n['title']}")

        if not digest_lines:
            return 0

        extracted = call_gemini_extract_rules("\n".join(digest_lines))

        if not extracted:
            for v in videos[:2]:
                extracted.append({
                    "rule": f"Monitor {v['channel']} structure theme: '{v['title'][:95]}' with 1H EMA-9 pullback & ATR SL.",
                    "bias": _infer_bias_from_text(v["title"] + " " + v["summary"]),
                    "source": f"YT:{v['channel']}",
                })
            for n in news[:1]:
                extracted.append({
                    "rule": f"News catalyst ({n['sentiment']}): '{n['title'][:95]}' â€” align 6H-12H direction with BTC.D & volume.",
                    "bias": "LONG" if n["sentiment"] == "BULLISH" else ("SHORT" if n["sentiment"] == "BEARISH" else "BOTH"),
                    "source": f"RSS:{n['source']}",
                })

        utc_now = datetime.now(timezone.utc).isoformat()
        with STATE_LOCK:
            seen_set = set(STATE["seen_media_ids"])
            new_vids = 0
            for v in videos:
                vid_key = hashlib.md5((v.get("url") or v["title"]).encode()).hexdigest()[:12]
                if vid_key not in seen_set:
                    seen_set.add(vid_key)
                    STATE["seen_media_ids"].append(vid_key)
                    new_vids += 1

            new_news = 0
            for n in news:
                n_key = hashlib.md5((n.get("link") or n["title"]).encode()).hexdigest()[:12]
                if n_key not in seen_set:
                    seen_set.add(n_key)
                    STATE["seen_media_ids"].append(n_key)
                    new_news += 1

            STATE["seen_media_ids"] = STATE["seen_media_ids"][-400:]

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

            if len(STATE["memory_rules"]) > MAX_MEMORY_RULES_STORED:
                STATE["memory_rules"] = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]

            STATE["robot_stats"]["total_strategies_learned"] = max(
                232,
                STATE["robot_stats"]["total_strategies_learned"] + learned_now,
            )
            STATE["robot_stats"]["youtube_videos_analyzed"] += new_vids
            STATE["robot_stats"]["news_articles_analyzed"] += new_news
            STATE["robot_stats"]["last_learned_utc"] = utc_now
            total_s = STATE["robot_stats"]["total_strategies_learned"]

        if learned_now > 0:
            save_memory_and_stats_to_github(f"Learn +{learned_now} crypto strategies (Total: {total_s})")
    finally:
        with STATE_LOCK:
            STATE["is_learning"] = False
    return learned_now


def _live_price_loop() -> None:
    INIT_DONE.wait(timeout=20)
    while True:
        time.sleep(5)
        try:
            update_live_prices_only()
        except Exception:
            pass


def _scanner_loop() -> None:
    INIT_DONE.wait(timeout=20)
    time.sleep(2)
    while True:
        try:
            run_full_market_scan(fresh=False)
        except Exception:
            pass
        time.sleep(600)


def _learner_loop() -> None:
    INIT_DONE.wait(timeout=20)
    time.sleep(8)
    while True:
        try:
            run_learning_cycle()
        except Exception:
            pass
        time.sleep(600)


def _bootstrap_state() -> None:
    try:
        load_initial_github_state()
        update_live_prices_only()
    finally:
        INIT_DONE.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_bootstrap_state, daemon=True).start()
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
    return JSONResponse({"status": "ok", "message": "Place index.html alongside backend script"})


@app.get("/api/health")
def health():
    with STATE_LOCK:
        return {
            "ok": True,
            "server_ts_ms": now_ms(),
            "scan_mode": STATE["scan_mode"],
            "market_regime": STATE["macro"]["market_regime"],
            "active_signals": len(STATE["signals"]),
            "coins_scanned_universe": STATE["robot_stats"]["coins_scanned_universe"],
            "total_strategies_learned": STATE["robot_stats"]["total_strategies_learned"],
            "win_rate_pct": STATE["robot_stats"]["win_rate_pct"],
            "accuracy_status": STATE["robot_stats"]["accuracy_status"],
            "active_min_ml_score": STATE["robot_stats"]["active_min_ml_score"],
            "active_min_trees": STATE["robot_stats"]["active_min_trees"],
            "github_sync_ok": STATE["robot_stats"]["github_sync_ok"],
            "data_branch": GITHUB_DATA_BRANCH,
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
            "server_ts_ms": int(now * 1000),
            "scan_mode": STATE["scan_mode"],
            "macro": dict(STATE["macro"]),
            "robot_stats": dict(STATE["robot_stats"]),
            "signals": signals_out,
            "recent_mistakes": list(reversed(STATE["mistakes"][-6:])),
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
    live_px = fetch_single_live_ticker(symbol, exchange, raw_symbol)
    candles = fetch_candles(symbol, exchange, raw_symbol, tf, limit=100)
    if candles and live_px and live_px > 0:
        candles[-1]["c"] = live_px
        candles[-1]["h"] = max(candles[-1]["h"], live_px)
        candles[-1]["l"] = min(candles[-1]["l"], live_px)
    bmp = detect_bmp_zones(candles)
    smc = detect_smc_analysis(candles)
    return {
        "symbol": normalize_symbol(symbol),
        "tf": tf,
        "server_ts_ms": now_ms(),
        "live_price": round_price(live_px) if live_px else (round_price(candles[-1]["c"]) if candles else 0.0),
        "candles": candles,
        "ema9": bmp["ema9"],
        "demand_zones": bmp["demand_zones"],
        "supply_zones": bmp["supply_zones"],
        "smc": smc,
    }


@app.get("/api/live-tick")
def get_live_tick(
    symbol: str = Query(...),
    exchange: str = Query("OKX"),
    raw_symbol: str = Query(""),
):
    px = fetch_single_live_ticker(symbol, exchange, raw_symbol)
    with STATE_LOCK:
        usd_inr = STATE["macro"]["usd_inr"]
        tk = STATE["last_ticker_map"].get(normalize_symbol(symbol), {})
    return {
        "symbol": normalize_symbol(symbol),
        "live_price": round_price(px) if px else 0.0,
        "live_price_inr": round(px * usd_inr, 2) if px else 0.0,
        "change_24h": round(safe_float(tk.get("change_24h"), 0.0), 2),
        "ts_ms": now_ms(),
    }


@app.post("/api/scan")
def trigger_scan(fresh: bool = Query(False), mode: str = Query("")):
    clean_mode = mode.lower().strip()
    with STATE_LOCK:
        if clean_mode in ("gainers", "sniper"):
            STATE["scan_mode"] = clean_mode
        already = STATE["is_scanning"]
        active_mode = STATE["scan_mode"]
    if not already:
        threading.Thread(target=run_full_market_scan, args=(fresh, active_mode), daemon=True).start()
    return {"started": not already, "is_scanning": True, "scan_mode": active_mode}


@app.post("/api/learn")
def trigger_learn():
    with STATE_LOCK:
        already = STATE["is_learning"]
    if not already:
        threading.Thread(target=run_learning_cycle, daemon=True).start()
    return {"started": not already, "is_learning": True}


@app.post("/api/reset-audit")
def reset_audit():
    with STATE_LOCK:
        STATE["robot_stats"]["audit_wins"] = 0
        STATE["robot_stats"]["audit_losses"] = 0
        STATE["robot_stats"]["audit_neutral"] = 0
        STATE["robot_stats"]["win_rate_pct"] = 0.0
        STATE["mistakes"] = []
        STATE["recent_outcomes"] = []
    recompute_calibration()
    threading.Thread(target=save_audit_and_mistakes_to_github, daemon=True).start()
    return {"ok": True, "reset": True}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

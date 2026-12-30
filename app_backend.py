
import base64
import gc
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.parse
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
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from cryptography.hazmat.primitives.asymmetric import ed25519
    HAS_CRYPTOGRAPHY = True
except Exception:
    ed25519 = None
    HAS_CRYPTOGRAPHY = False

GITHUB_REPO = os.getenv("GITHUB_REPO", "niteshver367-bot/Ai-trading-robot").strip()
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip()
GITHUB_DATA_BRANCH = os.getenv("GITHUB_DATA_BRANCH", "bot-data").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

COINSWITCH_API_KEY = os.getenv("COINSWITCH_API_KEY", "").strip()
COINSWITCH_SECRET_KEY = os.getenv("COINSWITCH_SECRET_KEY", "").strip()
COINSWITCH_STRICT_FILTER = os.getenv("COINSWITCH_STRICT_FILTER", "0").strip() == "1"
COINSWITCH_BASE_URL = "https://coinswitch.co"

IST = timezone(timedelta(hours=5, minutes=30))
LOCK_DURATION_SECONDS = 12 * 3600
BASE_MIN_ML_SCORE = 54.0
MAX_ACTIVE_SIGNALS = 24
MAX_SCAN_CANDIDATES = 110
MAX_MEMORY_RULES_STORED = 900
MAX_MISTAKES_STORED = 250

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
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

# Top High-Beta / Liquid Indian NSE Stocks (on Angel One)
INDIA_NSE_WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS", "LT.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "HINDALCO.NS", "VEDL.NS", "JSWSTEEL.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "BEL.NS", "HAL.NS", "MAZDOCK.NS",
    "COCHINSHIP.NS", "GRSE.NS", "BDL.NS", "RVNL.NS", "IRFC.NS", "IRCTC.NS", "RAILTEL.NS",
    "IREDA.NS", "PFC.NS", "RECLTD.NS", "NTPC.NS", "POWERGRID.NS", "TATAPOWER.NS", "NHPC.NS",
    "SJVN.NS", "BHEL.NS", "ONGC.NS", "COALINDIA.NS", "GAIL.NS", "BPCL.NS", "IOC.NS",
    "BSE.NS", "CDSL.NS", "MCX.NS", "ANGELONE.NS", "MOTILALOFS.NS", "JIOFIN.NS", "BAJFINANCE.NS",
    "SHRIRAMFIN.NS", "CHOLAFIN.NS", "PFC.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "UNIONBANK.NS",
    "INDUSINDBK.NS", "AXISBANK.NS", "KOTAKBANK.NS", "YESBANK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "NYKAA.NS", "DELHIVERY.NS", "SUZLON.NS",
    "TRENT.NS", "DIXON.NS", "KAYNES.NS", "AMBER.NS", "PERSISTENT.NS", "COFORGE.NS", "KPITTECH.NS",
    "TATAELXSI.NS", "TECHM.NS", "WIPRO.NS", "HCLTECH.NS", "SUNPHARMA.NS", "CIPLA.NS",
    "DRREDDY.NS", "DIVISLAB.NS", "AUROPHARMA.NS", "LUPIN.NS", "MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS",
    "EICHERMOT.NS", "HEROMOTOCO.NS", "ASHOKLEY.NS", "DLF.NS", "LODHA.NS", "GODREJPROP.NS",
    "OBEROIRLTY.NS", "INDIGO.NS", "POLYCAB.NS", "KEI.NS", "HAVELLS.NS", "VOLTAS.NS", "TITAN.NS",
]

# Top US Momentum Stocks & ETFs Available on Angel One (GIFT City / US Investing)
US_ANGEL_WATCHLIST = [
    "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AMD", "AVGO", "NFLX",
    "PLTR", "COIN", "MSTR", "SMCI", "ARM", "INTC", "MU", "QCOM", "TSM", "ASML",
    "SOFI", "HOOD", "MARA", "RIOT", "CLSK", "IREN", "RIVN", "LCID", "NIO", "XPEV",
    "BABA", "JD", "PDD", "CRWD", "PANW", "SNOW", "DDOG", "NET", "SHOP", "UBER",
    "PYPL", "XYZ", "AFRM", "UPST", "DKNG", "RBLX", "U", "SNAP", "ROKU", "SPOT",
    "APP", "IONQ", "RGTI", "SOUN", "OKLO", "SMR", "VRT", "ANET", "MRVL", "ORCL",
    "CRM", "ADBE", "NOW", "LLY", "NVO", "JPM", "GS", "BAC", "BA", "DIS",
    "SPY", "QQQ", "TQQQ", "SOXL", "ARKK",
]

GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]
TIMEFRAME_LIST = ["00s", "5m", "15m", "1H", "4H", "1D", "1W", "1M", "1Y"]
VALID_MARKETS = ("ALL", "CRYPTO", "INDIA", "US")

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
    "top_gainers": [],
    "memory_rules": [],
    "memory_raw_meta": {},
    "mistakes": [],
    "recent_outcomes": [],
    "scan_mode": "gainers",
    "market_filter": "ALL",
    "robot_stats": {
        "total_strategies_learned": 232,
        "last_learned_utc": "",
        "last_scan_utc": "",
        "coins_scanned_universe": 0,
        "coinswitch_connected": bool(COINSWITCH_API_KEY and COINSWITCH_SECRET_KEY and HAS_CRYPTOGRAPHY),
        "youtube_videos_analyzed": 0,
        "news_articles_analyzed": 0,
        "gemini_status": "standby",
        "github_sync_ok": bool(GITHUB_TOKEN),
        "audit_wins": 0,
        "audit_losses": 0,
        "audit_neutral": 0,
        "win_rate_pct": 0.0,
        "active_min_ml_score": BASE_MIN_ML_SCORE,
        "active_min_trees": 10,
        "accuracy_status": "CALIBRATING",
        "mistakes_count": 0,
    },
    "macro": {
        "btc_price": 0.0, "btc_change_24h": 0.0, "btc_change_2h": 0.0,
        "btc_d": 54.5, "usdt_d": 5.2, "eth_btc": 0.036,
        "fear_greed_value": 52, "fear_greed_label": "Neutral",
        "market_regime": "NEUTRAL", "usd_inr": 85.2,
        "news_sentiment_score": 0.0, "news_sentiment_label": "Neutral", "updated_ist": "",
    },
    "news": [],
    "learning_log": [],
    "seen_media_ids": [],
    "github_loaded": {"live_trades": False, "memory": False, "robot_stats": False, "mistakes": False},
    "github_safe_to_write": {"live_trades": False, "memory": False, "robot_stats": False, "mistakes": False},
    "github_shas": {},
    "is_scanning": False,
    "is_learning": False,
    "last_ticker_map": {},
    "candle_cache": {},
    "micro_cache": {},
    "ob_cache": {},
    "last_slow_macro_ts": 0.0,
    "last_news_fetch_ts": 0.0,
}


def now_ts() -> float:
    return time.time()


def now_ms() -> int:
    return int(time.time() * 1000)


def format_ist(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else now_ts(), tz=IST).strftime("%d %b, %I:%M %p IST")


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
    if price <= 0: return 0.0
    if price >= 1000: return round(price, 2)
    if price >= 10: return round(price, 3)
    if price >= 1: return round(price, 4)
    if price >= 0.01: return round(price, 5)
    return round(price, 7)


def detect_asset_class(sym: str, exchange: str = "", explicit: str = "") -> str:
    exp = str(explicit or "").upper()
    if exp in ("CRYPTO", "INDIA", "US"):
        return exp
    ex = str(exchange or "").upper()
    if ex in ("NSE", "BSE", "ANGEL_IN"):
        return "INDIA"
    if ex in ("US", "NASDAQ", "NYSE", "ANGEL_US", "YAHOO_US"):
        return "US"
    s = str(sym or "").upper().strip()
    if s.endswith(".NS") or s.endswith(".BO"):
        return "INDIA"
    if s.endswith("USDT") or "-SWAP" in s or "_USDT" in s:
        return "CRYPTO"
    return "US"


def normalize_symbol(raw: str, asset_class: str = "CRYPTO") -> str:
    s = str(raw or "").upper().strip()
    if asset_class == "INDIA":
        s = s.replace(" ", "")
        if not (s.endswith(".NS") or s.endswith(".BO")):
            s += ".NS"
        return s
    if asset_class == "US":
        return s.replace(" ", "")
    s = s.split(":")[0].replace(".P", "").replace("/", "").replace(" ", "")
    s = s.replace("-USDT-SWAP", "USDT").replace("_USDT", "USDT").replace("-", "")
    if not s.endswith("USDT"):
        s = re.sub(r"USDT.*$", "", s) + "USDT"
    return s


def is_valid_symbol(sym: str, asset_class: str = "CRYPTO") -> bool:
    if not sym or not sym.isascii():
        return False
    if asset_class == "INDIA":
        return (sym.endswith(".NS") or sym.endswith(".BO")) and len(sym) > 3
    if asset_class == "US":
        return 1 <= len(sym) <= 8 and sym.replace(".", "").replace("-", "").isalnum()
    return len(sym) > 4 and sym[:-4].isalnum()


def add_learning_log(source: str, title: str, rule: str) -> None:
    with STATE_LOCK:
        STATE["learning_log"].insert(0, {"time_ist": format_ist(), "source": source, "title": title[:110], "rule": rule[:240]})
        STATE["learning_log"] = STATE["learning_log"][:25]


def recompute_calibration() -> None:
    with STATE_LOCK:
        rs = STATE["robot_stats"]
        wins, losses = int(rs.get("audit_wins", 0)), int(rs.get("audit_losses", 0))
        total = wins + losses
        win_rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
        rs["win_rate_pct"] = win_rate
        rs["mistakes_count"] = len(STATE["mistakes"])
        if total < 3:
            rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = BASE_MIN_ML_SCORE, 10, "CALIBRATING"
        elif win_rate < 52.0:
            rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 60.0, 11, "STRICT AUTO-FIX"
        elif win_rate < 60.0:
            rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 57.0, 10, "AUTO-TUNING"
        else:
            rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 54.0, 10, "VERIFIED ACCURATE"


def _ensure_data_branch_exists() -> bool:
    global _DATA_BRANCH_READY
    with BRANCH_LOCK:
        if _DATA_BRANCH_READY or not GITHUB_TOKEN or GITHUB_DATA_BRANCH == GITHUB_BRANCH:
            _DATA_BRANCH_READY = True
            return True
        headers = {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
        try:
            if HTTP_SESSION.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_DATA_BRANCH}", headers=headers, timeout=6).status_code == 200:
                _DATA_BRANCH_READY = True; return True
            main_ref = HTTP_SESSION.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_BRANCH}", headers=headers, timeout=6)
            if main_ref.status_code == 200 and main_ref.json().get("object", {}).get("sha"):
                if HTTP_SESSION.post(f"https://api.github.com/repos/{GITHUB_REPO}/git/refs", headers=headers, json={"ref": f"refs/heads/{GITHUB_DATA_BRANCH}", "sha": main_ref.json()["object"]["sha"]}, timeout=8).status_code in (200, 201, 422):
                    _DATA_BRANCH_READY = True; return True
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
            p = r.json()
            if p.get("content"):
                return json.loads(base64.b64decode(p["content"]).decode("utf-8", errors="replace")), p.get("sha"), "ok"
            if p.get("download_url"):
                r2 = HTTP_SESSION.get(p["download_url"], headers=headers, timeout=6)
                if r2.status_code == 200:
                    return r2.json(), p.get("sha"), "ok"
        elif r.status_code == 404:
            return None, None, "not_found"
    except Exception:
        pass
    try:
        r = HTTP_SESSION.get(f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{path}", headers={"User-Agent": "CryptoAI-Bot"}, timeout=5)
        if r.status_code == 200: return r.json(), None, "ok"
        if r.status_code == 404: return None, None, "not_found"
    except Exception:
        pass
    return None, None, "error"


def github_read_json(path: str) -> Tuple[Optional[Any], Optional[str], str]:
    data, sha, status = _github_read_from_branch(path, GITHUB_DATA_BRANCH)
    if status == "ok": return data, sha, status
    if status == "not_found" and GITHUB_DATA_BRANCH != GITHUB_BRANCH:
        m_data, _, m_status = _github_read_from_branch(path, GITHUB_BRANCH)
        return m_data, None, m_status
    return data, sha, status


def github_write_json(path: str, data: Any, commit_msg: str) -> bool:
    if not GITHUB_TOKEN or not _ensure_data_branch_exists():
        return False
    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}"
    headers = {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
    b64_content = base64.b64encode(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).decode("ascii")
    with GITHUB_LOCK:
        for attempt in range(2):
            with STATE_LOCK: sha = STATE["github_shas"].get(path)
            if not sha:
                try:
                    g = HTTP_SESSION.get(f"{api_url}?ref={GITHUB_DATA_BRANCH}", headers=headers, timeout=8)
                    if g.status_code == 200: sha = g.json().get("sha")
                except Exception: sha = None
            body: Dict[str, Any] = {"message": commit_msg, "content": b64_content, "branch": GITHUB_DATA_BRANCH}
            if sha: body["sha"] = sha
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
                    with STATE_LOCK: STATE["github_shas"].pop(path, None)
                    continue
                return False
            except Exception:
                return False
    return False


def _infer_bias_from_text(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("short", "bearish", "supply", "breakdown", "resistance", "reject")) and not any(w in low for w in ("long", "bullish", "demand")): return "SHORT"
    if any(w in low for w in ("long", "bullish", "demand", "breakout", "support", "pullback")): return "LONG"
    return "BOTH"


def _extract_keywords(text: str) -> List[str]:
    vocab = ["ema", "rsi", "macd", "atr", "order block", "supply", "demand", "liquidity", "btc.d", "usdt.d", "divergence", "volume", "breakout", "pullback", "funding", "support", "resistance", "fvg", "imbalance", "swing", "trend", "vwap", "choch", "bos", "fibonacci", "morning star", "doji"]
    low = text.lower()
    found = [k for k in vocab if k in low]
    return found[:5] if found else ["momentum", "pullback"]


def _normalize_memory_rule(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, str):
        txt = item.strip()
        return {"id": hashlib.md5(txt.lower().encode()).hexdigest()[:12], "rule": txt[:260], "source": "legacy", "bias": _infer_bias_from_text(txt), "keywords": _extract_keywords(txt), "added_utc": ""} if txt else None
    if isinstance(item, dict):
        rule_txt = str(item.get("rule") or item.get("strategy") or item.get("text") or item.get("summary") or "").strip()
        if not rule_txt: return None
        return {"id": str(item.get("id") or hashlib.md5(rule_txt.lower().encode()).hexdigest()[:12]), "rule": rule_txt[:260], "source": str(item.get("source") or item.get("channel") or "learned")[:60], "bias": str(item.get("bias") or _infer_bias_from_text(rule_txt)).upper(), "keywords": item.get("keywords") or _extract_keywords(rule_txt), "added_utc": str(item.get("added_utc") or item.get("timestamp") or "")}
    return None


def _migrate_or_validate_signal(s: Any, usd_inr: float) -> Optional[Dict[str, Any]]:
    if not isinstance(s, dict) or not s.get("symbol"): return None
    ex_raw = str(s.get("exchange") or "BINANCE").upper()
    ac = detect_asset_class(str(s["symbol"]), ex_raw, str(s.get("asset_class") or ""))
    sym = normalize_symbol(str(s["symbol"]), ac)
    if not is_valid_symbol(sym, ac): return None

    entry_px, target_px, sl_px = safe_float(s.get("entry_price") or s.get("entry")), safe_float(s.get("target_price") or s.get("target")), safe_float(s.get("stop_loss") or s.get("sl"))
    if entry_px <= 0 or target_px <= 0 or sl_px <= 0: return None
    locked_at = safe_float(s.get("locked_at_ts") or s.get("timestamp"), 0.0)
    if locked_at <= 0: return None

    sl_pct = safe_float(s.get("sl_pct"), round(abs(entry_px - sl_px) / entry_px * 100.0, 2))
    target_pct = safe_float(s.get("target_pct"), round(abs(target_px - entry_px) / entry_px * 100.0, 2))
    if (s.get("audited") and s.get("outcome_status") == "WIN" and safe_float(s.get("live_pnl_pct"), 0.0) <= 0.0) or (sl_pct < 0.5 and not s.get("tp1_hit", False)):
        return None

    hold_hrs = safe_float(s.get("hold_hours"), 8.0)
    expires_at = safe_float(s.get("lock_expires_ts"), locked_at + LOCK_DURATION_SECONDS)
    direction = str(s.get("direction") or ("LONG" if target_px > entry_px else "SHORT")).upper()
    live_px = safe_float(s.get("live_price"), entry_px)
    tp1_pct = safe_float(s.get("tp1_pct"), 4.0 if ac != "CRYPTO" else 6.5)
    tp1_px = safe_float(s.get("tp1_price"), entry_px * (1.0 + tp1_pct / 100.0) if direction == "LONG" else entry_px * (1.0 - tp1_pct / 100.0))

    if ex_raw in ("UNDEFINED", "NULL", "NONE", ""):
        ex_raw = "NSE" if ac == "INDIA" else ("US" if ac == "US" else "BINANCE")
    raw_sym = str(s.get("raw_symbol") or "")
    if raw_sym.lower() in ("undefined", "null", "none", ""):
        raw_sym = sym if ac != "CRYPTO" else (f"{sym[:-4]}-USDT-SWAP" if ex_raw == "OKX" else (f"{sym[:-4]}_USDT" if ex_raw == "GATE" else sym))

    def to_inr(px: float) -> float:
        return round(px, 2) if ac == "INDIA" else round(px * usd_inr, 2)

    s.update({
        "symbol": sym, "display_symbol": str(s.get("display_symbol") or sym.replace(".NS", "")),
        "raw_symbol": raw_sym, "exchange": ex_raw, "asset_class": ac, "currency": "INR" if ac == "INDIA" else "USD",
        "direction": direction,
        "ml_score": round(safe_float(s.get("ml_score"), 60.0), 1),
        "rf_votes": int(safe_float(s.get("rf_votes"), 6)), "et_votes": int(safe_float(s.get("et_votes"), 6)),
        "change_24h": round(safe_float(s.get("change_24h"), 0.0), 2), "range_24h_pct": round(safe_float(s.get("range_24h_pct"), 0.0), 2),
        "entry_price": round_price(entry_px), "tp1_price": round_price(tp1_px),
        "tp1_price_inr": safe_float(s.get("tp1_price_inr"), to_inr(tp1_px)), "tp1_pct": round(tp1_pct, 2),
        "target_price": round_price(target_px), "stop_loss": round_price(sl_px), "live_price": round_price(live_px),
        "entry_price_inr": safe_float(s.get("entry_price_inr"), to_inr(entry_px)),
        "target_price_inr": safe_float(s.get("target_price_inr"), to_inr(target_px)),
        "stop_loss_inr": safe_float(s.get("stop_loss_inr"), to_inr(sl_px)),
        "live_price_inr": safe_float(s.get("live_price_inr"), to_inr(live_px)),
        "sl_pct": round(sl_pct, 2), "target_pct": round(target_pct, 2),
        "rr_ratio": safe_float(s.get("rr_ratio"), round(target_pct / max(sl_pct, 0.1), 2)),
        "hold_hours": hold_hrs, "entry_time_ist": str(s.get("entry_time_ist") or format_ist(locked_at)),
        "exit_time_ist": str(s.get("exit_time_ist") or format_ist(locked_at + hold_hrs * 3600.0)),
        "locked_at_ts": locked_at, "lock_expires_ts": expires_at,
    })
    s.setdefault("tp1_hit", False); s.setdefault("smc_tags", []); s.setdefault("microstructure", {})
    s.setdefault("pivot", {"price": s["entry_price"], "low": s["entry_price"], "high": s["entry_price"], "reason": "Confluence Pivot", "ignition_score": 70, "status": "🚀 LAUNCH POINT NOW"})
    s.setdefault("scan_mode", "gainers"); s.setdefault("setup_type", "PIVOT LAUNCH"); s.setdefault("outcome_status", "ACTIVE"); s.setdefault("audited", False); s.setdefault("entry_filled", True); s.setdefault("live_pnl_pct", 0.0)
    return s


def load_initial_github_state() -> None:
    trades_data, trades_sha, trades_status = github_read_json("live_trades.json")
    if trades_status == "ok" and trades_data is not None:
        raw_list = trades_data if isinstance(trades_data, list) else trades_data.get("signals", trades_data.get("trades", []))
        now = now_ts()
        with STATE_LOCK: usd_inr = STATE["macro"]["usd_inr"]
        loaded, had_corrupt = [], False
        for raw_s in raw_list:
            migrated = _migrate_or_validate_signal(raw_s, usd_inr)
            if migrated is None: had_corrupt = True; continue
            if migrated["lock_expires_ts"] > now or not migrated["audited"]: loaded.append(migrated)
        with STATE_LOCK:
            STATE["signals"] = loaded[:MAX_ACTIVE_SIGNALS]
            STATE["github_loaded"]["live_trades"] = STATE["github_safe_to_write"]["live_trades"] = True
            if trades_sha: STATE["github_shas"]["live_trades.json"] = trades_sha
        if had_corrupt: threading.Thread(target=save_signals_to_github, daemon=True).start()
    elif trades_status == "not_found":
        with STATE_LOCK: STATE["github_safe_to_write"]["live_trades"] = True

    mem_data, mem_sha, mem_status = github_read_json("memory.json")
    if mem_status == "ok" and mem_data is not None:
        rules_raw = mem_data if isinstance(mem_data, list) else (mem_data.get("strategies") or mem_data.get("rules") or [])
        meta = {k: v for k, v in mem_data.items() if k not in ("strategies", "rules", "memories")} if isinstance(mem_data, dict) else {}
        parsed_rules, seen_ids = [], set()
        for item in rules_raw:
            norm = _normalize_memory_rule(item)
            if norm and norm["id"] not in seen_ids: seen_ids.add(norm["id"]); parsed_rules.append(norm)
        with STATE_LOCK:
            STATE["memory_rules"] = (parsed_rules + [r for r in STATE["memory_rules"] if r["id"] not in seen_ids])[-MAX_MEMORY_RULES_STORED:]
            STATE["memory_raw_meta"] = meta
            STATE["github_loaded"]["memory"] = STATE["github_safe_to_write"]["memory"] = True
            if mem_sha: STATE["github_shas"]["memory.json"] = mem_sha
    elif mem_status == "not_found":
        with STATE_LOCK: STATE["github_safe_to_write"]["memory"] = True

    mis_data, mis_sha, mis_status = github_read_json("mistakes.json")
    if mis_status == "ok" and mis_data is not None:
        raw_mis = mis_data if isinstance(mis_data, list) else mis_data.get("mistakes", [])
        if isinstance(raw_mis, list):
            with STATE_LOCK:
                STATE["mistakes"] = [m for m in raw_mis if isinstance(m, dict)][-MAX_MISTAKES_STORED:]
                STATE["github_loaded"]["mistakes"] = STATE["github_safe_to_write"]["mistakes"] = True
                if mis_sha: STATE["github_shas"]["mistakes.json"] = mis_sha
    elif mis_status == "not_found":
        with STATE_LOCK: STATE["github_safe_to_write"]["mistakes"] = True

    stats_data, stats_sha, stats_status = github_read_json("robot_stats.json")
    if stats_status == "ok" and isinstance(stats_data, dict):
        with STATE_LOCK:
            STATE["robot_stats"].update({
                "total_strategies_learned": max(int(safe_float(stats_data.get("total_strategies_learned"), 0)), len(STATE["memory_rules"]), 232),
                "last_learned_utc": str(stats_data.get("last_learned_utc", "")),
                "youtube_videos_analyzed": int(safe_float(stats_data.get("youtube_videos_analyzed"), 0)),
                "news_articles_analyzed": int(safe_float(stats_data.get("news_articles_analyzed"), 0)),
                "audit_wins": max(STATE["robot_stats"]["audit_wins"], int(safe_float(stats_data.get("audit_wins"), 0))),
                "audit_losses": max(STATE["robot_stats"]["audit_losses"], int(safe_float(stats_data.get("audit_losses"), 0))),
                "audit_neutral": max(STATE["robot_stats"]["audit_neutral"], int(safe_float(stats_data.get("audit_neutral"), 0))),
            })
            if isinstance(stats_data.get("recent_outcomes"), list): STATE["recent_outcomes"] = stats_data["recent_outcomes"][-20:]
            STATE["github_loaded"]["robot_stats"] = STATE["github_safe_to_write"]["robot_stats"] = True
            if stats_sha: STATE["github_shas"]["robot_stats.json"] = stats_sha
    elif stats_status == "not_found":
        with STATE_LOCK:
            STATE["robot_stats"]["total_strategies_learned"] = max(232, len(STATE["memory_rules"]))
            STATE["github_safe_to_write"]["robot_stats"] = True
    recompute_calibration()


def _ensure_github_loaded_before_write(key: str) -> bool:
    with STATE_LOCK:
        if STATE["github_safe_to_write"].get(key, False): return True
    load_initial_github_state()
    with STATE_LOCK: return STATE["github_safe_to_write"].get(key, False)


def save_signals_to_github() -> None:
    if not _ensure_github_loaded_before_write("live_trades"): return
    with STATE_LOCK: payload = {"updated_utc": datetime.now(timezone.utc).isoformat(), "updated_ist": format_ist(), "count": len(STATE["signals"]), "signals": STATE["signals"]}
    github_write_json("live_trades.json", payload, f"Update Multi-Market Pivot signals ({len(payload['signals'])} active)")


def save_memory_and_stats_to_github(commit_note: str) -> None:
    can_m, can_s = _ensure_github_loaded_before_write("memory"), _ensure_github_loaded_before_write("robot_stats")
    with STATE_LOCK:
        rules, stats, meta = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:], dict(STATE["robot_stats"]), dict(STATE["memory_raw_meta"])
        stats["recent_outcomes"] = list(STATE["recent_outcomes"][-20:])
    if can_m: github_write_json("memory.json", {**meta, "updated_utc": datetime.now(timezone.utc).isoformat(), "total_strategies_learned": stats["total_strategies_learned"], "stored_count": len(rules), "strategies": rules}, commit_note)
    if can_s: github_write_json("robot_stats.json", stats, f"Stats update (WinRate: {stats['win_rate_pct']}%)")


def save_audit_and_mistakes_to_github() -> None:
    can_m, can_s = _ensure_github_loaded_before_write("mistakes"), _ensure_github_loaded_before_write("robot_stats")
    with STATE_LOCK:
        mistakes_copy, stats = list(STATE["mistakes"][-MAX_MISTAKES_STORED:]), dict(STATE["robot_stats"])
        stats["recent_outcomes"] = list(STATE["recent_outcomes"][-20:])
    if can_m: github_write_json("mistakes.json", {"updated_utc": datetime.now(timezone.utc).isoformat(), "count": len(mistakes_copy), "mistakes": mistakes_copy}, f"Self-audit ({len(mistakes_copy)} mistakes)")
    if can_s: github_write_json("robot_stats.json", stats, f"Audit WinRate: {stats['win_rate_pct']}%")
    save_signals_to_github()


# ================= YAHOO FINANCE / NSE INDIA (INDIA + ANGEL ONE US STOCKS) =================
def _fetch_yahoo_chart_summary(yahoo_sym: str, asset_class: str) -> Optional[Dict[str, Any]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_sym)}?interval=1d&range=5d"
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=6)
        if r.status_code != 200:
            return None
        res = (r.json().get("chart", {}).get("result") or [None])[0]
        if not res:
            return None
        meta = res.get("meta", {})
        quote = (res.get("indicators", {}).get("quote") or [{}])[0]
        closes = [safe_float(x) for x in (quote.get("close") or []) if safe_float(x) > 0]
        highs = [safe_float(x) for x in (quote.get("high") or []) if safe_float(x) > 0]
        lows = [safe_float(x) for x in (quote.get("low") or []) if safe_float(x) > 0]
        vols = [safe_float(x) for x in (quote.get("volume") or []) if safe_float(x) >= 0]

        last = safe_float(meta.get("regularMarketPrice")) or (closes[-1] if closes else 0.0)
        prev_close = safe_float(meta.get("chartPreviousClose")) or (closes[-2] if len(closes) >= 2 else last)
        if last <= 0 or prev_close <= 0:
            return None
        chg_pct = ((last - prev_close) / prev_close) * 100.0
        hi_day = safe_float(meta.get("regularMarketDayHigh")) or (highs[-1] if highs else last)
        lo_day = safe_float(meta.get("regularMarketDayLow")) or (lows[-1] if lows else last)
        vol = safe_float(meta.get("regularMarketVolume")) or (vols[-1] if vols else 0.0)
        turnover = vol * last

        return {
            "symbol": yahoo_sym,
            "display_symbol": yahoo_sym.replace(".NS", "").replace(".BO", ""),
            "raw_symbol": yahoo_sym,
            "exchange": "NSE" if asset_class == "INDIA" else "US",
            "asset_class": asset_class,
            "currency": "INR" if asset_class == "INDIA" else "USD",
            "last": last,
            "change_24h": chg_pct,
            "high_24h": max(hi_day, last),
            "low_24h": min(lo_day, last) if lo_day > 0 else last,
            "vol_usdt": max(turnover, 500_000.0),
            "on_coinswitch": False,
        }
    except Exception:
        return None


def fetch_yahoo_candles(yahoo_sym: str, tf: str) -> List[Dict[str, float]]:
    yf_map = {
        "00s": ("1m", "1d"),
        "5m": ("5m", "5d"),
        "15m": ("15m", "5d"),
        "1H": ("60m", "1mo"),
        "4H": ("60m", "3mo"),
        "1D": ("1d", "1y"),
        "1W": ("1wk", "2y"),
        "1M": ("1mo", "5y"),
        "1Y": ("1mo", "10y"),
    }
    iv, rng = yf_map.get(tf, ("60m", "1mo"))
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_sym)}?interval={iv}&range={rng}"
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=8)
        if r.status_code != 200:
            return []
        res = (r.json().get("chart", {}).get("result") or [None])[0]
        if not res:
            return []
        ts_list = res.get("timestamp") or []
        q = (res.get("indicators", {}).get("quote") or [{}])[0]
        opens, highs, lows, closes, vols = q.get("open") or [], q.get("high") or [], q.get("low") or [], q.get("close") or [], q.get("volume") or []
        candles = []
        for i in range(len(ts_list)):
            c = safe_float(closes[i] if i < len(closes) else 0)
            o = safe_float(opens[i] if i < len(opens) else c)
            h = safe_float(highs[i] if i < len(highs) else c)
            l = safe_float(lows[i] if i < len(lows) else c)
            v = safe_float(vols[i] if i < len(vols) else 0)
            if c > 0 and o > 0:
                candles.append({"t": int(ts_list[i]), "o": o, "h": max(h, o, c), "l": min(l if l > 0 else c, o, c), "c": c, "v": v})
        if tf == "4H" and len(candles) >= 8:
            candles = _aggregate_candles(candles, 4)
        elif tf == "1Y" and len(candles) >= 12:
            candles = _aggregate_candles(candles, 12)
        return candles[-120:]
    except Exception:
        return []


def fetch_nse_live_gainer_symbols() -> List[str]:
    syms = list(INDIA_NSE_WATCHLIST)
    try:
        s = requests.Session()
        s.get("https://www.nseindia.com", headers={**HTTP_HEADERS, "Accept": "text/html"}, timeout=5)
        r = s.get("https://www.nseindia.com/api/live-analysis-variations?index=gainers", headers={**HTTP_HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=6)
        if r.status_code == 200:
            data = r.json()
            for bucket in ("FOSec", "allSec", "NIFTY", "BANKNIFTY"):
                rows = (data.get(bucket) or {}).get("data") or []
                for row in rows[:20]:
                    sym = str(row.get("symbol") or "").strip().upper()
                    if sym and sym.replace("&", "").replace("-", "").isalnum():
                        ns = f"{sym}.NS"
                        if ns not in syms:
                            syms.insert(0, ns)
    except Exception:
        pass
    return list(dict.fromkeys(syms))[:95]


def fetch_us_live_gainer_symbols() -> List[str]:
    syms = list(US_ANGEL_WATCHLIST)
    try:
        r = HTTP_SESSION.get("https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=false&scrIds=day_gainers&count=25", headers=HTTP_HEADERS, timeout=6)
        if r.status_code == 200:
            quotes = ((r.json().get("finance", {}).get("result") or [{}])[0]).get("quotes") or []
            for q in quotes:
                sym = str(q.get("symbol") or "").upper().strip()
                if sym and "." not in sym and "^" not in sym and len(sym) <= 6 and sym not in syms:
                    syms.insert(0, sym)
    except Exception:
        pass
    return list(dict.fromkeys(syms))[:85]


def fetch_india_gainers_universe() -> List[Dict[str, Any]]:
    syms = fetch_nse_live_gainer_symbols()
    out = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(lambda s: _fetch_yahoo_chart_summary(s, "INDIA"), syms):
            if res:
                out.append(res)
    return out


def fetch_us_gainers_universe() -> List[Dict[str, Any]]:
    syms = fetch_us_live_gainer_symbols()
    out = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(lambda s: _fetch_yahoo_chart_summary(s, "US"), syms):
            if res:
                out.append(res)
    return out


# ================= ORDER BOOK + SUB-MS TICK MICROSTRUCTURE =================
def fetch_orderbook_imbalance(symbol: str, exchange: str = "BINANCE", raw_symbol: str = "", asset_class: str = "CRYPTO") -> Dict[str, Any]:
    if asset_class != "CRYPTO":
        return {"bid_ask_ratio": 1.0, "bid_wall_px": 0.0, "ask_wall_px": 0.0, "wall_bias": "EQUITY TAPE (L1)"}
    norm_sym = normalize_symbol(symbol, "CRYPTO")
    ex = str(exchange or "BINANCE").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", "", "COINSWITCH"): ex = "BINANCE"
    raw_clean = str(raw_symbol or "")
    okx_sym = raw_clean if ex == "OKX" and "-SWAP" in raw_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_clean if ex == "GATE" and "_USDT" in raw_clean else f"{norm_sym[:-4]}_USDT"

    now = now_ts()
    with STATE_LOCK:
        cached = STATE["ob_cache"].get(norm_sym)
        if cached and (now - cached[0]) < 2.0: return dict(cached[1])

    bids, asks = [], []
    def _bin():
        try:
            r = HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/depth?symbol={norm_sym}&limit=20", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200: d = r.json(); return [(safe_float(p), safe_float(q)) for p, q in d.get("bids", [])], [(safe_float(p), safe_float(q)) for p, q in d.get("asks", [])]
        except Exception: pass
        return [], []
    def _byb():
        try:
            r = HTTP_SESSION.get(f"https://api.bybit.com/v5/market/orderbook?category=linear&symbol={norm_sym}&limit=25", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200: res = r.json().get("result", {}); return [(safe_float(p), safe_float(q)) for p, q in res.get("b", [])], [(safe_float(p), safe_float(q)) for p, q in res.get("a", [])]
        except Exception: pass
        return [], []
    def _okx():
        try:
            r = HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/books?instId={okx_sym}&sz=20", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200 and r.json().get("data"): d = r.json()["data"][0]; return [(safe_float(x[0]), safe_float(x[1])) for x in d.get("bids", [])], [(safe_float(x[0]), safe_float(x[1])) for x in d.get("asks", [])]
        except Exception: pass
        return [], []
    def _gate():
        try:
            r = HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/order_book?contract={gate_sym}&limit=20", headers=HTTP_HEADERS, timeout=4)
            if r.status_code == 200: d = r.json(); return [(safe_float(x.get("p")), safe_float(x.get("s"))) for x in d.get("bids", [])], [(safe_float(x.get("p")), safe_float(x.get("s"))) for x in d.get("asks", [])]
        except Exception: pass
        return [], []

    loaders = [_bin, _byb, _okx, _gate]
    if ex == "BYBIT": loaders = [_byb, _bin, _okx, _gate]
    elif ex == "OKX": loaders = [_okx, _bin, _byb, _gate]
    elif ex == "GATE": loaders = [_gate, _bin, _byb, _okx]
    for fn in loaders:
        bids, asks = fn()
        if bids and asks: break

    if not bids or not asks: return {"bid_ask_ratio": 1.0, "bid_wall_px": 0.0, "ask_wall_px": 0.0, "wall_bias": "NEUTRAL"}
    bid_val, ask_val = sum(p * q for p, q in bids if p > 0 and q > 0), sum(p * q for p, q in asks if p > 0 and q > 0)
    ratio = round(bid_val / max(ask_val, 1e-9), 2)
    bid_wall_px, ask_wall_px = round_price(max(bids, key=lambda x: x[0] * x[1])[0]), round_price(max(asks, key=lambda x: x[0] * x[1])[0])
    wall_bias = "BID WALL (SUPPORT)" if ratio >= 1.35 else ("ASK WALL (RESIST)" if ratio <= 0.75 else "BALANCED")
    res = {"bid_ask_ratio": ratio, "bid_wall_px": bid_wall_px, "ask_wall_px": ask_wall_px, "wall_bias": wall_bias}
    with STATE_LOCK: STATE["ob_cache"][norm_sym] = (now, dict(res))
    return res


def fetch_raw_trades(symbol: str, exchange: str = "BINANCE", raw_symbol: str = "") -> List[Dict[str, Any]]:
    norm_sym = normalize_symbol(symbol, "CRYPTO")
    ex = str(exchange or "BINANCE").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", "", "COINSWITCH"): ex = "BINANCE"
    raw_clean = str(raw_symbol or "")
    okx_sym = raw_clean if ex == "OKX" and "-SWAP" in raw_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_clean if ex == "GATE" and "_USDT" in raw_clean else f"{norm_sym[:-4]}_USDT"

    def _bin():
        try:
            r = HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={norm_sym}&limit=300", headers=HTTP_HEADERS, timeout=5)
            if r.status_code == 200 and isinstance(r.json(), list): return [{"p": safe_float(x.get("p")), "q": safe_float(x.get("q")), "t": safe_float(x.get("T")), "buy": (not bool(x.get("m")))} for x in r.json() if safe_float(x.get("p")) > 0]
        except Exception: pass
        return []
    def _byb():
        try:
            r = HTTP_SESSION.get(f"https://api.bybit.com/v5/market/recent-trade?category=linear&symbol={norm_sym}&limit=300", headers=HTTP_HEADERS, timeout=5)
            if r.status_code == 200: return sorted([{"p": safe_float(x.get("price")), "q": safe_float(x.get("size")), "t": safe_float(x.get("time")), "buy": str(x.get("side", "")).lower() == "buy"} for x in r.json().get("result", {}).get("list", []) if safe_float(x.get("price")) > 0], key=lambda x: x["t"])
        except Exception: pass
        return []
    def _okx():
        try:
            r = HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/trades?instId={okx_sym}&limit=100", headers=HTTP_HEADERS, timeout=5)
            if r.status_code == 200: return sorted([{"p": safe_float(x.get("px")), "q": safe_float(x.get("sz")), "t": safe_float(x.get("ts")), "buy": str(x.get("side", "")).lower() == "buy"} for x in r.json().get("data", []) if safe_float(x.get("px")) > 0], key=lambda x: x["t"])
        except Exception: pass
        return []
    def _gate():
        try:
            r = HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/trades?contract={gate_sym}&limit=200", headers=HTTP_HEADERS, timeout=5)
            if r.status_code == 200 and isinstance(r.json(), list): return sorted([{"p": safe_float(x.get("price")), "q": abs(safe_float(x.get("size"))), "t": safe_float(x.get("create_time_ms")) or safe_float(x.get("create_time")) * 1000.0, "buy": safe_float(x.get("size")) > 0} for x in r.json() if safe_float(x.get("price")) > 0], key=lambda x: x["t"])
        except Exception: pass
        return []

    if ex == "BYBIT": return _byb() or _bin() or _okx() or _gate()
    if ex == "OKX": return _okx() or _bin() or _byb() or _gate()
    if ex == "GATE": return _gate() or _bin() or _byb() or _okx()
    return _bin() or _byb() or _okx() or _gate()


def analyze_tick_microstructure(symbol: str, exchange: str = "BINANCE", raw_symbol: str = "", asset_class: str = "CRYPTO", candles_1m: Optional[List[Dict[str, float]]] = None) -> Dict[str, Any]:
    t_start_ns = time.perf_counter_ns()
    if asset_class != "CRYPTO":
        bars = candles_1m or fetch_yahoo_candles(symbol, "00s")
        if len(bars) >= 6:
            last, prev = bars[-1], bars[-2]
            avg_v = max(float(np.mean([b["v"] for b in bars[-15:-1]]) or 1.0), 1.0)
            vol_ratio = round(last["v"] / avg_v, 2)
            bull_bars = sum(1 for b in bars[-8:] if b["c"] >= b["o"])
            buy_pct = round(clamp((bull_bars / 8.0) * 70.0 + (20.0 if last["c"] >= prev["c"] else 0.0), 20.0, 85.0), 1)
            beh = "🟢 BUYER SURGE" if (vol_ratio >= 1.2 and buy_pct >= 60) else ("🛡️ DIP ABSORPTION" if buy_pct >= 55 else ("🔴 SELLER DUMP" if buy_pct <= 40 else "⚖️ EQUITY 1M FLOW"))
            proc_ms = round(max((time.perf_counter_ns() - t_start_ns) / 1_000_000.0, 0.01), 3)
            return {"tick_freq_hz": vol_ratio, "avg_gap_ms": 0.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": buy_pct, "micro_velocity_pct": round((last["c"] - bars[-4]["c"]) / max(bars[-4]["c"], 1e-9) * 100.0, 2), "behavior": beh, "proc_ms": proc_ms, "trade_count": len(bars)}
        return {"tick_freq_hz": 1.0, "avg_gap_ms": 0.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": 52.0, "micro_velocity_pct": 0.0, "behavior": "⚖️ EQUITY 1M FLOW", "proc_ms": 0.02, "trade_count": 0}

    norm_sym = normalize_symbol(symbol, "CRYPTO")
    now = now_ts()
    with STATE_LOCK:
        cached = STATE["micro_cache"].get(norm_sym)
        if cached and (now - cached[0]) < 2.0: return dict(cached[1])

    trades = fetch_raw_trades(norm_sym, exchange, raw_symbol)
    t_start_ns = time.perf_counter_ns()
    if len(trades) < 8:
        return {"tick_freq_hz": 0.0, "avg_gap_ms": 0.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": 50.0, "micro_velocity_pct": 0.0, "behavior": "⚖️ LOW TAPE", "proc_ms": 0.02, "trade_count": len(trades)}

    prices, qtys, times, buys = np.array([tr["p"] for tr in trades], dtype=np.float64), np.array([tr["q"] for tr in trades], dtype=np.float64), np.array([tr["t"] for tr in trades], dtype=np.float64), np.array([tr["buy"] for tr in trades], dtype=bool)
    span_sec = max((times[-1] - times[0]) / 1000.0, 0.25)
    freq_hz = round(len(trades) / span_sec, 2)
    gaps = np.maximum(np.diff(times), 0.0)
    avg_gap_ms = round(float(np.mean(gaps)), 2) if len(gaps) else 0.0
    sub_ms_burst_pct = round(float(np.mean(gaps <= 1.0) * 100.0), 1) if len(gaps) else 0.0
    quote_vols = prices * qtys
    taker_buy_pct = round((float(np.sum(quote_vols[buys])) / max(float(np.sum(quote_vols)), 1e-9)) * 100.0, 1)
    half = max(1, len(prices) // 2)
    p_first, p_last = float(np.mean(prices[:half])), float(prices[-1])
    micro_vel = round(((p_last - p_first) / max(p_first, 1e-9)) * 100.0, 3)

    if freq_hz >= 12.0 and taker_buy_pct >= 60.0 and micro_vel >= 0.0: behavior = "🟢 BUYER SURGE"
    elif freq_hz >= 8.0 and taker_buy_pct >= 58.0 and micro_vel < 0.0: behavior = "🛡️ DIP ABSORPTION"
    elif sub_ms_burst_pct >= 45.0 and taker_buy_pct >= 55.0: behavior = "⚡ HFT BUY CLUSTER"
    elif freq_hz >= 10.0 and taker_buy_pct <= 40.0 and micro_vel <= 0.0: behavior = "🔴 SELLER DUMP"
    elif sub_ms_burst_pct >= 45.0 and taker_buy_pct <= 44.0: behavior = "⚠️ HFT SELL CLUSTER"
    else: behavior = "⚖️ BALANCED FLOW"

    proc_ms = round(max((time.perf_counter_ns() - t_start_ns) / 1_000_000.0, 0.005), 3)
    res = {"tick_freq_hz": freq_hz, "avg_gap_ms": avg_gap_ms, "sub_ms_burst_pct": sub_ms_burst_pct, "taker_buy_pct": taker_buy_pct, "micro_velocity_pct": micro_vel, "behavior": behavior, "proc_ms": proc_ms, "trade_count": len(trades)}
    with STATE_LOCK: STATE["micro_cache"][norm_sym] = (now, dict(res))
    return res


# ================= CRYPTO TICKERS =================
def _coinswitch_sign_headers(method: str, path: str, params: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], str]:
    if not (COINSWITCH_API_KEY and COINSWITCH_SECRET_KEY and HAS_CRYPTOGRAPHY and ed25519 is not None): return {}, path
    if params: path = path + ("&" if "?" in path else "?") + urllib.parse.urlencode(params)
    decoded_path = urllib.parse.unquote_plus(path)
    epoch = str(now_ms())
    priv = ed25519.Ed25519PrivateKey.from_private_bytes(bytes.fromhex(COINSWITCH_SECRET_KEY))
    return {"Content-Type": "application/json", "X-AUTH-APIKEY": COINSWITCH_API_KEY, "X-AUTH-SIGNATURE": priv.sign((method.upper() + decoded_path + epoch).encode("utf-8")).hex(), "X-AUTH-EPOCH": epoch}, path


def fetch_coinswitch_futures_tickers(min_vol_usdt: float = 200_000.0) -> List[Dict[str, Any]]:
    if not (COINSWITCH_API_KEY and COINSWITCH_SECRET_KEY and HAS_CRYPTOGRAPHY): return []
    out = []
    try:
        headers, path = _coinswitch_sign_headers("GET", "/trade/api/v2/futures/all-pairs/ticker", {"exchange": "EXCHANGE_2"})
        r = HTTP_SESSION.get(COINSWITCH_BASE_URL + path, headers=headers, timeout=10)
        if r.status_code != 200: return out
        data = r.json().get("data", r.json())
        items = data.items() if isinstance(data, dict) else enumerate(data if isinstance(data, list) else [])
        for k, row in items:
            if not isinstance(row, dict): continue
            raw_sym = str(row.get("symbol") or (k if isinstance(k, str) else "")).upper()
            if not raw_sym.endswith("USDT"): continue
            sym = normalize_symbol(raw_sym, "CRYPTO")
            if not is_valid_symbol(sym, "CRYPTO"): continue
            last, open24 = safe_float(row.get("last_price") or row.get("lastPrice") or row.get("close") or row.get("c")), safe_float(row.get("open_price") or row.get("open24h") or row.get("o"))
            chg_pct = safe_float(row.get("percentage_change") or row.get("price_change_percent") or row.get("change_24h"), 0.0)
            if chg_pct == 0.0 and last > 0 and open24 > 0: chg_pct = ((last - open24) / open24) * 100.0
            vol_usdt = safe_float(row.get("quote_volume") or row.get("volume_24h") or row.get("turnover_24h"), 0.0) or (safe_float(row.get("base_volume") or row.get("volume"), 0.0) * last)
            if last <= 0 or (min_vol_usdt > 0 and 0 < vol_usdt < min_vol_usdt): continue
            out.append({"symbol": sym, "display_symbol": sym, "raw_symbol": raw_sym, "exchange": "COINSWITCH", "asset_class": "CRYPTO", "currency": "USD", "last": last, "change_24h": chg_pct, "high_24h": safe_float(row.get("high_price") or row.get("high_24h") or row.get("h"), last), "low_24h": safe_float(row.get("low_price") or row.get("low_24h") or row.get("l"), last), "vol_usdt": max(vol_usdt, 300_000.0)})
    except Exception: pass
    return out


def fetch_okx_swap_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    out = []
    try:
        r = HTTP_SESSION.get("https://www.okx.com/api/v5/market/tickers?instType=SWAP", headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200: return out
        for row in r.json().get("data", []):
            inst = row.get("instId", "")
            if not inst.endswith("-USDT-SWAP"): continue
            sym = normalize_symbol(inst, "CRYPTO")
            if not is_valid_symbol(sym, "CRYPTO"): continue
            last, open24, vol_ccy = safe_float(row.get("last")), safe_float(row.get("open24h")), safe_float(row.get("volCcy24h"))
            vol_usdt = vol_ccy * last if vol_ccy > 0 else 0.0
            if last <= 0 or open24 <= 0 or vol_usdt < min_vol_usdt: continue
            out.append({"symbol": sym, "display_symbol": sym, "raw_symbol": inst, "exchange": "OKX", "asset_class": "CRYPTO", "currency": "USD", "last": last, "change_24h": ((last - open24) / open24) * 100.0, "high_24h": safe_float(row.get("high24h"), last), "low_24h": safe_float(row.get("low24h"), last), "vol_usdt": vol_usdt})
    except Exception: pass
    return out


def fetch_gate_futures_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    out = []
    try:
        r = HTTP_SESSION.get("https://api.gateio.ws/api/v4/futures/usdt/tickers", headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200 or not isinstance(r.json(), list): return out
        for row in r.json():
            contract = row.get("contract", "")
            if not contract.endswith("_USDT"): continue
            sym = normalize_symbol(contract, "CRYPTO")
            if not is_valid_symbol(sym, "CRYPTO"): continue
            last, vol_usdt = safe_float(row.get("last")), safe_float(row.get("volume_24h_quote")) or safe_float(row.get("volume_24h_settle"))
            if last <= 0 or vol_usdt < min_vol_usdt: continue
            out.append({"symbol": sym, "display_symbol": sym, "raw_symbol": contract, "exchange": "GATE", "asset_class": "CRYPTO", "currency": "USD", "last": last, "change_24h": safe_float(row.get("change_percentage")), "high_24h": safe_float(row.get("high_24h"), last), "low_24h": safe_float(row.get("low24h"), last), "vol_usdt": vol_usdt})
    except Exception: pass
    return out


def fetch_binance_futures_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    out = []
    try:
        r = HTTP_SESSION.get("https://fapi.binance.com/fapi/v1/ticker/24hr", headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200 or not isinstance(r.json(), list): return out
        for row in r.json():
            raw_s = row.get("symbol", "")
            if not raw_s.endswith("USDT"): continue
            sym = normalize_symbol(raw_s, "CRYPTO")
            if not is_valid_symbol(sym, "CRYPTO"): continue
            last, vol_usdt = safe_float(row.get("lastPrice")), safe_float(row.get("quoteVolume"))
            if last <= 0 or vol_usdt < min_vol_usdt: continue
            out.append({"symbol": sym, "display_symbol": sym, "raw_symbol": raw_s, "exchange": "BINANCE", "asset_class": "CRYPTO", "currency": "USD", "last": last, "change_24h": safe_float(row.get("priceChangePercent")), "high_24h": safe_float(row.get("highPrice"), last), "low_24h": safe_float(row.get("lowPrice"), last), "vol_usdt": vol_usdt})
    except Exception: pass
    return out


def fetch_bybit_futures_tickers(min_vol_usdt: float = 250_000.0) -> List[Dict[str, Any]]:
    out = []
    try:
        r = HTTP_SESSION.get("https://api.bybit.com/v5/market/tickers?category=linear", headers=HTTP_HEADERS, timeout=10)
        if r.status_code != 200: return out
        for row in r.json().get("result", {}).get("list", []):
            raw_s = row.get("symbol", "")
            if not raw_s.endswith("USDT"): continue
            sym = normalize_symbol(raw_s, "CRYPTO")
            if not is_valid_symbol(sym, "CRYPTO"): continue
            last, vol_usdt = safe_float(row.get("lastPrice")), safe_float(row.get("turnover24h"))
            if last <= 0 or vol_usdt < min_vol_usdt: continue
            out.append({"symbol": sym, "display_symbol": sym, "raw_symbol": raw_s, "exchange": "BYBIT", "asset_class": "CRYPTO", "currency": "USD", "last": last, "change_24h": safe_float(row.get("price24hPcnt")) * 100.0, "high_24h": safe_float(row.get("highPrice24h"), last), "low_24h": safe_float(row.get("lowPrice24h"), last), "vol_usdt": vol_usdt})
    except Exception: pass
    return out


def _compute_movement_metrics(item: Dict[str, Any]) -> Tuple[float, float, float]:
    last = max(item["last"], 1e-9)
    hi, lo = max(item.get("high_24h", last), last), min(item.get("low_24h", last), last)
    range_pct, dd_pct = ((hi - lo) / max(lo, 1e-9)) * 100.0, ((hi - last) / max(hi, 1e-9)) * 100.0
    liq = min(math.log10(max(item["vol_usdt"], 1.0)), 10.0) * 2.5
    score = (item["change_24h"] * 2.2) + (range_pct * 1.15) + (30.0 if 1.2 <= dd_pct <= 24.0 else 5.0) + liq
    return round(range_pct, 2), round(dd_pct, 2), round(score, 2)


def fetch_top_multi_market_universe(market_filter: str = "ALL") -> List[Dict[str, Any]]:
    mf = market_filter.upper() if market_filter.upper() in VALID_MARKETS else "ALL"
    all_items: List[Dict[str, Any]] = []
    universe_count = 0

    if mf in ("ALL", "CRYPTO"):
        min_vol = 350_000.0
        cs_list = fetch_coinswitch_futures_tickers(min_vol)
        all_raw = fetch_binance_futures_tickers(min_vol) + fetch_bybit_futures_tickers(min_vol) + fetch_okx_swap_tickers(min_vol) + fetch_gate_futures_tickers(min_vol) + cs_list
        cs_symbols = {x["symbol"] for x in cs_list}
        merged: Dict[str, Dict[str, Any]] = {}
        for item in all_raw:
            sym = item["symbol"]
            if COINSWITCH_STRICT_FILTER and cs_symbols and sym not in cs_symbols: continue
            item["on_coinswitch"] = (sym in cs_symbols)
            if sym not in merged or item["vol_usdt"] > merged[sym]["vol_usdt"]:
                if sym in cs_symbols: item["on_coinswitch"] = True
                merged[sym] = item
        universe_count += len(merged)
        with STATE_LOCK: STATE["last_ticker_map"].update(merged)
        c_movers = []
        for item in merged.values():
            rng, dd, mvs = _compute_movement_metrics(item)
            item["range_24h_pct"], item["drawdown_pct"], item["movement_score"] = rng, dd, mvs + (35.0 if item.get("on_coinswitch") else 0.0)
            if item["change_24h"] >= 4.0 or (item["change_24h"] >= 2.0 and rng >= 10.0):
                c_movers.append(item)
        c_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(c_movers[:(45 if mf == "ALL" else 90)])

    if mf in ("ALL", "INDIA"):
        in_raw = fetch_india_gainers_universe()
        universe_count += len(in_raw)
        with STATE_LOCK:
            for item in in_raw: STATE["last_ticker_map"][item["symbol"]] = item
        in_movers = []
        for item in in_raw:
            rng, dd, mvs = _compute_movement_metrics(item)
            item["range_24h_pct"], item["drawdown_pct"], item["movement_score"] = rng, dd, mvs + 15.0
            if item["change_24h"] >= 1.5 or (item["change_24h"] >= 0.6 and rng >= 2.8) or item["change_24h"] <= -3.0:
                in_movers.append(item)
        in_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(in_movers[:(35 if mf == "ALL" else 70)])

    if mf in ("ALL", "US"):
        us_raw = fetch_us_gainers_universe()
        universe_count += len(us_raw)
        with STATE_LOCK:
            for item in us_raw: STATE["last_ticker_map"][item["symbol"]] = item
        us_movers = []
        for item in us_raw:
            rng, dd, mvs = _compute_movement_metrics(item)
            item["range_24h_pct"], item["drawdown_pct"], item["movement_score"] = rng, dd, mvs + 15.0
            if item["change_24h"] >= 1.8 or (item["change_24h"] >= 0.8 and rng >= 3.2) or item["change_24h"] <= -3.5:
                us_movers.append(item)
        us_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(us_movers[:(35 if mf == "ALL" else 70)])

    with STATE_LOCK:
        STATE["robot_stats"]["coins_scanned_universe"] = universe_count
        locked_syms = {s["symbol"] for s in STATE["signals"] if not s.get("audited")}
        top_radar = sorted(all_items, key=lambda x: (x["change_24h"] * 0.65 + x["range_24h_pct"] * 0.35), reverse=True)
        STATE["top_gainers"] = [{
            "symbol": g["symbol"], "display_symbol": g.get("display_symbol", g["symbol"]),
            "exchange": g["exchange"], "asset_class": g["asset_class"], "currency": g["currency"],
            "last": round_price(g["last"]), "change_24h": round(g["change_24h"], 2), "range_24h_pct": g["range_24h_pct"],
            "vol_m": round(g["vol_usdt"] / 1_000_000.0, 2), "drawdown_pct": g["drawdown_pct"],
            "status": "✅ PIVOT LOCKED" if g["symbol"] in locked_syms else ("🎯 PIVOT ZONE NEAR" if 0.8 <= g["drawdown_pct"] <= 20.0 else "🚀 PUMPING AT PEAK"),
        } for g in top_radar[:24]]

    return all_items[:MAX_SCAN_CANDIDATES]


def _aggregate_candles(candles: List[Dict[str, float]], factor: int) -> List[Dict[str, float]]:
    if not candles or factor <= 1: return candles
    return [{"t": c[0]["t"], "o": c[0]["o"], "h": max(x["h"] for x in c), "l": min(x["l"] for x in c), "c": c[-1]["c"], "v": sum(x["v"] for x in c)} for c in (candles[i : i + factor] for i in range(0, len(candles), factor)) if c]


def fetch_single_live_ticker(symbol: str, exchange: str = "BINANCE", raw_symbol: str = "", asset_class: str = "") -> Optional[float]:
    ac = detect_asset_class(symbol, exchange, asset_class)
    if ac in ("INDIA", "US"):
        sym = normalize_symbol(symbol, ac)
        summary = _fetch_yahoo_chart_summary(sym, ac)
        if summary and summary["last"] > 0:
            price = summary["last"]
            with STATE_LOCK:
                STATE["last_ticker_map"][sym] = summary
                usd_inr = STATE["macro"]["usd_inr"]
                for sig in STATE["signals"]:
                    if sig["symbol"] == sym:
                        sig["live_price"] = round_price(price)
                        sig["live_price_inr"] = round(price, 2) if ac == "INDIA" else round(price * usd_inr, 2)
            return price
        return None

    norm_sym = normalize_symbol(symbol, "CRYPTO")
    ex = str(exchange or "BINANCE").upper()
    if ex in ("UNDEFINED", "NULL", "NONE", "", "COINSWITCH"): ex = "BINANCE"
    raw_clean = str(raw_symbol or "")
    okx_sym = raw_clean if ex == "OKX" and "-SWAP" in raw_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_clean if ex == "GATE" and "_USDT" in raw_clean else f"{norm_sym[:-4]}_USDT"

    price, loaders = 0.0, [
        lambda: HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/ticker/price?symbol={norm_sym}", headers=HTTP_HEADERS, timeout=4),
        lambda: HTTP_SESSION.get(f"https://api.bybit.com/v5/market/tickers?category=linear&symbol={norm_sym}", headers=HTTP_HEADERS, timeout=4),
        lambda: HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/ticker?instId={okx_sym}", headers=HTTP_HEADERS, timeout=4),
        lambda: HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/tickers?contract={gate_sym}", headers=HTTP_HEADERS, timeout=4),
    ]
    if ex == "BYBIT": loaders = [loaders[1], loaders[0], loaders[2], loaders[3]]
    elif ex == "OKX": loaders = [loaders[2], loaders[0], loaders[1], loaders[3]]
    elif ex == "GATE": loaders = [loaders[3], loaders[0], loaders[1], loaders[2]]

    for fn in loaders:
        try:
            r = fn()
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and "data" in j and j["data"]: price = safe_float(j["data"][0].get("last"))
                elif isinstance(j, dict) and "result" in j and j["result"].get("list"): price = safe_float(j["result"]["list"][0].get("lastPrice"))
                elif isinstance(j, dict) and "price" in j: price = safe_float(j.get("price"))
                elif isinstance(j, list) and j: price = safe_float(j[0].get("last"))
                if price > 0: break
        except Exception: continue

    if price > 0:
        with STATE_LOCK:
            cur = STATE["last_ticker_map"].get(norm_sym, {"symbol": norm_sym, "exchange": ex, "raw_symbol": raw_clean, "asset_class": "CRYPTO", "change_24h": 0.0, "vol_usdt": 0.0})
            cur["last"] = price
            STATE["last_ticker_map"][norm_sym] = cur
            usd_inr = STATE["macro"]["usd_inr"]
            for sig in STATE["signals"]:
                if sig["symbol"] == norm_sym: sig["live_price"], sig["live_price_inr"] = round_price(price), round(price * usd_inr, 2)
        return price
    return None


def fetch_candles(symbol: str, exchange: str, raw_symbol: str, tf: str, limit: int = 120, asset_class: str = "") -> List[Dict[str, float]]:
    ac = detect_asset_class(symbol, exchange, asset_class)
    norm_sym = normalize_symbol(symbol, ac)
    ex = str(exchange or ("NSE" if ac == "INDIA" else ("US" if ac == "US" else "BINANCE"))).upper()
    if ex in ("UNDEFINED", "NULL", "NONE", "", "COINSWITCH"):
        ex = "NSE" if ac == "INDIA

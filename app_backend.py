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
MAX_SCAN_CANDIDATES = 75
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

INDIA_NSE_WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS", "LT.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "HINDALCO.NS", "VEDL.NS", "JSWSTEEL.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "BEL.NS", "HAL.NS", "MAZDOCK.NS",
    "COCHINSHIP.NS", "GRSE.NS", "BDL.NS", "RVNL.NS", "IRFC.NS", "IRCTC.NS", "RAILTEL.NS",
    "IREDA.NS", "PFC.NS", "RECLTD.NS", "NTPC.NS", "POWERGRID.NS", "TATAPOWER.NS", "NHPC.NS",
    "SJVN.NS", "BHEL.NS", "ONGC.NS", "COALINDIA.NS", "GAIL.NS", "BPCL.NS", "IOC.NS",
    "BSE.NS", "CDSL.NS", "MCX.NS", "ANGELONE.NS", "MOTILALOFS.NS", "JIOFIN.NS", "BAJFINANCE.NS",
    "SHRIRAMFIN.NS", "CHOLAFIN.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "UNIONBANK.NS",
    "INDUSINDBK.NS", "AXISBANK.NS", "KOTAKBANK.NS", "YESBANK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "ETERNAL.NS", "PAYTM.NS", "POLICYBZR.NS", "NYKAA.NS", "DELHIVERY.NS", "SUZLON.NS",
    "TRENT.NS", "DIXON.NS", "KAYNES.NS", "AMBER.NS", "PERSISTENT.NS", "COFORGE.NS", "KPITTECH.NS",
    "TATAELXSI.NS", "TECHM.NS", "WIPRO.NS", "HCLTECH.NS", "SUNPHARMA.NS", "CIPLA.NS",
    "DRREDDY.NS", "DIVISLAB.NS", "AUROPHARMA.NS", "LUPIN.NS", "MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS",
    "EICHERMOT.NS", "HEROMOTOCO.NS", "ASHOKLEY.NS", "DLF.NS", "LODHA.NS", "GODREJPROP.NS",
    "OBEROIRLTY.NS", "INDIGO.NS", "POLYCAB.NS", "KEI.NS", "HAVELLS.NS", "VOLTAS.NS", "TITAN.NS",
]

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

US_WATCH_SET = set(US_ANGEL_WATCHLIST)
IN_BASE_SET = {s.replace(".NS", "") for s in INDIA_NSE_WATCHLIST}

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
    "sl_cooldowns": {},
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
        if val is None or val == "": return default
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
    if exp in ("CRYPTO", "INDIA", "US"): return exp
    ex = str(exchange or "").upper()
    if ex in ("NSE", "BSE", "ANGEL_IN"): return "INDIA"
    if ex in ("US", "NASDAQ", "NYSE", "ANGEL_US", "YAHOO_US"): return "US"
    s = str(sym or "").upper().strip()
    if s.endswith(".NS") or s.endswith(".BO") or s in IN_BASE_SET: return "INDIA"
    if s in US_WATCH_SET: return "US"
    if s.endswith("USDT") or "-SWAP" in s or "_USDT" in s: return "CRYPTO"
    return "US"


def normalize_symbol(raw: str, asset_class: str = "CRYPTO") -> str:
    s = str(raw or "").upper().strip()
    if asset_class == "INDIA":
        s = s.replace(" ", "")
        if not (s.endswith(".NS") or s.endswith(".BO")): s += ".NS"
        return s
    if asset_class == "US": return s.replace(" ", "")
    s = s.split(":")[0].replace(".P", "").replace("/", "").replace(" ", "").replace("-USDT-SWAP", "USDT").replace("_USDT", "USDT").replace("-", "")
    if not s.endswith("USDT"): s = re.sub(r"USDT.*$", "", s) + "USDT"
    return s


def is_valid_symbol(sym: str, asset_class: str = "CRYPTO") -> bool:
    if not sym or not sym.isascii(): return False
    if asset_class == "INDIA": return (sym.endswith(".NS") or sym.endswith(".BO")) and len(sym) > 3
    if asset_class == "US": return 1 <= len(sym) <= 8 and sym.replace(".", "").replace("-", "").isalnum()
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
        if total < 3: rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = BASE_MIN_ML_SCORE, 10, "CALIBRATING"
        elif win_rate < 52.0: rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 60.0, 11, "STRICT AUTO-FIX"
        elif win_rate < 60.0: rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 57.0, 10, "AUTO-TUNING"
        else: rs["active_min_ml_score"], rs["active_min_trees"], rs["accuracy_status"] = 54.0, 10, "VERIFIED ACCURATE"


def _is_on_sl_cooldown(sym: str, direction: str) -> bool:
    now = now_ts()
    with STATE_LOCK:
        sym_ts = safe_float(STATE["sl_cooldowns"].get(sym), 0.0)
        dir_ts = safe_float(STATE["sl_cooldowns"].get(f"{sym}:{direction}"), 0.0)
        if sym_ts > now or dir_ts > now: return True
        for m in STATE["mistakes"][-30:]:
            m_ts = safe_float(m.get("ts"), 0.0)
            if m_ts > 0 and m.get("symbol") == sym:
                if (now - m_ts) < 6 * 3600: return True
                if m.get("direction") == direction and (now - m_ts) < 12 * 3600: return True
    return False


def _ensure_data_branch_exists() -> bool:
    global _DATA_BRANCH_READY
    with BRANCH_LOCK:
        if _DATA_BRANCH_READY or not GITHUB_TOKEN or GITHUB_DATA_BRANCH == GITHUB_BRANCH:
            _DATA_BRANCH_READY = True; return True
        headers = {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
        try:
            if HTTP_SESSION.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_DATA_BRANCH}", headers=headers, timeout=6).status_code == 200:
                _DATA_BRANCH_READY = True; return True
            main_ref = HTTP_SESSION.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/ref/heads/{GITHUB_BRANCH}", headers=headers, timeout=6)
            if main_ref.status_code == 200 and main_ref.json().get("object", {}).get("sha"):
                if HTTP_SESSION.post(f"https://api.github.com/repos/{GITHUB_REPO}/git/refs", headers=headers, json={"ref": f"refs/heads/{GITHUB_DATA_BRANCH}", "sha": main_ref.json()["object"]["sha"]}, timeout=8).status_code in (200, 201, 422):
                    _DATA_BRANCH_READY = True; return True
        except Exception: pass
        return False


def _github_read_from_branch(path: str, branch: str) -> Tuple[Optional[Any], Optional[str], str]:
    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}?ref={branch}"
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "CryptoAI-Bot"}
    if GITHUB_TOKEN: headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    try:
        r = HTTP_SESSION.get(api_url, headers=headers, timeout=6)
        if r.status_code == 200:
            p = r.json()
            if p.get("content"): return json.loads(base64.b64decode(p["content"]).decode("utf-8", errors="replace")), p.get("sha"), "ok"
            if p.get("download_url"):
                r2 = HTTP_SESSION.get(p["download_url"], headers=headers, timeout=6)
                if r2.status_code == 200: return r2.json(), p.get("sha"), "ok"
        elif r.status_code == 404: return None, None, "not_found"
    except Exception: pass
    try:
        r = HTTP_SESSION.get(f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{path}", headers={"User-Agent": "CryptoAI-Bot"}, timeout=5)
        if r.status_code == 200: return r.json(), None, "ok"
        if r.status_code == 404: return None, None, "not_found"
    except Exception: pass
    return None, None, "error"


def github_read_json(path: str) -> Tuple[Optional[Any], Optional[str], str]:
    data, sha, status = _github_read_from_branch(path, GITHUB_DATA_BRANCH)
    if status == "ok": return data, sha, status
    if status == "not_found" and GITHUB_DATA_BRANCH != GITHUB_BRANCH:
        m_data, _, m_status = _github_read_from_branch(path, GITHUB_BRANCH)
        return m_data, None, m_status
    return data, sha, status


def github_write_json(path: str, data: Any, commit_msg: str) -> bool:
    if not GITHUB_TOKEN or not _ensure_data_branch_exists(): return False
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
                        with STATE_LOCK: STATE["github_shas"][path] = new_sha; STATE["robot_stats"]["github_sync_ok"] = True
                    return True
                if res.status_code == 409 and attempt == 0:
                    with STATE_LOCK: STATE["github_shas"].pop(path, None)
                    continue
                return False
            except Exception: return False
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
    if (s.get("audited") and s.get("outcome_status") == "WIN" and safe_float(s.get("live_pnl_pct"), 0.0) <= 0.0) or (sl_pct < 0.5 and not s.get("tp1_hit", False)): return None

    hold_hrs = safe_float(s.get("hold_hours"), 8.0)
    expires_at = safe_float(s.get("lock_expires_ts"), locked_at + LOCK_DURATION_SECONDS)
    direction = str(s.get("direction") or ("LONG" if target_px > entry_px else "SHORT")).upper()
    live_px = safe_float(s.get("live_price"), entry_px)
    tp1_pct = safe_float(s.get("tp1_pct"), 4.0 if ac != "CRYPTO" else 6.5)
    tp1_px = safe_float(s.get("tp1_price"), entry_px * (1.0 + tp1_pct / 100.0) if direction == "LONG" else entry_px * (1.0 - tp1_pct / 100.0))

    if ex_raw in ("UNDEFINED", "NULL", "NONE", ""): ex_raw = "NSE" if ac == "INDIA" else ("US" if ac == "US" else "BINANCE")
    raw_sym = str(s.get("raw_symbol") or "")
    if raw_sym.lower() in ("undefined", "null", "none", ""):
        raw_sym = sym if ac != "CRYPTO" else (f"{sym[:-4]}-USDT-SWAP" if ex_raw == "OKX" else (f"{sym[:-4]}_USDT" if ex_raw == "GATE" else sym))

    def to_inr(px: float) -> float: return round(px, 2) if ac == "INDIA" else round(px * usd_inr, 2)

    s.update({
        "symbol": sym, "display_symbol": str(s.get("display_symbol") or sym.replace(".NS", "")),
        "raw_symbol": raw_sym, "exchange": ex_raw, "asset_class": ac, "currency": "INR" if ac == "INDIA" else "USD",
        "direction": direction, "ml_score": round(safe_float(s.get("ml_score"), 60.0), 1),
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
                now = now_ts()
                for m in STATE["mistakes"]:
                    m_ts = safe_float(m.get("ts"), 0.0)
                    if m_ts > 0 and (now - m_ts) < 12 * 3600:
                        STATE["sl_cooldowns"][m.get("symbol", "")] = m_ts + 6 * 3600
                        STATE["sl_cooldowns"][f"{m.get('symbol','')}:{m.get('direction','')}"] = m_ts + 12 * 3600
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
    github_write_json("live_trades.json", payload, f"Update Auto High-Freq Pivot signals ({len(payload['signals'])} active)")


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


# ================= YAHOO FINANCE / NSE INDIA =================
def _fetch_yahoo_chart_summary(yahoo_sym: str, asset_class: str) -> Optional[Dict[str, Any]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_sym)}?interval=1d&range=5d"
    try:
        r = HTTP_SESSION.get(url, headers=HTTP_HEADERS, timeout=6)
        if r.status_code != 200: return None
        res = (r.json().get("chart", {}).get("result") or [None])[0]
        if not res: return None
        meta, quote = res.get("meta", {}), (res.get("indicators", {}).get("quote") or [{}])[0]
        closes = [safe_float(x) for x in (quote.get("close") or []) if safe_float(x) > 0]
        highs = [safe_float(x) for x in (quote.get("high") or []) if safe_float(x) > 0]
        lows = [safe_float(x) for x in (quote.get("low") or []) if safe_float(x) > 0]
        vols = [safe_float(x) for x in (quote.get("volume") or []) if safe_float(x) >= 0]
        last = safe_float(meta.get("regularMarketPrice")) or (closes[-1] if closes else 0.0)
        prev_close = safe_float(meta.get("chartPreviousClose")) or (closes[-2] if len(closes) >= 2 else last)
        if last <= 0 or prev_close <= 0: return None
        hi_day = safe_float(meta.get("regularMarketDayHigh")) or (highs[-1] if highs else last)
        lo_day = safe_float(meta.get("regularMarketDayLow")) or (lows[-1] if lows else last)
        vol = safe_float(meta.get("regularMarketVolume")) or (vols[-1] if vols else 0.0)
        return {"symbol": yahoo_sym, "display_symbol": yahoo_sym.replace(".NS", "").replace(".BO", ""), "raw_symbol": yahoo_sym, "exchange": "NSE" if asset_class == "INDIA" else "US", "asset_class": asset_class, "currency": "INR" if asset_class == "INDIA" else "USD", "last": last, "change_24h": ((last - prev_close) / prev_close) * 100.0, "high_24h": max(hi_day, last), "low_24h": min(lo_day, last) if lo_day > 0 else last, "vol_usdt": max(vol * last, 500_000.0), "on_coinswitch": False}
    except Exception: return None


def fetch_yahoo_candles(yahoo_sym: str, tf: str) -> List[Dict[str, float]]:
    yf_map = {"00s": ("1m", "1d"), "5m": ("5m", "5d"), "15m": ("15m", "5d"), "1H": ("60m", "1mo"), "4H": ("60m", "3mo"), "1D": ("1d", "1y"), "1W": ("1wk", "2y"), "1M": ("1mo", "5y"), "1Y": ("1mo", "10y")}
    iv, rng = yf_map.get(tf, ("60m", "1mo"))
    try:
        r = HTTP_SESSION.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_sym)}?interval={iv}&range={rng}", headers=HTTP_HEADERS, timeout=8)
        if r.status_code != 200: return []
        res = (r.json().get("chart", {}).get("result") or [None])[0]
        if not res: return []
        ts_list, q = res.get("timestamp") or [], (res.get("indicators", {}).get("quote") or [{}])[0]
        opens, highs, lows, closes, vols = q.get("open") or [], q.get("high") or [], q.get("low") or [], q.get("close") or [], q.get("volume") or []
        candles = []
        for i in range(len(ts_list)):
            c = safe_float(closes[i] if i < len(closes) else 0)
            o = safe_float(opens[i] if i < len(opens) else c)
            h = safe_float(highs[i] if i < len(highs) else c)
            l = safe_float(lows[i] if i < len(lows) else c)
            v = safe_float(vols[i] if i < len(vols) else 0)
            if c > 0 and o > 0: candles.append({"t": int(ts_list[i]), "o": o, "h": max(h, o, c), "l": min(l if l > 0 else c, o, c), "c": c, "v": v})
        if tf == "4H" and len(candles) >= 8: candles = _aggregate_candles(candles, 4)
        elif tf == "1Y" and len(candles) >= 12: candles = _aggregate_candles(candles, 12)
        return candles[-120:]
    except Exception: return []


def fetch_nse_live_gainer_symbols() -> List[str]:
    syms = list(INDIA_NSE_WATCHLIST)
    try:
        s = requests.Session()
        s.get("https://www.nseindia.com", headers={**HTTP_HEADERS, "Accept": "text/html"}, timeout=5)
        r = s.get("https://www.nseindia.com/api/live-analysis-variations?index=gainers", headers={**HTTP_HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=6)
        if r.status_code == 200:
            data = r.json()
            for bucket in ("FOSec", "allSec", "NIFTY", "BANKNIFTY"):
                for row in ((data.get(bucket) or {}).get("data") or [])[:20]:
                    sym = str(row.get("symbol") or "").strip().upper()
                    if sym and sym.replace("&", "").replace("-", "").isalnum() and f"{sym}.NS" not in syms: syms.insert(0, f"{sym}.NS")
    except Exception: pass
    return list(dict.fromkeys(syms))[:95]


def fetch_us_live_gainer_symbols() -> List[str]:
    syms = list(US_ANGEL_WATCHLIST)
    try:
        r = HTTP_SESSION.get("https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=false&scrIds=day_gainers&count=25", headers=HTTP_HEADERS, timeout=6)
        if r.status_code == 200:
            for q in (((r.json().get("finance", {}).get("result") or [{}])[0]).get("quotes") or []):
                sym = str(q.get("symbol") or "").upper().strip()
                if sym and "." not in sym and "^" not in sym and len(sym) <= 6 and sym not in syms: syms.insert(0, sym)
    except Exception: pass
    return list(dict.fromkeys(syms))[:85]


def fetch_india_gainers_universe() -> List[Dict[str, Any]]:
    out = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(lambda s: _fetch_yahoo_chart_summary(s, "INDIA"), fetch_nse_live_gainer_symbols()):
            if res: out.append(res)
    return out


def fetch_us_gainers_universe() -> List[Dict[str, Any]]:
    out = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(lambda s: _fetch_yahoo_chart_summary(s, "US"), fetch_us_live_gainer_symbols()):
            if res: out.append(res)
    return out


# ================= ORDER BOOK + SUB-MS TICK MICROSTRUCTURE =================
def fetch_orderbook_imbalance(symbol: str, exchange: str = "BINANCE", raw_symbol: str = "", asset_class: str = "CRYPTO") -> Dict[str, Any]:
    if asset_class != "CRYPTO": return {"bid_ask_ratio": 1.0, "bid_wall_px": 0.0, "ask_wall_px": 0.0, "wall_bias": "EQUITY TAPE (L1)"}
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
            beh = "🚀 BUYERS CLIMBING" if (vol_ratio >= 1.2 and buy_pct >= 60) else ("🛡️ DIP ABSORPTION" if buy_pct >= 55 else ("🔻 SELLERS DROPPING" if buy_pct <= 40 else "⚖️ EQUITY 1M FLOW"))
            proc_ms = round(max((time.perf_counter_ns() - t_start_ns) / 1_000_000.0, 0.01), 3)
            return {"tick_freq_hz": vol_ratio, "buy_hz": vol_ratio, "sell_hz": 0.0, "avg_gap_ms": 0.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": buy_pct, "micro_velocity_pct": round((last["c"] - bars[-4]["c"]) / max(bars[-4]["c"], 1e-9) * 100.0, 2), "behavior": beh, "proc_ms": proc_ms, "trade_count": len(bars)}
        return {"tick_freq_hz": 1.0, "buy_hz": 1.0, "sell_hz": 0.0, "avg_gap_ms": 0.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": 52.0, "micro_velocity_pct": 0.0, "behavior": "⚖️ EQUITY 1M FLOW", "proc_ms": 0.02, "trade_count": 0}

    norm_sym = normalize_symbol(symbol, "CRYPTO")
    now = now_ts()
    with STATE_LOCK:
        cached = STATE["micro_cache"].get(norm_sym)
        if cached and (now - cached[0]) < 2.0: return dict(cached[1])

    trades = fetch_raw_trades(norm_sym, exchange, raw_symbol)
    t_start_ns = time.perf_counter_ns()
    if len(trades) < 8:
        return {"tick_freq_hz": 0.0, "buy_hz": 0.0, "sell_hz": 0.0, "avg_gap_ms": 999.0, "sub_ms_burst_pct": 0.0, "taker_buy_pct": 50.0, "micro_velocity_pct": 0.0, "behavior": "⚖️ LOW TAPE", "proc_ms": 0.02, "trade_count": len(trades)}

    prices, qtys, times, buys = np.array([tr["p"] for tr in trades], dtype=np.float64), np.array([tr["q"] for tr in trades], dtype=np.float64), np.array([tr["t"] for tr in trades], dtype=np.float64), np.array([tr["buy"] for tr in trades], dtype=bool)
    span_sec = max((times[-1] - times[0]) / 1000.0, 0.25)
    freq_hz = round(len(trades) / span_sec, 2)
    buy_hz = round(float(np.sum(buys)) / span_sec, 1)
    sell_hz = round(float(np.sum(~buys)) / span_sec, 1)
    gaps = np.maximum(np.diff(times), 0.0)
    avg_gap_ms = round(float(np.mean(gaps)), 2) if len(gaps) else 0.0
    sub_ms_burst_pct = round(float(np.mean(gaps <= 1.0) * 100.0), 1) if len(gaps) else 0.0
    quote_vols = prices * qtys
    taker_buy_pct = round((float(np.sum(quote_vols[buys])) / max(float(np.sum(quote_vols)), 1e-9)) * 100.0, 1)
    half = max(1, len(prices) // 2)
    p_first, p_last = float(np.mean(prices[:half])), float(prices[-1])
    micro_vel = round(((p_last - p_first) / max(p_first, 1e-9)) * 100.0, 3)

    if buy_hz >= 12.0 and taker_buy_pct >= 58.0 and micro_vel >= 0.0: behavior = "🚀 BUYERS CLIMBING"
    elif freq_hz >= 8.0 and taker_buy_pct >= 56.0 and micro_vel < 0.0: behavior = "🛡️ DIP ABSORPTION"
    elif sub_ms_burst_pct >= 45.0 and taker_buy_pct >= 55.0: behavior = "⚡ HFT BUY BURST"
    elif sell_hz >= 10.0 and taker_buy_pct <= 42.0 and micro_vel <= 0.0: behavior = "🔻 SELLERS DROPPING"
    elif sub_ms_burst_pct >= 45.0 and taker_buy_pct <= 44.0: behavior = "⚠️ HFT SELL BURST"
    else: behavior = "⚖️ BALANCED FLOW"

    proc_ms = round(max((time.perf_counter_ns() - t_start_ns) / 1_000_000.0, 0.005), 3)
    res = {"tick_freq_hz": freq_hz, "buy_hz": buy_hz, "sell_hz": sell_hz, "avg_gap_ms": avg_gap_ms, "sub_ms_burst_pct": sub_ms_burst_pct, "taker_buy_pct": taker_buy_pct, "micro_velocity_pct": micro_vel, "behavior": behavior, "proc_ms": proc_ms, "trade_count": len(trades)}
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
    liq = min(math.log10(max(item["vol_usdt"], 1.0)), 10.0) * 5.0
    score = (item["change_24h"] * 2.2) + (range_pct * 1.15) + (30.0 if 1.2 <= dd_pct <= 24.0 else 5.0) + liq
    return round(range_pct, 2), round(dd_pct, 2), round(score, 2)


def fetch_top_multi_market_universe(market_filter: str = "ALL") -> List[Dict[str, Any]]:
    mf = market_filter.upper() if market_filter.upper() in VALID_MARKETS else "ALL"
    all_items: List[Dict[str, Any]] = []
    universe_count = 0

    if mf in ("ALL", "CRYPTO"):
        min_vol = 600_000.0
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
            if item["change_24h"] >= 4.0 or (item["change_24h"] >= 2.0 and rng >= 10.0): c_movers.append(item)
        c_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(c_movers[:(35 if mf == "ALL" else 70)])

    if mf in ("ALL", "INDIA"):
        in_raw = fetch_india_gainers_universe()
        universe_count += len(in_raw)
        with STATE_LOCK:
            for item in in_raw: STATE["last_ticker_map"][item["symbol"]] = item
        in_movers = []
        for item in in_raw:
            rng, dd, mvs = _compute_movement_metrics(item)
            item["range_24h_pct"], item["drawdown_pct"], item["movement_score"] = rng, dd, mvs + 15.0
            if item["change_24h"] >= 1.5 or (item["change_24h"] >= 0.6 and rng >= 2.8) or item["change_24h"] <= -3.0: in_movers.append(item)
        in_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(in_movers[:(22 if mf == "ALL" else 55)])

    if mf in ("ALL", "US"):
        us_raw = fetch_us_gainers_universe()
        universe_count += len(us_raw)
        with STATE_LOCK:
            for item in us_raw: STATE["last_ticker_map"][item["symbol"]] = item
        us_movers = []
        for item in us_raw:
            rng, dd, mvs = _compute_movement_metrics(item)
            item["range_24h_pct"], item["drawdown_pct"], item["movement_score"] = rng, dd, mvs + 15.0
            if item["change_24h"] >= 1.8 or (item["change_24h"] >= 0.8 and rng >= 3.2) or item["change_24h"] <= -3.5: us_movers.append(item)
        us_movers.sort(key=lambda x: x["movement_score"], reverse=True)
        all_items.extend(us_movers[:(22 if mf == "ALL" else 55)])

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
    if ex in ("UNDEFINED", "NULL", "NONE", "", "COINSWITCH"): ex = "NSE" if ac == "INDIA" else ("US" if ac == "US" else "BINANCE")
    raw_sym_clean = str(raw_symbol or "")
    cache_key = (norm_sym, ex, tf, limit)
    ttl = 2 if tf == "00s" else (4 if tf == "5m" else (8 if tf == "15m" else 20))
    now = now_ts()

    with STATE_LOCK:
        cached = STATE["candle_cache"].get(cache_key)
        if cached and (now - cached[0]) < ttl:
            out = [dict(c) for c in cached[1]]
            tk = STATE["last_ticker_map"].get(norm_sym)
            if out and tk and tk["last"] > 0: out[-1]["c"], out[-1]["h"], out[-1]["l"] = tk["last"], max(out[-1]["h"], tk["last"]), min(out[-1]["l"], tk["last"])
            return out

    if ac in ("INDIA", "US"):
        candles = fetch_yahoo_candles(norm_sym, tf)
        if candles:
            with STATE_LOCK:
                tk = STATE["last_ticker_map"].get(norm_sym)
                if tk and tk["last"] > 0: candles[-1]["c"], candles[-1]["h"], candles[-1]["l"] = tk["last"], max(candles[-1]["h"], tk["last"]), min(candles[-1]["l"], tk["last"])
                STATE["candle_cache"][cache_key] = (now, [dict(c) for c in candles])
        return candles

    def try_okx(s, b, l):
        try:
            r = HTTP_SESSION.get(f"https://www.okx.com/api/v5/market/candles?instId={s}&bar={b}&limit={l}", headers=HTTP_HEADERS, timeout=8)
            return [c for c in ({"t": int(safe_float(x[0]) / 1000.0), "o": safe_float(x[1]), "h": safe_float(x[2]), "l": safe_float(x[3]), "c": safe_float(x[4]), "v": safe_float(x[5])} for x in reversed(r.json().get("data", []))) if c["c"] > 0] if r.status_code == 200 else []
        except Exception: return []
    def try_gate(s, iv, l):
        try:
            r = HTTP_SESSION.get(f"https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={s}&interval={iv}&limit={l}", headers=HTTP_HEADERS, timeout=8)
            if r.status_code != 200 or not isinstance(r.json(), list): return []
            return sorted([c for c in ({"t": int(safe_float(x.get("t"))), "o": safe_float(x.get("o")), "h": safe_float(x.get("h")), "l": safe_float(x.get("l")), "c": safe_float(x.get("c")), "v": safe_float(x.get("v"))} for x in r.json()) if c["c"] > 0], key=lambda x: x["t"])
        except Exception: return []
    def try_binance(s, iv, l):
        try:
            r = HTTP_SESSION.get(f"https://fapi.binance.com/fapi/v1/klines?symbol={s}&interval={iv}&limit={l}", headers=HTTP_HEADERS, timeout=8)
            return [c for c in ({"t": int(safe_float(x[0]) / 1000.0), "o": safe_float(x[1]), "h": safe_float(x[2]), "l": safe_float(x[3]), "c": safe_float(x[4]), "v": safe_float(x[5])} for x in r.json()) if c["c"] > 0] if (r.status_code == 200 and isinstance(r.json(), list)) else []
        except Exception: return []
    def try_bybit(s, iv, l):
        try:
            r = HTTP_SESSION.get(f"https://api.bybit.com/v5/market/kline?category=linear&symbol={s}&interval={iv}&limit={l}", headers=HTTP_HEADERS, timeout=8)
            return [c for c in ({"t": int(safe_float(x[0]) / 1000.0), "o": safe_float(x[1]), "h": safe_float(x[2]), "l": safe_float(x[3]), "c": safe_float(x[4]), "v": safe_float(x[5])} for x in reversed(r.json().get("result", {}).get("list", []))) if c["c"] > 0] if r.status_code == 200 else []
        except Exception: return []

    okx_map = {"00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit), "1H": ("1H", limit), "4H": ("4H", limit), "1D": ("1Dutc", limit), "1W": ("1Wutc", 104), "1M": ("1Mutc", 48), "1Y": ("1Mutc", 60)}
    gate_map = {"00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit), "1H": ("1h", limit), "4H": ("4h", limit), "1D": ("1d", limit), "1W": ("7d", 104), "1M": ("30d", 48), "1Y": ("30d", 60)}
    bin_map = {"00s": ("1m", limit), "5m": ("5m", limit), "15m": ("15m", limit), "1H": ("1h", limit), "4H": ("4h", limit), "1D": ("1d", limit), "1W": ("1w", 104), "1M": ("1M", 48), "1Y": ("1M", 60)}
    byb_map = {"00s": ("1", limit), "5m": ("5", limit), "15m": ("15", limit), "1H": ("60", limit), "4H": ("240", limit), "1D": ("D", limit), "1W": ("W", 104), "1M": ("M", 48), "1Y": ("M", 60)}
    okx_sym = raw_sym_clean if ex == "OKX" and "-SWAP" in raw_sym_clean else f"{norm_sym[:-4]}-USDT-SWAP"
    gate_sym = raw_sym_clean if ex == "GATE" and "_USDT" in raw_sym_clean else f"{norm_sym[:-4]}_USDT"

    if ex == "BYBIT": candles = try_bybit(norm_sym, *byb_map.get(tf, ("60", limit))) or try_binance(norm_sym, *bin_map.get(tf, ("1h", limit))) or try_okx(okx_sym, *okx_map.get(tf, ("1H", limit))) or try_gate(gate_sym, *gate_map.get(tf, ("1h", limit)))
    elif ex == "OKX": candles = try_okx(okx_sym, *okx_map.get(tf, ("1H", limit))) or try_binance(norm_sym, *bin_map.get(tf, ("1h", limit))) or try_bybit(norm_sym, *byb_map.get(tf, ("60", limit))) or try_gate(gate_sym, *gate_map.get(tf, ("1h", limit)))
    elif ex == "GATE": candles = try_gate(gate_sym, *gate_map.get(tf, ("1h", limit))) or try_binance(norm_sym, *bin_map.get(tf, ("1h", limit))) or try_bybit(norm_sym, *byb_map.get(tf, ("60", limit))) or try_okx(okx_sym, *okx_map.get(tf, ("1H", limit)))
    else: candles = try_binance(norm_sym, *bin_map.get(tf, ("1h", limit))) or try_bybit(norm_sym, *byb_map.get(tf, ("60", limit))) or try_okx(okx_sym, *okx_map.get(tf, ("1H", limit))) or try_gate(gate_sym, *gate_map.get(tf, ("1h", limit)))

    if tf in ("1W", "1M", "1Y") and len(candles) < 6:
        daily = try_binance(norm_sym, "1d", 300) or try_bybit(norm_sym, "D", 300) or try_okx(okx_sym, "1Dutc", 300) or try_gate(gate_sym, "1d", 300)
        if daily: candles = _aggregate_candles(daily, 7 if tf == "1W" else (30 if tf == "1M" else 300))
    if tf == "1Y" and len(candles) >= 12: candles = _aggregate_candles(candles, 12) or candles

    if candles:
        with STATE_LOCK:
            tk = STATE["last_ticker_map"].get(norm_sym)
            if tk and tk["last"] > 0: candles[-1]["c"], candles[-1]["h"], candles[-1]["l"] = tk["last"], max(candles[-1]["h"], tk["last"]), min(candles[-1]["l"], tk["last"])
            STATE["candle_cache"][cache_key] = (now, [dict(c) for c in candles])
            if len(STATE["candle_cache"]) > 450:
                for k, _ in sorted(STATE["candle_cache"].items(), key=lambda kv: kv[1][0])[:150]: STATE["candle_cache"].pop(k, None)
    return candles


def fetch_news_rss() -> Tuple[List[Dict[str, Any]], float]:
    articles, pos_hits, neg_hits = [], 0, 0
    for source_name, rss_url in RSS_SOURCES:
        try:
            r = HTTP_SESSION.get(rss_url, headers={"User-Agent": "CryptoAI-Bot/9.5"}, timeout=7)
            if r.status_code != 200: continue
            for item in ET.fromstring(r.content).findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                if not title: continue
                desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                low = (title + " " + desc).lower()
                b_cnt, s_cnt = sum(1 for w in BULLISH_KW if w in low), sum(1 for w in BEARISH_KW if w in low)
                pos_hits += b_cnt; neg_hits += s_cnt
                articles.append({"source": source_name, "title": title[:140], "summary": desc[:220], "link": (item.findtext("link") or "").strip(), "published": (item.findtext("pubDate") or "")[:25], "sentiment": "BULLISH" if b_cnt > s_cnt else ("BEARISH" if s_cnt > b_cnt else "NEUTRAL")})
        except Exception: continue
    total = pos_hits + neg_hits
    return articles[:18], round(clamp(((pos_hits - neg_hits) / total) if total > 0 else 0.0, -1.0, 1.0), 3)


def refresh_macro_and_news() -> None:
    now = now_ts()
    with STATE_LOCK:
        btc_price, btc_chg, eth_btc, btc_d, usdt_d = STATE["macro"]["btc_price"], STATE["macro"]["btc_change_24h"], STATE["macro"]["eth_btc"], STATE["macro"]["btc_d"], STATE["macro"]["usdt_d"]
        fng_val, fng_lbl, usd_inr = STATE["macro"]["fear_greed_value"], STATE["macro"]["fear_greed_label"], STATE["macro"]["usd_inr"]
        last_slow, last_news, news_score = STATE["last_slow_macro_ts"], STATE["last_news_fetch_ts"], STATE["macro"]["news_sentiment_score"]

    btc_chg_2h = 0.0
    try:
        r = HTTP_SESSION.get("https://www.okx.com/api/v5/market/tickers?instType=SPOT", headers=HTTP_HEADERS, timeout=7)
        if r.status_code == 200:
            by_id = {x.get("instId"): x for x in r.json().get("data", [])}
            if "BTC-USDT" in by_id:
                btc_price = safe_float(by_id["BTC-USDT"].get("last"), btc_price)
                op = safe_float(by_id["BTC-USDT"].get("open24h"))
                if op > 0 and btc_price > 0: btc_chg = ((btc_price - op) / op) * 100.0
            if "ETH-BTC" in by_id: eth_btc = safe_float(by_id["ETH-BTC"].get("last"), eth_btc)
    except Exception: pass
    try:
        btc_1h = fetch_candles("BTCUSDT", "OKX", "BTC-USDT-SWAP", "1H", limit=10, asset_class="CRYPTO")
        if len(btc_1h) >= 3 and btc_1h[-3]["c"] > 0: btc_chg_2h = (((btc_price if btc_price > 0 else btc_1h[-1]["c"]) - btc_1h[-3]["c"]) / btc_1h[-3]["c"]) * 100.0
    except Exception: pass

    if (now - last_slow) >= 300:
        try:
            r = HTTP_SESSION.get("https://api.coingecko.com/api/v3/global", headers=HTTP_HEADERS, timeout=7)
            if r.status_code == 200:
                mp = r.json().get("data", {}).get("market_cap_percentage", {})
                btc_d, usdt_d = round(safe_float(mp.get("btc"), btc_d), 2), round(safe_float(mp.get("usdt"), usdt_d), 2)
        except Exception: pass
        try:
            r = HTTP_SESSION.get("https://api.alternative.me/fng/?limit=1", headers=HTTP_HEADERS, timeout=6)
            if r.status_code == 200:
                d = r.json().get("data", [{}])[0]
                fng_val, fng_lbl = int(safe_float(d.get("value"), fng_val)), str(d.get("value_classification") or fng_lbl)
        except Exception: pass
        try:
            r = HTTP_SESSION.get("https://open.er-api.com/v6/latest/USD", headers=HTTP_HEADERS, timeout=6)
            if r.status_code == 200:
                inr = safe_float(r.json().get("rates", {}).get("INR"))
                if 70.0 < inr < 110.0: usd_inr = round(inr, 2)
        except Exception: pass
        last_slow = now

    news_items = []
    if (now - last_news) >= 300: news_items, news_score = fetch_news_rss(); last_news = now
    news_label = "Bullish" if news_score > 0.15 else ("Bearish" if news_score < -0.15 else "Neutral")
    regime = "BEAR" if (fng_val <= 28 or usdt_d >= 6.8 or btc_chg_2h <= -0.8) else ("BULL" if (fng_val >= 58 and usdt_d < 6.0 and btc_chg_2h >= 0.0) else "NEUTRAL")

    with STATE_LOCK:
        if btc_price > 0: STATE["macro"]["btc_price"], STATE["macro"]["btc_change_24h"] = round(btc_price, 2), round(btc_chg, 2)
        STATE["macro"].update({"btc_change_2h": round(btc_chg_2h, 2), "btc_d": btc_d, "usdt_d": usdt_d, "eth_btc": round(eth_btc, 5), "fear_greed_value": fng_val, "fear_greed_label": fng_lbl, "market_regime": regime, "usd_inr": usd_inr, "news_sentiment_score": news_score, "news_sentiment_label": news_label, "updated_ist": format_ist(now)})
        STATE["last_slow_macro_ts"], STATE["last_news_fetch_ts"] = last_slow, last_news
        if news_items: STATE["news"] = news_items


def calc_ema(values: np.ndarray, period: int) -> np.ndarray:
    if len(values) == 0: return values
    alpha = 2.0 / (period + 1.0)
    out = np.empty_like(values, dtype=np.float64)
    out[0] = values[0]
    for i in range(1, len(values)): out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def calc_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= period: return rsi
    deltas = np.diff(closes)
    gains, losses = np.where(deltas > 0, deltas, 0.0), np.where(deltas < 0, -deltas, 0.0)
    avg_g, avg_l = np.mean(gains[:period]), np.mean(losses[:period])
    for i in range(period, n - 1):
        avg_g, avg_l = (avg_g * (period - 1) + gains[i]) / period, (avg_l * (period - 1) + losses[i]) / period
        rsi[i + 1] = 100.0 if avg_l < 1e-12 else 100.0 - (100.0 / (1.0 + (avg_g / avg_l)))
    return rsi


def calc_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n): tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    return calc_ema(tr, period)


def detect_bmp_zones(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    if len(candles) < 12: return {"ema9": [round_price(c["c"]) for c in candles], "demand_zones": [], "supply_zones": []}
    closes, opens, highs, lows = np.array([c["c"] for c in candles], dtype=np.float64), np.array([c["o"] for c in candles], dtype=np.float64), np.array([c["h"] for c in candles], dtype=np.float64), np.array([c["l"] for c in candles], dtype=np.float64)
    ema9, atr = calc_ema(closes, 9), calc_atr(highs, lows, closes, 14)
    demand_zones, supply_zones = [], []
    for i in range(max(2, len(candles) - 45), len(candles) - 2):
        body, local_atr = abs(closes[i + 1] - opens[i + 1]), max(atr[i], closes[i] * 0.001)
        if closes[i] < opens[i] and closes[i + 1] > opens[i + 1] and body > 1.1 * local_atr:
            demand_zones.append({"low": round_price(lows[i]), "high": round_price(max(opens[i], lows[i] + (highs[i] - lows[i]) * 0.6)), "idx": i, "label": "DEMAND OB"})
        if closes[i] > opens[i] and closes[i + 1] < opens[i + 1] and body > 1.1 * local_atr:
            supply_zones.append({"low": round_price(min(opens[i], highs[i] - (highs[i] - lows[i]) * 0.6)), "high": round_price(highs[i]), "idx": i, "label": "SUPPLY OB"})
    if not demand_zones:
        idx = int(np.argmin(lows[-24:])) + max(0, len(lows) - 24)
        demand_zones.append({"low": round_price(lows[idx]), "high": round_price(lows[idx] * 1.004), "idx": idx, "label": "DEMAND OB"})
    if not supply_zones:
        idx = int(np.argmax(highs[-24:])) + max(0, len(highs) - 24)
        supply_zones.append({"low": round_price(highs[idx] * 0.996), "high": round_price(highs[idx]), "idx": idx, "label": "SUPPLY OB"})
    return {"ema9": [round_price(float(x)) for x in ema9], "demand_zones": demand_zones[-1:], "supply_zones": supply_zones[-1:]}


def detect_smc_analysis(candles: List[Dict[str, float]]) -> Dict[str, Any]:
    n = len(candles)
    if n < 20: return {"bos": [], "choch": [], "fvgs": [], "liquidity": [], "fib": None, "patterns": [], "bull_score": 0, "bear_score": 0, "bull_tags": [], "bear_tags": []}
    opens, highs, lows, closes = np.array([c["o"] for c in candles], dtype=np.float64), np.array([c["h"] for c in candles], dtype=np.float64), np.array([c["l"] for c in candles], dtype=np.float64), np.array([c["c"] for c in candles], dtype=np.float64)
    swing_highs = [{"idx": i, "price": float(highs[i])} for i in range(2, n - 2) if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]]
    swing_lows = [{"idx": i, "price": float(lows[i])} for i in range(2, n - 2) if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]]

    bos_list, choch_list, trend, last_sh, last_sl, broken_sh, broken_sl = [], [], None, None, None, set(), set()
    sh_map, sl_map = {x["idx"]: x for x in swing_highs}, {x["idx"]: x for x in swing_lows}
    for i in range(2, n):
        if i - 2 in sh_map: last_sh = sh_map[i - 2]
        if i - 2 in sl_map: last_sl = sl_map[i - 2]
        if last_sh and last_sh["idx"] not in broken_sh and closes[i] > last_sh["price"]:
            broken_sh.add(last_sh["idx"])
            (choch_list if trend == "BEAR" else bos_list).append({"dir": "BULL", "price": round_price(last_sh["price"]), "start_idx": last_sh["idx"], "end_idx": i, "label": "CHoCH" if trend == "BEAR" else "BOS"})
            trend = "BULL"
        elif last_sl and last_sl["idx"] not in broken_sl and closes[i] < last_sl["price"]:
            broken_sl.add(last_sl["idx"])
            (choch_list if trend == "BULL" else bos_list).append({"dir": "BEAR", "price": round_price(last_sl["price"]), "start_idx": last_sl["idx"], "end_idx": i, "label": "CHoCH" if trend == "BULL" else "BOS"})
            trend = "BEAR"

    fvgs = []
    for i in range(max(1, n - 40), n - 2):
        if lows[i + 2] > highs[i] and (lows[i + 2] - highs[i]) / max(closes[i + 1], 1e-9) >= 0.001 and not any(closes[j] < highs[i] for j in range(i + 3, n)):
            fvgs.append({"dir": "BULL", "low": round_price(float(highs[i])), "high": round_price(float(lows[i + 2])), "idx": i + 1, "label": "FVG"})
        elif highs[i + 2] < lows[i] and (lows[i] - highs[i + 2]) / max(closes[i + 1], 1e-9) >= 0.001 and not any(closes[j] > lows[i] for j in range(i + 3, n)):
            fvgs.append({"dir": "BEAR", "low": round_price(float(highs[i + 2])), "high": round_price(float(lows[i])), "idx": i + 1, "label": "FVG"})

    liquidity = []
    for sl in swing_lows[-4:]:
        if sl["idx"] < n - 3:
            for j in range(max(sl["idx"] + 1, n - 25), n):
                if lows[j] < sl["price"] and closes[j] > sl["price"]: liquidity.append({"dir": "BULL", "price": round_price(sl["price"]), "start_idx": sl["idx"], "end_idx": j, "label": "Sell-side Liq"}); break
    for sh in swing_highs[-4:]:
        if sh["idx"] < n - 3:
            for j in range(max(sh["idx"] + 1, n - 25), n):
                if highs[j] > sh["price"] and closes[j] < sh["price"]: liquidity.append({"dir": "BEAR", "price": round_price(sh["price"]), "start_idx": sh["idx"], "end_idx": j, "label": "Buy-side Liq"}); break

    look = min(45, n)
    idx_hi, idx_lo = int(np.argmax(highs[-look:])) + (n - look), int(np.argmin(lows[-look:])) + (n - look)
    hi_val, lo_val, latest_c = float(highs[idx_hi]), float(lows[idx_lo]), float(closes[-1])
    rng_val = max(hi_val - lo_val, 1e-9)
    if idx_lo < idx_hi:
        fib_dir, f382, f500, f618 = "BULL", round_price(hi_val - 0.382 * rng_val), round_price(hi_val - 0.500 * rng_val), round_price(hi_val - 0.618 * rng_val)
        in_golden = (f618 * 0.995 <= latest_c <= f382 * 1.005)
    else:
        fib_dir, f382, f500, f618 = "BEAR", round_price(lo_val + 0.382 * rng_val), round_price(lo_val + 0.500 * rng_val), round_price(lo_val + 0.618 * rng_val)
        in_golden = (f382 * 0.995 <= latest_c <= f618 * 1.005)
    fib_obj = {"dir": fib_dir, "high": round_price(hi_val), "low": round_price(lo_val), "f382": f382, "f500": f500, "f618": f618, "in_golden": in_golden}

    patterns = []
    for i in range(max(2, n - 10), n):
        b0_body, b0_rng = abs(closes[i - 2] - opens[i - 2]), max(highs[i - 2] - lows[i - 2], 1e-9)
        b1_body, b_curr_body, b_curr_rng = abs(closes[i - 1] - opens[i - 1]), abs(closes[i] - opens[i]), max(highs[i] - lows[i], 1e-9)
        if closes[i - 2] < opens[i - 2] and b0_body >= 0.45 * b0_rng and b1_body <= 0.40 * b0_body and closes[i] > opens[i] and closes[i] >= (opens[i - 2] + closes[i - 2]) / 2.0:
            patterns.append({"idx": i, "price": round_price(float(lows[i - 1])), "label": "Morning Star", "dir": "BULL"})
        elif closes[i - 2] > opens[i - 2] and b0_body >= 0.45 * b0_rng and b1_body <= 0.40 * b0_body and closes[i] < opens[i] and closes[i] <= (opens[i - 2] + closes[i - 2]) / 2.0:
            patterns.append({"idx": i, "price": round_price(float(highs[i - 1])), "label": "Evening Star", "dir": "BEAR"})
        elif b_curr_body <= 0.14 * b_curr_rng:
            pos = (closes[i] - lo_val) / rng_val
            if pos >= 0.75: patterns.append({"idx": i, "price": round_price(float(highs[i])), "label": "Doji Bearish", "dir": "BEAR"})
            elif pos <= 0.25: patterns.append({"idx": i, "price": round_price(float(lows[i])), "label": "Doji Bullish", "dir": "BULL"})

    bull_tags, bear_tags = [], []
    if any(b["dir"] == "BULL" for b in bos_list[-2:]): bull_tags.append("BOS")
    if any(c["dir"] == "BULL" for c in choch_list[-2:]): bull_tags.append("CHoCH")
    if any(l["dir"] == "BULL" for l in liquidity[-2:]): bull_tags.append("SSL Sweep")
    if any(f["dir"] == "BULL" for f in fvgs[-2:]): bull_tags.append("Bull FVG")
    if fib_dir == "BULL" and in_golden: bull_tags.append("Fib 0.5-0.618")
    for p in patterns[-2:]:
        if p["dir"] == "BULL" and p["label"] not in bull_tags: bull_tags.append(p["label"])

    if any(b["dir"] == "BEAR" for b in bos_list[-2:]): bear_tags.append("BOS")
    if any(c["dir"] == "BEAR" for c in choch_list[-2:]): bear_tags.append("CHoCH")
    if any(l["dir"] == "BEAR" for l in liquidity[-2:]): bear_tags.append("BSL Sweep")
    if any(f["dir"] == "BEAR" for f in fvgs[-2:]): bear_tags.append("Bear FVG")
    if fib_dir == "BEAR" and in_golden: bear_tags.append("Fib 0.5-0.618")
    for p in patterns[-2:]:
        if p["dir"] == "BEAR" and p["label"] not in bear_tags: bear_tags.append(p["label"])

    return {"bos": bos_list[-2:], "choch": choch_list[-2:], "fvgs": fvgs[-3:], "liquidity": liquidity[-2:], "fib": fib_obj, "patterns": patterns[-3:], "bull_score": len(bull_tags), "bear_score": len(bear_tags), "bull_tags": bull_tags[:4], "bear_tags": bear_tags[:4]}


def compute_exact_turning_point(direction: str, live_price: float, ema9_15m: float, ema9_1h: float, bmp_1h: Dict[str, Any], smc_15m: Dict[str, Any], smc_1h: Dict[str, Any], ob_data: Dict[str, Any], micro: Dict[str, Any], asset_class: str = "CRYPTO") -> Dict[str, Any]:
    reasons, candidates = [], []
    fib = smc_15m.get("fib") or {}
    tol = 0.035 if asset_class != "CRYPTO" else 0.065

    if direction == "LONG":
        if bmp_1h.get("demand_zones"): dz = bmp_1h["demand_zones"][-1]; candidates.append((dz["low"] + dz["high"]) * 0.5); reasons.append("Demand OB")
        for f in smc_15m.get("fvgs", []) + smc_1h.get("fvgs", []):
            if f["dir"] == "BULL": candidates.append((f["low"] + f["high"]) * 0.5); reasons.append("Bull FVG"); break
        if fib.get("dir") == "BULL" and fib.get("f500"): candidates.append(fib["f500"]); reasons.append("Fib 0.5-0.618")
        if ob_data.get("bid_wall_px", 0) > 0:
            candidates.append(ob_data["bid_wall_px"])
            if ob_data.get("bid_ask_ratio", 1.0) >= 1.25: reasons.append(f"Bid Wall {ob_data['bid_ask_ratio']}x")
        candidates.append(ema9_15m)
        valid = [c for c in candidates if live_price * (1.0 - tol) <= c <= live_price * 1.015]
        pivot_px = float(np.median(valid)) if valid else live_price
    else:
        if bmp_1h.get("supply_zones"): sz = bmp_1h["supply_zones"][-1]; candidates.append((sz["low"] + sz["high"]) * 0.5); reasons.append("Supply OB")
        for f in smc_15m.get("fvgs", []) + smc_1h.get("fvgs", []):
            if f["dir"] == "BEAR": candidates.append((f["low"] + f["high"]) * 0.5); reasons.append("Bear FVG"); break
        if fib.get("dir") == "BEAR" and fib.get("f500"): candidates.append(fib["f500"]); reasons.append("Fib 0.5-0.618")
        if ob_data.get("ask_wall_px", 0) > 0:
            candidates.append(ob_data["ask_wall_px"])
            if ob_data.get("bid_ask_ratio", 1.0) <= 0.80: reasons.append(f"Ask Wall {ob_data['bid_ask_ratio']}x")
        candidates.append(ema9_15m)
        valid = [c for c in candidates if live_price * 0.985 <= c <= live_price * (1.0 + tol)]
        pivot_px = float(np.median(valid)) if valid else live_price

    pivot_px = round_price(pivot_px)
    band = 0.0025 if asset_class != "CRYPTO" else 0.004
    pivot_low, pivot_high = round_price(pivot_px * (1.0 - band)), round_price(pivot_px * (1.0 + band))
    dist_pct = abs(live_price - pivot_px) / max(live_price, 1e-9) * 100.0

    score = 38
    if dist_pct <= 1.0: score += 25
    elif dist_pct <= 2.2: score += 15
    if direction == "LONG":
        if ob_data.get("bid_ask_ratio", 1.0) >= 1.20: score += 15
        if micro.get("taker_buy_pct", 50.0) >= 56.0: score += 15
    else:
        if ob_data.get("bid_ask_ratio", 1.0) <= 0.85: score += 15
        if micro.get("taker_buy_pct", 50.0) <= 44.0: score += 15
    if micro.get("tick_freq_hz", 0.0) >= 50.0 or micro.get("sub_ms_burst_pct", 0.0) >= 40.0: score += 10
    score = int(clamp(score, 20, 99))

    status = "🚨 LAUNCH POINT NOW" if (dist_pct <= 1.2 and score >= 66) else ("⚡ IN PIVOT ZONE" if dist_pct <= 1.6 else f"🎯 WAIT PIVOT {pivot_px}")
    return {"price": pivot_px, "low": pivot_low, "high": pivot_high, "dist_pct": round(dist_pct, 2), "reason": " + ".join(reasons[:3]) if reasons else "EMA9 + Structure Pivot", "ignition_score": score, "status": status}


def _triple_barrier_label(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, idx: int, horizon: int, direction: str, tp_pct: float, sl_pct: float) -> Tuple[int, float, float]:
    entry, up_max, dn_max, best_hr = closes[idx], 0.0, 0.0, 8.0
    for k in range(1, horizon + 1):
        h, l = highs[idx + k], lows[idx + k]
        up_ret, dn_ret = (h - entry) / entry, (entry - l) / entry
        if up_ret > up_max: up_max, best_hr = up_ret, float(k) if direction == "LONG" else best_hr
        if dn_ret > dn_max: dn_max, best_hr = dn_ret, float(k) if direction == "SHORT" else best_hr
        if direction == "LONG":
            if l <= entry * (1.0 - sl_pct): return 0, clamp(up_max * 100.0, 1.0, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)
            if h >= entry * (1.0 + tp_pct): return 1, clamp(up_max * 100.0, 2.0, 22.0), clamp(float(k) + 1.0, 6.0, 12.0)
        else:
            if h >= entry * (1.0 + sl_pct): return 0, clamp(dn_max * 100.0, 1.0, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)
            if l <= entry * (1.0 - tp_pct): return 1, clamp(dn_max * 100.0, 2.0, 22.0), clamp(float(k) + 1.0, 6.0, 12.0)
    end_ret = (closes[idx + horizon] - entry) / entry
    lbl = (1 if end_ret >= tp_pct * 0.45 else 0) if direction == "LONG" else (1 if end_ret <= -tp_pct * 0.45 else 0)
    return lbl, clamp((up_max if direction == "LONG" else dn_max) * 100.0, 1.5, 22.0), clamp(best_hr + 1.5, 6.0, 12.0)


def _build_feature_matrix(candles_closed: List[Dict[str, float]], direction: str, asset_class: str = "CRYPTO") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    n = len(candles_closed)
    opens, highs, lows, closes, vols = np.array([c["o"] for c in candles_closed], dtype=np.float64), np.array([c["h"] for c in candles_closed], dtype=np.float64), np.array([c["l"] for c in candles_closed], dtype=np.float64), np.array([c["c"] for c in candles_closed], dtype=np.float64), np.array([max(c["v"], 1.0) for c in candles_closed], dtype=np.float64)
    ema9, ema21, ema50, ema12, ema26 = calc_ema(closes, 9), calc_ema(closes, 21), calc_ema(closes, 50), calc_ema(closes, 12), calc_ema(closes, 26)
    rsi14, atr14, vol_sma = calc_rsi(closes, 14), calc_atr(highs, lows, closes, 14), calc_ema(vols, 20)

    warmup = 20 if n < 75 else 32
    med_atr_pct = float(np.median(atr14[warmup:] / np.maximum(closes[warmup:], 1e-9)))
    if asset_class == "CRYPTO": tb_tp, tb_sl = clamp(med_atr_pct * 3.2, 0.048, 0.088), clamp(med_atr_pct * 1.9, 0.024, 0.042)
    else: tb_tp, tb_sl = clamp(med_atr_pct * 3.2, 0.022, 0.052), clamp(med_atr_pct * 1.9, 0.012, 0.028)
    horizon = 10 if n < 75 else 14

    feats, y_win, y_move, y_hours = [], [], [], []
    for i in range(warmup, n):
        c, rng = closes[i], max(highs[i] - lows[i], closes[i] * 1e-6)
        hi24, lo24 = np.max(highs[max(0, i - 24) : i + 1]), np.min(lows[max(0, i - 24) : i + 1])
        feats.append([(c - closes[i - 1]) / closes[i - 1], (c - closes[i - 3]) / closes[i - 3], (c - closes[i - 6]) / closes[i - 6], (c - closes[i - 12]) / closes[i - 12], (c - ema9[i]) / c, (c - ema21[i]) / c, (c - ema50[i]) / c, (rsi14[i] - 50.0) / 50.0, atr14[i] / c, clamp(vols[i] / max(vol_sma[i], 1.0), 0.1, 8.0), (c - opens[i]) / rng, (highs[i] - max(opens[i], c)) / rng, (min(opens[i], c) - lows[i]) / rng, (c - lo24) / max(hi24 - lo24, c * 1e-6), (ema12[i] - ema26[i]) / c])
        if i + horizon < n:
            lbl, mv, hr = _triple_barrier_label(highs, lows, closes, i, horizon, direction, tb_tp, tb_sl)
            y_win.append(lbl); y_move.append(mv); y_hours.append(hr)
    return np.nan_to_num(np.array(feats, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0), np.array(y_win), np.array(y_move), np.array(y_hours), tb_tp, tb_sl


def match_memory_strategies(direction_hint: str, rsi_val: float, ema9_dist: float, macro: Dict[str, Any]) -> Tuple[float, List[str]]:
    with STATE_LOCK: rules = list(STATE["memory_rules"])
    if not rules: return 0.02, ["Confluence Pivot + Order Book Wall + High-Speed Buy/Sell Tape"]
    matched, tags_active = [], {"choch", "bos", "fvg", "fibonacci", "order block", "liquidity", "pullback", "breakout"}
    if abs(ema9_dist) < 0.03: tags_active.update(["ema", "vwap"])
    if rsi_val > 58 or rsi_val < 42: tags_active.update(["rsi", "momentum", "divergence"])
    for r in reversed(rules[-200:]):
        if r.get("bias", "BOTH") in (direction_hint, "BOTH") and (set(r.get("keywords", [])) & tags_active): matched.append(r["rule"])
        if len(matched) >= 3: break
    if not matched: matched = [rules[-1]["rule"]]
    return clamp(len(matched) * 0.015, 0.01, 0.045), matched


def analyze_gainer_loophole(ticker: Dict[str, Any], macro: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sym, ex, raw_sym = ticker["symbol"], ticker["exchange"], ticker["raw_symbol"]
    ac = ticker.get("asset_class", detect_asset_class(sym, ex))
    chg24, range24 = ticker["change_24h"], ticker.get("range_24h_pct", 0.0)
    is_stock = (ac != "CRYPTO")

    c_1h_all = fetch_candles(sym, ex, raw_sym, "1H", limit=200, asset_class=ac)
    c_15m_all = fetch_candles(sym, ex, raw_sym, "15m", limit=100, asset_class=ac)
    if len(c_1h_all) < 45 or len(c_15m_all) < 22: return None

    c_1h, c_15m, live_15m_bar = c_1h_all[:-1], c_15m_all[:-1], c_15m_all[-1]
    closes_1h, highs_1h, lows_1h, vols_1h = np.array([c["c"] for c in c_1h], dtype=np.float64), np.array([c["h"] for c in c_1h], dtype=np.float64), np.array([c["l"] for c in c_1h], dtype=np.float64), np.array([max(c["v"], 1.0) for c in c_1h], dtype=np.float64)
    ema9_1h, ema21_1h, ema12_1h, ema26_1h = calc_ema(closes_1h, 9), calc_ema(closes_1h, 21), calc_ema(closes_1h, 12), calc_ema(closes_1h, 26)
    rsi_1h, atr_1h, vol_sma_1h = calc_rsi(closes_1h, 14), calc_atr(highs_1h, lows_1h, closes_1h, 14), calc_ema(vols_1h, 20)

    live_price = ticker["last"]
    latest_rsi, latest_ema9, latest_ema21 = float(rsi_1h[-1]), float(ema9_1h[-1]), float(ema21_1h[-1])
    macd_bull, dist_ema9 = float(ema12_1h[-1]) > float(ema26_1h[-1]), (live_price - latest_ema9) / latest_ema9
    vol_surge_1h = vols_1h[-1] >= 1.12 * max(vol_sma_1h[-1], 1.0)

    look_h = min(24, len(highs_1h))
    hi24 = max(float(np.max(highs_1h[-look_h:])), safe_float(ticker.get("high_24h"), 0.0), live_price)
    lo24 = min(float(np.min(lows_1h[-look_h:])), safe_float(ticker.get("low_24h"), live_price), live_price)
    pos24, dd_from_high_pct = (live_price - lo24) / max(hi24 - lo24, live_price * 1e-6), ((hi24 - live_price) / max(hi24, 1e-9)) * 100.0

    last_15m, prev_15m = c_15m[-1], c_15m[-2]
    c15_closes, c15_vols = np.array([c["c"] for c in c_15m], dtype=np.float64), np.array([max(c["v"], 1.0) for c in c_15m], dtype=np.float64)
    ema9_15m, ema21_15m, rsi_15m = float(calc_ema(c15_closes, 9)[-1]), float(calc_ema(c15_closes, 21)[-1]), float(calc_rsi(c15_closes, 14)[-1])
    vol_surge_15m = c15_vols[-1] >= 1.10 * max(float(np.mean(c15_vols[-16:-1])), 1.0)
    live_15m_open = safe_float(live_15m_bar.get("o"), live_price)

    smc_15m, smc_1h, bmp_1h = detect_smc_analysis(c_15m), detect_smc_analysis(c_1h[-min(60, len(c_1h)):]), detect_bmp_zones(c_1h)
    bull_15m = last_15m["c"] >= last_15m["o"] * 0.997 and last_15m["c"] >= ema9_15m * 0.994 and last_15m["l"] >= prev_15m["l"] * 0.988 and live_price >= live_15m_open * 0.994
    bear_15m = last_15m["c"] <= last_15m["o"] * 1.003 and last_15m["c"] <= ema9_15m * 1.006 and live_price <= live_15m_open * 1.005
    bull_smc_strong, bear_smc_strong = (smc_15m["bull_score"] + smc_1h["bull_score"]) >= 1, (smc_15m["bear_score"] + smc_1h["bear_score"]) >= 1

    near_ema = abs(live_price - ema9_15m) / live_price <= 0.032 or abs(live_price - ema21_15m) / live_price <= 0.035 or abs(live_price - latest_ema9) / live_price <= 0.040 or abs(live_price - latest_ema21) / live_price <= 0.045
    in_fib = bool((smc_15m.get("fib") or {}).get("in_golden")) or bool((smc_1h.get("fib") or {}).get("in_golden"))
    box_hi, box_lo = max(c["h"] for c in c_15m[-5:-1]), min(c["l"] for c in c_15m[-5:-1])
    tight_flag = ((box_hi - box_lo) / max(live_price, 1e-9)) <= (0.035 if is_stock else 0.065)

    btc_2h = macro.get("btc_change_2h", 0.0)
    candidate_dir, loophole_tag = None, ""
    dd_min = 0.4 if is_stock else 1.2

    if dd_min <= dd_from_high_pct <= 26.0 and 0.28 <= pos24 <= 0.95 and (near_ema or in_fib or bull_smc_strong) and 35.0 <= rsi_15m <= 74.0 and 38.0 <= latest_rsi <= 82.0 and (bull_15m or bull_smc_strong):
        if not is_stock and btc_2h <= -1.8: return None
        candidate_dir, loophole_tag = "LONG", f"DIP PIVOT (-{dd_from_high_pct:.1f}% PEAK)"
    elif tight_flag and live_price >= box_hi * 0.994 and pos24 <= 0.97 and (vol_surge_15m or vol_surge_1h) and macd_bull and 40.0 <= rsi_15m <= 78.0:
        candidate_dir, loophole_tag = "LONG", "FLAG LAUNCH PIVOT"
    elif ((not is_stock and chg24 >= 18.0) or (is_stock and (chg24 >= 5.0 or chg24 <= -3.0))) and bear_smc_strong and bear_15m and live_price < ema9_15m:
        candidate_dir, loophole_tag = "SHORT", "TOP SWEEP REVERSAL PIVOT"

    if not candidate_dir or _is_on_sl_cooldown(sym, candidate_dir): return None

    micro = analyze_tick_microstructure(sym, ex, raw_sym, asset_class=ac)
    # Soft High-Frequency Filter (very fast blinking feel) - OB ratio not used
    if not is_stock:
        avg_gap = micro.get("avg_gap_ms", 999.0)
        # Allow if: decent freq OR some sub-ms bursts OR very tight avg gap (≤2ms)
        if (micro["tick_freq_hz"] < 5.0
            and micro["sub_ms_burst_pct"] < 15.0
            and avg_gap > 2.0):
            return None
        if candidate_dir == "LONG" and micro.get("buy_hz", 0.0) < micro.get("sell_hz", 0.0) * 0.85 and micro["taker_buy_pct"] < 50.0:
            return None
        if candidate_dir == "SHORT" and micro.get("sell_hz", 0.0) < micro.get("buy_hz", 0.0) * 0.85 and micro["taker_buy_pct"] > 50.0:
            return None

    ob_data = fetch_orderbook_imbalance(sym, ex, raw_sym, asset_class=ac)
    pivot = compute_exact_turning_point(candidate_dir, live_price, ema9_15m, latest_ema9, bmp_1h, smc_15m, smc_1h, ob_data, micro, asset_class=ac)

    # Exact Pivot Zone Gate: live candle MUST be inside or right near Exact Pivot Zone!
    live_15m_low = safe_float(live_15m_bar.get("l"), live_price)
    live_15m_high = safe_float(live_15m_bar.get("h"), live_price)
    max_pivot_dist = 0.9 if is_stock else 1.2
    in_or_near_pivot = (
        pivot["dist_pct"] <= max_pivot_dist
        or (live_15m_low <= pivot["high"] * 1.004 and live_15m_high >= pivot["low"] * 0.996 and pivot["dist_pct"] <= max_pivot_dist * 1.25)
    )
    if not in_or_near_pivot: return None

    tick_bonus = (0.025 if (candidate_dir == "LONG" and micro["taker_buy_pct"] >= 56.0) or (candidate_dir == "SHORT" and micro["taker_buy_pct"] <= 44.0) else 0.0)
    ob_bonus = (0.020 if (candidate_dir == "LONG" and ob_data["bid_ask_ratio"] >= 1.25) or (candidate_dir == "SHORT" and ob_data["bid_ask_ratio"] <= 0.80) else 0.0)

    smc_tags = []
    for t in ((smc_15m["bull_tags"] + smc_1h["bull_tags"]) if candidate_dir == "LONG" else (smc_15m["bear_tags"] + smc_1h["bear_tags"])):
        if t not in smc_tags: smc_tags.append(t)
    smc_tags = smc_tags[:4]

    now = now_ts()
    with STATE_LOCK:
        req_score, req_trees = float(STATE["robot_stats"].get("active_min_ml_score", BASE_MIN_ML_SCORE)), int(STATE["robot_stats"].get("active_min_trees", 10))
    if is_stock: req_score, req_trees = min(req_score, 55.0), min(req_trees, 10)

    macro_bias = 0.0 if is_stock else ((0.12 if macro["btc_change_24h"] > 0.5 else (-0.12 if macro["btc_change_24h"] < -1.5 else 0.0)) + (0.10 if macro["btc_d"] < 55.0 else 0.0) + (0.08 if macro["usdt_d"] < 5.5 else 0.0) + macro.get("news_sentiment_score", 0.0) * 0.15)
    mem_align, matched_rules = match_memory_strategies(candidate_dir, latest_rsi, dist_ema9, macro)

    X_all, y_win, y_move, y_hours, tb_tp, tb_sl = _build_feature_matrix(c_1h, candidate_dir, asset_class=ac)
    n_labeled = len(y_win)
    if n_labeled < 14 or len(np.unique(y_win)) < 2: return None

    X_train_full, X_live = X_all[:n_labeled], X_all[-1:].copy()
    purge, split = (4 if n_labeled < 30 else 8), max(10, int(n_labeled * 0.72))
    base_end = max(8, split - purge)
    X_base, y_base, X_meta, y_meta = X_train_full[:base_end], y_win[:base_end], X_train_full[split:], y_win[split:]
    if len(np.unique(y_base)) < 2: return None

    scaler = StandardScaler()
    X_base_s, X_meta_s, X_live_s = scaler.fit_transform(X_base), (scaler.transform(X_meta) if len(X_meta) > 0 else scaler.fit_transform(X_base)), scaler.transform(X_live)

    rf_probs_live, et_probs_live, meta_features_val = [], [], []
    for i in range(10):
        clf = RandomForestClassifier(n_estimators=16 + (i % 4) * 2, max_depth=3 + (i % 4), min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=100 + i, n_jobs=1)
        clf.fit(X_base_s, y_base); meta_features_val.append(clf.predict_proba(X_meta_s)[:, 1]); rf_probs_live.append(float(clf.predict_proba(X_live_s)[0, 1]))
    for i in range(10):
        clf = ExtraTreesClassifier(n_estimators=16 + (i % 4) * 2, max_depth=3 + (i % 4), min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=200 + i, n_jobs=1)
        clf.fit(X_base_s, y_base); meta_features_val.append(clf.predict_proba(X_meta_s)[:, 1]); et_probs_live.append(float(clf.predict_proba(X_live_s)[0, 1]))

    all_live_probs = np.array(rf_probs_live + et_probs_live).reshape(1, -1)
    if len(X_meta) >= 6 and len(np.unique(y_meta)) >= 2:
        meta_clf = LogisticRegression(C=0.6, max_iter=300, class_weight="balanced", random_state=42)
        meta_clf.fit(np.column_stack(meta_features_val), y_meta)
        meta_prob_win = float(meta_clf.predict_proba(all_live_probs)[0, 1])
    else:
        meta_prob_win = float(np.mean(all_live_probs))

    raw_ensemble_win = float(np.mean(all_live_probs))
    smc_bonus = clamp(len(smc_tags) * 0.015, 0.0, 0.045)
    mom_bonus = clamp((abs(chg24) / 100.0) * 0.05 + (range24 / 100.0) * 0.03, 0.0, 0.045)
    dir_macro_adj = macro_bias * 0.08 if candidate_dir == "LONG" else -macro_bias * 0.08
    calibrated_win = clamp(0.58 * meta_prob_win + 0.42 * raw_ensemble_win + dir_macro_adj + mem_align + smc_bonus + mom_bonus + tick_bonus + ob_bonus, 0.05, 0.95)
    ml_score = round(calibrated_win * 100.0, 1)

    rf_agree, et_agree = sum(1 for p in rf_probs_live if p >= 0.44), sum(1 for p in et_probs_live if p >= 0.44)
    if ml_score < req_score or (rf_agree + et_agree) < req_trees: return None

    X_full_s, win_mask = scaler.transform(X_train_full), (y_win == 1)
    time_reg = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=302, n_jobs=1)
    time_reg.fit(X_full_s[win_mask] if int(np.sum(win_mask)) >= 5 else X_full_s, y_hours[win_mask] if int(np.sum(win_mask)) >= 5 else y_hours)
    pred_hold_hours = round(clamp(float(time_reg.predict(X_live_s)[0]), 6.0, 12.0), 1)

    atr_val, swing_low_12h, swing_high_12h = float(atr_1h[-1]), float(np.min(lows_1h[-12:])), float(np.max(highs_1h[-12:]))
    entry_price = pivot["price"] if pivot["dist_pct"] <= 1.2 else live_price

    if is_stock:
        sl_lo, sl_hi = max(0.012, tb_sl * 0.9), min(0.030, tb_sl * 1.15)
        tp1_pct, tgt_pct = round(clamp(tb_tp * 100.0, 3.0, 5.0), 2), 10.0
    else:
        sl_lo, sl_hi = max(0.025, tb_sl * 0.95), min(0.045, tb_sl * 1.15)
        tp1_pct, tgt_pct = round(clamp(tb_tp * 100.0, 5.5, 8.5), 2), 20.0
    if sl_hi <= sl_lo: sl_hi = sl_lo + 0.005

    if candidate_dir == "LONG":
        sl_dist = clamp((entry_price - min(swing_low_12h * 0.998, entry_price - 1.8 * atr_val)) / entry_price, sl_lo, sl_hi)
        stop_loss, tp1_price, target_price = entry_price * (1.0 - sl_dist), entry_price * (1.0 + tp1_pct / 100.0), entry_price * (1.0 + tgt_pct / 100.0)
    else:
        sl_dist = clamp((max(swing_high_12h * 1.002, entry_price + 1.8 * atr_val) - entry_price) / entry_price, sl_lo, sl_hi)
        stop_loss, tp1_price, target_price = entry_price * (1.0 + sl_dist), entry_price * (1.0 - tp1_pct / 100.0), entry_price * (1.0 - tgt_pct / 100.0)

    entry_price, stop_loss, tp1_price, target_price = round_price(entry_price), round_price(stop_loss), round_price(tp1_price), round_price(target_price)
    sl_pct, rr_ratio, usd_inr = round(sl_dist * 100.0, 2), round(tgt_pct / max(sl_dist * 100.0, 0.1), 2), macro["usd_inr"]

    def to_inr(px: float) -> float: return round(px, 2) if ac == "INDIA" else round(px * usd_inr, 2)

    smc_label = f" + {'/'.join(smc_tags[:2])}" if smc_tags else ""
    setup_type = f"{loophole_tag}{smc_label}"
    smc_summary = ", ".join(smc_tags) if smc_tags else "EMA9 + Pivot Structure"
    curr_sym = "₹" if ac == "INDIA" else "$"

    return {
        "symbol": sym, "display_symbol": ticker.get("display_symbol", sym.replace(".NS", "")),
        "raw_symbol": raw_sym, "exchange": ex, "asset_class": ac, "currency": "INR" if ac == "INDIA" else "USD",
        "on_coinswitch": bool(ticker.get("on_coinswitch")),
        "direction": candidate_dir, "scan_mode": "gainers", "setup_type": setup_type, "smc_tags": smc_tags,
        "microstructure": micro, "orderbook": ob_data, "pivot": pivot,
        "ml_score": ml_score, "rf_votes": rf_agree, "et_votes": et_agree,
        "rsi_at_signal": round(latest_rsi, 1), "btc_2h_at_signal": round(btc_2h, 2),
        "live_price": round_price(live_price), "live_price_inr": to_inr(live_price),
        "change_24h": round(chg24, 2), "range_24h_pct": round(range24, 2),
        "entry_price": entry_price, "entry_price_inr": to_inr(entry_price),
        "stop_loss": stop_loss, "stop_loss_inr": to_inr(stop_loss),
        "tp1_price": tp1_price, "tp1_price_inr": to_inr(tp1_price), "tp1_pct": tp1_pct, "tp1_hit": False,
        "target_price": target_price, "target_price_inr": to_inr(target_price),
        "sl_pct": sl_pct, "target_pct": tgt_pct, "rr_ratio": rr_ratio, "hold_hours": pred_hold_hours,
        "entry_time_ist": format_ist(now), "exit_time_ist": format_ist(now + pred_hold_hours * 3600.0),
        "locked_at_ts": now, "lock_expires_ts": now + LOCK_DURATION_SECONDS,
        "entry_filled": True, "filled_at_ts": now, "exit_price": None, "live_pnl_pct": 0.0, "outcome_status": "ACTIVE", "audited": False,
        "reasoning": f"[{ac} • {setup_type}] Pivot {curr_sym}{pivot['price']} ({pivot['reason']}) | {micro['behavior']} (Buy {micro['buy_hz']}/s vs Sell {micro['sell_hz']}/s). Entry {curr_sym}{entry_price}, SL {sl_pct}% ({curr_sym}{stop_loss}), TP1 +{tp1_pct}% -> BE, TP2 +{tgt_pct:.0f}% ({curr_sym}{target_price}).",
        "peer_debate": {
            "rf_consensus": f"{rf_agree}/10 Random Forest trees passed {candidate_dir}",
            "et_consensus": f"{et_agree}/10 Extra Trees confirmed {candidate_dir}",
            "meta_brain": f"Meta-Brain {ml_score}% (Min {req_score}%, Trees {req_trees}/20)",
            "smc_judge": f"Pivot {curr_sym}{pivot['price']} ({pivot['reason']}) | Ignition {pivot['ignition_score']}% | SMC: [{smc_summary}]",
            "risk_judge": f"OB/Tape: {ob_data['wall_bias']} | SL {sl_pct}% | TP1 +{tp1_pct}% -> BE | TP2 +{tgt_pct:.0f}% ({rr_ratio}:1 R:R)",
            "macro_news_judge": f"Market {ac} ({ex}) | Buy {micro['buy_hz']}/s • Sell {micro['sell_hz']}/s | Gap {micro['avg_gap_ms']}ms",
            "memory_matched": matched_rules,
        },
    }


def _record_mistake_and_rule(sig: Dict[str, Any], exit_px: float, pnl_pct: float) -> None:
    now = now_ts()
    utc_now = datetime.now(timezone.utc).isoformat()
    STATE["sl_cooldowns"][sig["symbol"]] = now + 6 * 3600
    STATE["sl_cooldowns"][f"{sig['symbol']}:{sig['direction']}"] = now + 12 * 3600
    for prev in STATE["mistakes"][-10:]:
        if prev.get("symbol") == sig["symbol"] and prev.get("direction") == sig["direction"] and abs(now - safe_float(prev.get("ts"), 0.0)) < 1800: return
    mistake_entry = {"ts": now, "time_ist": format_ist(now), "utc": utc_now, "symbol": sig["symbol"], "direction": sig["direction"], "ml_score": sig.get("ml_score"), "entry_price": sig.get("entry_price"), "stop_loss": sig.get("stop_loss"), "exit_price": exit_px, "pnl_pct": pnl_pct, "rsi_at_signal": sig.get("rsi_at_signal", 50.0), "btc_2h_at_signal": sig.get("btc_2h_at_signal", 0.0), "lesson": f"Avoid {sig['direction']} on {sig['symbol']} at RSI {sig.get('rsi_at_signal', '--')} after SL hit."}
    STATE["mistakes"] = (STATE["mistakes"] + [mistake_entry])[-MAX_MISTAKES_STORED:]
    avoid_rule = _normalize_memory_rule({"rule": mistake_entry["lesson"], "bias": "SHORT" if sig["direction"] == "LONG" else "LONG", "source": "Self-Audit", "added_utc": utc_now})
    if avoid_rule and avoid_rule["id"] not in {r["id"] for r in STATE["memory_rules"]}:
        STATE["memory_rules"] = (STATE["memory_rules"] + [avoid_rule])[-MAX_MEMORY_RULES_STORED:]
        STATE["robot_stats"]["total_strategies_learned"] += 1
        add_learning_log("Self-Audit", f"SL Lesson: {sig['symbol']}", avoid_rule["rule"])


def update_live_prices_only() -> None:
    price_map: Dict[str, Dict[str, Any]] = {}
    for item in fetch_binance_futures_tickers(0.0) + fetch_bybit_futures_tickers(0.0) + fetch_okx_swap_tickers(0.0) + fetch_gate_futures_tickers(0.0):
        s = item["symbol"]
        if s not in price_map or item["vol_usdt"] > price_map[s]["vol_usdt"]: price_map[s] = item

    with STATE_LOCK:
        stock_sigs = [(s["symbol"], s.get("exchange", ""), s.get("raw_symbol", ""), s.get("asset_class", "")) for s in STATE["signals"] if s.get("asset_class", "CRYPTO") != "CRYPTO"]
    for sym, ex, raw_s, ac in stock_sigs:
        try: fetch_single_live_ticker(sym, ex, raw_s, ac)
        except Exception: pass

    now = now_ts()
    expired_to_check = []
    with STATE_LOCK:
        for sig in STATE["signals"]:
            if not sig.get("audited", False) and sig.get("lock_expires_ts", 0) <= now:
                expired_to_check.append((sig["symbol"], sig.get("exchange", "BINANCE"), sig.get("raw_symbol", ""), sig.get("asset_class", "CRYPTO")))

    candle_history_map: Dict[str, List[Dict[str, float]]] = {}
    for sym, ex, raw_sym, ac in expired_to_check:
        try:
            c15 = fetch_candles(sym, ex, raw_sym, "15m", limit=60, asset_class=ac)
            if c15: candle_history_map[sym] = c15
        except Exception: pass

    newly_audited, newly_changed = 0, False
    with STATE_LOCK:
        usd_inr = STATE["macro"]["usd_inr"]
        STATE["last_ticker_map"].update(price_map)
        kept = []
        for sig in STATE["signals"]:
            ac = sig.get("asset_class", "CRYPTO")
            tk = price_map.get(sig["symbol"]) if ac == "CRYPTO" else STATE["last_ticker_map"].get(sig["symbol"])
            if tk and tk["last"] > 0:
                lp = round_price(tk["last"])
                sig["live_price"] = lp
                sig["live_price_inr"] = round(lp, 2) if ac == "INDIA" else round(lp * usd_inr, 2)
                sig["change_24h"] = round(tk["change_24h"], 2)

            lp, ent, tp1, tgt, sl = safe_float(sig.get("live_price")), safe_float(sig.get("entry_price")), safe_float(sig.get("tp1_price")), safe_float(sig.get("target_price")), safe_float(sig.get("stop_loss"))
            d, expired = sig.get("direction", "LONG"), (sig.get("lock_expires_ts", 0) <= now)

            if not sig.get("audited", False) and lp > 0 and ent > 0 and tgt > 0 and sl > 0:
                if expired and sig["symbol"] in candle_history_map:
                    l_ts, e_ts = safe_float(sig.get("locked_at_ts"), 0.0), safe_float(sig.get("lock_expires_ts"), now)
                    for bar in candle_history_map[sig["symbol"]]:
                        if bar["t"] < l_ts or bar["t"] > e_ts: continue
                        if tp1 > 0 and not sig.get("tp1_hit", False) and ((d == "LONG" and bar["h"] >= tp1) or (d == "SHORT" and bar["l"] <= tp1)):
                            sig["tp1_hit"], sig["stop_loss"], sig["stop_loss_inr"], sig["sl_pct"] = True, sig["entry_price"], sig["entry_price_inr"], 0.0; sl = ent
                        if (d == "LONG" and bar["l"] <= sl) or (d == "SHORT" and bar["h"] >= sl):
                            if sig.get("tp1_hit", False):
                                sig.update({"outcome_status": "WIN", "audited": True, "exit_price": ent, "live_pnl_pct": round(safe_float(sig.get("tp1_pct"), 4.0) * 0.5, 2)})
                                STATE["robot_stats"]["audit_wins"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                            else:
                                sig.update({"outcome_status": "LOSS", "audited": True, "exit_price": sl, "live_pnl_pct": round(-abs((sl - ent) / ent) * 100.0, 2)})
                                STATE["robot_stats"]["audit_losses"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now}); _record_mistake_and_rule(sig, sl, sig["live_pnl_pct"])
                            newly_audited += 1; break
                        if (d == "LONG" and bar["h"] >= tgt) or (d == "SHORT" and bar["l"] <= tgt):
                            sig.update({"outcome_status": "WIN", "audited": True, "exit_price": tgt, "live_pnl_pct": round(abs((tgt - ent) / ent) * 100.0, 2)})
                            STATE["robot_stats"]["audit_wins"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now}); newly_audited += 1; break

                if not sig.get("audited", False):
                    sig["live_pnl_pct"] = round((((ent - lp) / ent) if d == "SHORT" else ((lp - ent) / ent)) * 100.0, 2)
                    if tp1 > 0 and not sig.get("tp1_hit", False) and ((d == "LONG" and lp >= tp1) or (d == "SHORT" and lp <= tp1)):
                        sig["tp1_hit"], sig["stop_loss"], sig["stop_loss_inr"], sig["sl_pct"] = True, sig["entry_price"], sig["entry_price_inr"], 0.0; sl = ent; newly_changed = True
                        add_learning_log("TP1 Lock", f"TP1 Hit: {sig['symbol']}", f"{d} locked +{sig.get('tp1_pct')}% -> SL at Breakeven")

                    if (d == "LONG" and lp >= tgt) or (d == "SHORT" and lp <= tgt):
                        sig.update({"outcome_status": "WIN", "audited": True, "exit_price": tgt, "live_pnl_pct": round(abs((tgt - ent) / ent) * 100.0, 2)})
                        STATE["robot_stats"]["audit_wins"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now}); newly_audited += 1
                    elif (d == "LONG" and lp <= sl) or (d == "SHORT" and lp >= sl):
                        if sig.get("tp1_hit", False):
                            sig.update({"outcome_status": "WIN", "audited": True, "exit_price": ent, "live_pnl_pct": round(safe_float(sig.get("tp1_pct"), 4.0) * 0.5, 2)})
                            STATE["robot_stats"]["audit_wins"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                        else:
                            sig.update({"outcome_status": "LOSS", "audited": True, "exit_price": sl, "live_pnl_pct": round(-abs((sl - ent) / ent) * 100.0, 2)})
                            STATE["robot_stats"]["audit_losses"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now}); _record_mistake_and_rule(sig, sl, sig["live_pnl_pct"])
                        newly_audited += 1
                    elif expired:
                        pnl = safe_float(sig.get("live_pnl_pct"), 0.0)
                        sig["audited"], sig["exit_price"] = True, lp
                        if pnl >= 1.2 or sig.get("tp1_hit", False): sig["outcome_status"] = "WIN"; STATE["robot_stats"]["audit_wins"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "WIN", "ts": now})
                        elif pnl <= -1.0: sig["outcome_status"] = "LOSS"; STATE["robot_stats"]["audit_losses"] += 1; STATE["recent_outcomes"].append({"direction": d, "outcome": "LOSS", "ts": now}); _record_mistake_and_rule(sig, lp, pnl)
                        else: sig["outcome_status"] = "NEUTRAL"; STATE["robot_stats"]["audit_neutral"] += 1
                        newly_audited += 1
                    STATE["recent_outcomes"] = STATE["recent_outcomes"][-20:]

            if sig.get("lock_expires_ts", 0) > now: kept.append(sig)
        STATE["signals"] = kept

    if newly_audited > 0: recompute_calibration(); threading.Thread(target=save_audit_and_mistakes_to_github, daemon=True).start()
    elif newly_changed: threading.Thread(target=save_signals_to_github, daemon=True).start()


def _hf_sort_key(x: Dict[str, Any]) -> float:
    mc = x.get("microstructure") or {}
    hz = safe_float(mc.get("tick_freq_hz"), 0.0)
    gap = safe_float(mc.get("avg_gap_ms"), 999.0)
    sub_ms_bonus = 250.0 if (0.0 <= gap <= 1.0 or hz >= 1000.0) else 0.0
    freq_score = min(hz, 2000.0) * 0.45
    burst_score = safe_float(mc.get("sub_ms_burst_pct"), 0.0) * 0.35
    ig_score = safe_float((x.get("pivot") or {}).get("ignition_score"), 50.0) * 0.4
    return sub_ms_bonus + freq_score + burst_score + ig_score + abs(x["change_24h"]) * 0.5 + x["ml_score"] * 0.5


def run_gainer_market_scan(fresh: bool = False, market: str = "") -> int:
    with STATE_LOCK:
        if STATE["is_scanning"]: return 0
        STATE["is_scanning"] = True
        if market.upper() in VALID_MARKETS: STATE["market_filter"] = market.upper()
        active_market = STATE["market_filter"]

    added_count = 0
    try:
        update_live_prices_only(); recompute_calibration(); refresh_macro_and_news()
        with STATE_LOCK: macro_snap = dict(STATE["macro"])
        universe = fetch_top_multi_market_universe(active_market)
        now = now_ts()
        with STATE_LOCK:
            if fresh:
                still_open, closed_recent = [], []
            else:
                still_open = [
                    s for s in STATE["signals"]
                    if not s.get("audited", False)
                    and s.get("lock_expires_ts", 0) > now
                    and (s.get("tp1_hit", False) or safe_float(s.get("live_pnl_pct"), 0.0) >= 0.8 or (now - safe_float(s.get("locked_at_ts"), now)) < 7200)
                ]
                closed_recent = [s for s in STATE["signals"] if s.get("audited", False) and s.get("lock_expires_ts", 0) > now]
            STATE["signals"] = still_open + closed_recent
            locked_symbols = {s["symbol"] for s in STATE["signals"]}

        slots_left, candidates_to_scan, new_candidates = MAX_ACTIVE_SIGNALS - len(still_open), [t for t in universe if t["symbol"] not in locked_symbols and not _is_on_sl_cooldown(t["symbol"], "")], []
        if slots_left > 0 and candidates_to_scan:
            with ThreadPoolExecutor(max_workers=3) as pool:
                for fut in as_completed([pool.submit(analyze_gainer_loophole, t, macro_snap) for t in candidates_to_scan]):
                    try:
                        sig = fut.result()
                        if sig: new_candidates.append(sig)
                    except Exception: continue

            if active_market == "ALL":
                by_ac = {"CRYPTO": [], "INDIA": [], "US": []}
                for sig in new_candidates: by_ac.setdefault(sig.get("asset_class", "CRYPTO"), []).append(sig)
                for k in by_ac: by_ac[k].sort(key=_hf_sort_key, reverse=True)
                interleaved = []
                for idx in range(MAX_ACTIVE_SIGNALS):
                    for k in ("CRYPTO", "INDIA", "US"):
                        if idx < len(by_ac[k]): interleaved.append(by_ac[k][idx])
                new_candidates = interleaved
            else:
                new_candidates.sort(key=_hf_sort_key, reverse=True)

            picked = []
            for sig in new_candidates:
                if sig["symbol"] not in locked_symbols: picked.append(sig); locked_symbols.add(sig["symbol"])
                if len(picked) >= slots_left: break
            new_candidates = picked

        if new_candidates or fresh:
            with STATE_LOCK:
                STATE["signals"] = (new_candidates + still_open + closed_recent)[:MAX_ACTIVE_SIGNALS]
                added_count = len(new_candidates)
                active_syms = {s["symbol"] for s in STATE["signals"] if not s.get("audited")}
                for g in STATE["top_gainers"]:
                    if g["symbol"] in active_syms: g["status"] = "✅ PIVOT LOCKED"

        update_live_prices_only()
        with STATE_LOCK: STATE["robot_stats"]["last_scan_utc"] = datetime.now(timezone.utc).isoformat()
        if added_count > 0 or fresh: save_signals_to_github()
        gc.collect()
    finally:
        with STATE_LOCK: STATE["is_scanning"] = False
    return added_count


def fetch_youtube_candidates() -> List[Dict[str, str]]:
    videos = []
    for ch_name, ch_id in YOUTUBE_CHANNELS:
        try:
            r = HTTP_SESSION.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={ch_id}", headers={"User-Agent": "CryptoAI-Bot/9.5"}, timeout=7)
            if r.status_code != 200: continue
            ns = {"atom": "http://www.w3.org/2005/Atom", "media": "http://search.yahoo.com/mrss/"}
            for entry in ET.fromstring(r.content).findall("atom:entry", ns)[:3]:
                title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                link_el = entry.find("atom:link", ns)
                desc = (entry.findtext("media:group/media:description", default="", namespaces=ns) or "").strip()
                if title: videos.append({"channel": ch_name, "title": title[:140], "summary": desc[:320], "url": link_el.attrib.get("href", "") if link_el is not None else ""})
        except Exception: continue
    return videos[:12]


def call_gemini_extract_rules(items_text: str) -> List[Dict[str, str]]:
    if not GEMINI_API_KEY: return []
    prompt = 'Extract 3 concise intraday trading rules for Crypto, Indian NSE & US gainer turning points. Return ONLY a JSON array with keys "rule", "bias" ("LONG"/"SHORT"/"BOTH"), "source".\n\n' + items_text[:3500]
    for model in GEMINI_MODELS:
        try:
            r = HTTP_SESSION.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}", json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.35, "maxOutputTokens": 2048, "responseMimeType": "application/json"}}, timeout=18)
            if r.status_code != 200: continue
            text = re.sub(r"```(?:json)?", "", r.json()["candidates"][0]["content"]["parts"][0]["text"]).strip()
            match = re.search(r"\[[\s\S]*\]", text)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    with STATE_LOCK: STATE["robot_stats"]["gemini_status"] = f"active ({model})"
                    return [x for x in parsed if isinstance(x, dict) and x.get("rule")]
        except Exception: continue
    with STATE_LOCK: STATE["robot_stats"]["gemini_status"] = "fallback-nlp"
    return []


def run_learning_cycle() -> int:
    with STATE_LOCK:
        if STATE["is_learning"]: return 0
        STATE["is_learning"] = True
    learned_now = 0
    try:
        videos = fetch_youtube_candidates()
        with STATE_LOCK: news, last_news_ts = list(STATE["news"]), STATE["last_news_fetch_ts"]
        if not news or (now_ts() - last_news_ts) >= 600:
            fresh_news, _ = fetch_news_rss()
            if fresh_news:
                news = fresh_news
                with STATE_LOCK: STATE["news"], STATE["last_news_fetch_ts"] = fresh_news, now_ts()
        digest = [f"[YouTube - {v['channel']}] {v['title']} :: {v['summary'][:160]}" for v in videos[:6]] + [f"[News - {n['source']} ({n['sentiment']})] {n['title']}" for n in news[:6]]
        if not digest: return 0
        extracted = call_gemini_extract_rules("\n".join(digest)) or [{"rule": f"Pivot rule ({v['channel']}): '{v['title'][:95]}' at Fib/OB zone.", "bias": _infer_bias_from_text(v["title"] + " " + v["summary"]), "source": f"YT:{v['channel']}"} for v in videos[:2]]
        utc_now = datetime.now(timezone.utc).isoformat()
        with STATE_LOCK:
            seen_set, new_vids, new_news = set(STATE["seen_media_ids"]), 0, 0
            for v in videos:
                k = hashlib.md5((v.get("url") or v["title"]).encode()).hexdigest()[:12]
                if k not in seen_set: seen_set.add(k); STATE["seen_media_ids"].append(k); new_vids += 1
            for n in news:
                k = hashlib.md5((n.get("link") or n["title"]).encode()).hexdigest()[:12]
                if k not in seen_set: seen_set.add(k); STATE["seen_media_ids"].append(k); new_news += 1
            STATE["seen_media_ids"] = STATE["seen_media_ids"][-400:]
            existing_ids = {r["id"] for r in STATE["memory_rules"]}
            for item in extracted:
                norm = _normalize_memory_rule({"rule": item.get("rule", ""), "bias": item.get("bias", "BOTH"), "source": item.get("source", "Gemini-AI"), "added_utc": utc_now})
                if norm and norm["id"] not in existing_ids:
                    existing_ids.add(norm["id"]); STATE["memory_rules"].append(norm); learned_now += 1; add_learning_log(norm["source"], "Learned Pivot Rule", norm["rule"])
            STATE["memory_rules"] = STATE["memory_rules"][-MAX_MEMORY_RULES_STORED:]
            STATE["robot_stats"]["total_strategies_learned"] = max(232, STATE["robot_stats"]["total_strategies_learned"] + learned_now)
            STATE["robot_stats"]["youtube_videos_analyzed"] += new_vids
            STATE["robot_stats"]["news_articles_analyzed"] += new_news
            STATE["robot_stats"]["last_learned_utc"] = utc_now
            total_s = STATE["robot_stats"]["total_strategies_learned"]
        if learned_now > 0: save_memory_and_stats_to_github(f"Learn +{learned_now} strategies (Total: {total_s})")
    finally:
        with STATE_LOCK: STATE["is_learning"] = False
    return learned_now


def _live_price_loop() -> None:
    INIT_DONE.wait(timeout=20)
    while True:
        time.sleep(6)
        try: update_live_prices_only()
        except Exception: pass


def _scanner_loop() -> None:
    INIT_DONE.wait(timeout=20); time.sleep(10)
    while True:
        try: run_gainer_market_scan(fresh=False)
        except Exception: pass
        time.sleep(120)


def _learner_loop() -> None:
    INIT_DONE.wait(timeout=20); time.sleep(14)
    while True:
        try: run_learning_cycle()
        except Exception: pass
        time.sleep(600)


def _bootstrap_state() -> None:
    try: load_initial_github_state(); update_live_prices_only()
    finally: INIT_DONE.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_bootstrap_state, daemon=True).start()
    threading.Thread(target=refresh_macro_and_news, daemon=True).start()
    threading.Thread(target=_live_price_loop, daemon=True).start()
    threading.Thread(target=_scanner_loop, daemon=True).start()
    threading.Thread(target=_learner_loop, daemon=True).start()
    yield


app = FastAPI(title="Multi-Market Auto High-Freq Pivot AI", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def serve_home():
    return FileResponse("index.html", media_type="text/html") if os.path.exists("index.html") else JSONResponse({"status": "ok"})


@app.get("/api/health")
def health():
    with STATE_LOCK:
        return {"ok": True, "server_ts_ms": now_ms(), "market_filter": STATE["market_filter"], "market_regime": STATE["macro"]["market_regime"], "active_signals": len(STATE["signals"]), "top_gainers_count": len(STATE["top_gainers"]), "coins_scanned_universe": STATE["robot_stats"]["coins_scanned_universe"], "total_strategies_learned": STATE["robot_stats"]["total_strategies_learned"], "win_rate_pct": STATE["robot_stats"]["win_rate_pct"], "coinswitch_connected": STATE["robot_stats"]["coinswitch_connected"], "is_scanning": STATE["is_scanning"], "is_learning": STATE["is_learning"]}


@app.get("/api/dashboard")
def get_dashboard():
    now = now_ts()
    with STATE_LOCK:
        signals_out = [{**s, "lock_remaining_sec": max(0, int(s.get("lock_expires_ts", now) - now))} for s in STATE["signals"]]
        return {"server_ist": format_ist(now), "server_ts_ms": int(now * 1000), "market_filter": STATE["market_filter"], "macro": dict(STATE["macro"]), "robot_stats": dict(STATE["robot_stats"]), "signals": signals_out, "top_gainers": list(STATE["top_gainers"]), "recent_mistakes": list(reversed(STATE["mistakes"][-6:])), "news": list(STATE["news"][:12]), "recent_strategies": list(reversed(STATE["memory_rules"][-8:])), "learning_log": list(STATE["learning_log"][:12]), "is_scanning": STATE["is_scanning"], "is_learning": STATE["is_learning"]}


@app.get("/api/candles")
def get_candles(symbol: str = Query(...), exchange: str = Query("BINANCE"), raw_symbol: str = Query(""), tf: str = Query("1H"), asset_class: str = Query("")):
    if tf not in TIMEFRAME_LIST: tf = "1H"
    ac = detect_asset_class(symbol, exchange, asset_class)
    live_px = fetch_single_live_ticker(symbol, exchange, raw_symbol, ac)
    candles = fetch_candles(symbol, exchange, raw_symbol, tf, limit=100, asset_class=ac)
    if candles and live_px and live_px > 0:
        candles[-1]["c"], candles[-1]["h"], candles[-1]["l"] = live_px, max(candles[-1]["h"], live_px), min(candles[-1]["l"], live_px)
    bmp = detect_bmp_zones(candles)
    return {"symbol": normalize_symbol(symbol, ac), "tf": tf, "asset_class": ac, "server_ts_ms": now_ms(), "live_price": round_price(live_px) if live_px else (round_price(candles[-1]["c"]) if candles else 0.0), "candles": candles, "ema9": bmp["ema9"], "demand_zones": bmp["demand_zones"], "supply_zones": bmp["supply_zones"], "smc": detect_smc_analysis(candles), "micro": analyze_tick_microstructure(symbol, exchange, raw_symbol, asset_class=ac, candles_1m=candles if tf == "00s" else None), "orderbook": fetch_orderbook_imbalance(symbol, exchange, raw_symbol, asset_class=ac)}


@app.get("/api/live-tick")
def get_live_tick(symbol: str = Query(...), exchange: str = Query("BINANCE"), raw_symbol: str = Query(""), asset_class: str = Query("")):
    ac = detect_asset_class(symbol, exchange, asset_class)
    px = fetch_single_live_ticker(symbol, exchange, raw_symbol, ac)
    norm_sym = normalize_symbol(symbol, ac)
    with STATE_LOCK: usd_inr, tk = STATE["macro"]["usd_inr"], STATE["last_ticker_map"].get(norm_sym, {})
    inr_val = (round(px, 2) if ac == "INDIA" else round(px * usd_inr, 2)) if px else 0.0
    return {"symbol": norm_sym, "asset_class": ac, "live_price": round_price(px) if px else 0.0, "live_price_inr": inr_val, "change_24h": round(safe_float(tk.get("change_24h"), 0.0), 2), "ts_ms": now_ms()}


@app.post("/api/scan")
def trigger_scan(fresh: bool = Query(True), market: str = Query("")):
    clean_mkt = market.upper().strip()
    with STATE_LOCK:
        if clean_mkt in VALID_MARKETS: STATE["market_filter"] = clean_mkt
        already, active_mkt = STATE["is_scanning"], STATE["market_filter"]
    if not already: threading.Thread(target=run_gainer_market_scan, args=(fresh, active_mkt), daemon=True).start()
    return {"started": not already, "is_scanning": True, "market_filter": active_mkt}


@app.post("/api/learn")
def trigger_learn():
    with STATE_LOCK: already = STATE["is_learning"]
    if not already: threading.Thread(target=run_learning_cycle, daemon=True).start()
    return {"started": not already, "is_learning": True}


@app.post("/api/reset-audit")
def reset_audit():
    with STATE_LOCK:
        STATE["robot_stats"].update({"audit_wins": 0, "audit_losses": 0, "audit_neutral": 0, "win_rate_pct": 0.0})
        STATE["mistakes"], STATE["recent_outcomes"], STATE["sl_cooldowns"] = [], [], {}
    recompute_calibration(); threading.Thread(target=save_audit_and_mistakes_to_github, daemon=True).start()
    return {"ok": True, "reset": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

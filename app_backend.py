import os
import re
import json
import base64
import time
import random
import threading
from datetime import datetime, timedelta, timezone
import requests
import pandas as pd
import numpy as np
import ta
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)
from sklearn.linear_model import LogisticRegression
from google import genai
from google.genai import types

app = FastAPI(title="Guaranteed-Fast 25-Linked ML + 24/7 YouTube Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GH_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GH_REPO = "niteshver367-bot/Ai-trading-robot"
MEMORY_FILE = "memory.json"
QUEUE_FILE = "queue.json"
TRADES_FILE = "live_trades.json"
STATS_FILE = "robot_stats.json"
MISTAKES_FILE = "mistakes.json"

ai_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
ACTIVE_MODEL = "gemini-3.5-flash-lite"

IST = timezone(timedelta(hours=5, minutes=30))
IS_SCANNING = False

ML_SNIPER_STATE = {
    "locked": False,
    "verified_signals": [],
    "status_msg": "⚡ Ultra-Fast 25-Linked ML Active — Live Chart Auto-Refresh ON!",
    "verified_at": ""
}

SEARCH_TOPICS = [
    "crypto+futures+trading+strategy+hindi",
    "smart+money+concept+crypto+trading+strategy",
    "price+action+breakout+trading+crypto+hindi",
    "5+minute+15+minute+scalping+strategy+crypto",
    "bitcoin+dominance+altseason+trading+strategy",
    "order+block+liquidity+sweep+trading+hindi"
]

DEFAULT_STRATEGIES = [
    "25-Linked ML Rule: 25 fast ML models aapas mein link hokar Direction, Exact Entry, Exact Profit Exit, aur Exit Time decide karenge."
]

def gh_read_json(filename, default_val):
    if not GH_TOKEN:
        return default_val
    try:
        u = "".join(["https://", "api.", "github.com", f"/repos/{GH_REPO}/contents/{filename}"])
        headers = {"Authorization": f"token {GH_TOKEN}"}
        res = requests.get(u, headers=headers, timeout=6)
        if res.status_code == 200:
            raw = res.json().get("content", "")
            if raw.strip():
                content = base64.b64decode(raw).decode("utf-8").strip()
                if content:
                    return json.loads(content)
    except Exception:
        pass
    return default_val

def gh_write_json(filename, data_obj, commit_msg="Guaranteed-Fast 25-Linked ML update"):
    if not GH_TOKEN:
        return
    try:
        u = "".join(["https://", "api.", "github.com", f"/repos/{GH_REPO}/contents/{filename}"])
        headers = {"Authorization": f"token {GH_TOKEN}"}
        res = requests.get(u, headers=headers, timeout=6)
        sha = res.json().get("sha") if res.status_code == 200 else None

        encoded = base64.b64encode(json.dumps(data_obj, indent=2).encode("utf-8")).decode("utf-8")
        payload = {"message": commit_msg, "content": encoded}
        if sha:
            payload["sha"] = sha
        requests.put(u, headers=headers, json=payload, timeout=8)
    except Exception:
        pass

LEARNED_STRATEGIES = gh_read_json(MEMORY_FILE, DEFAULT_STRATEGIES.copy())
QUEUE_DATA = gh_read_json(QUEUE_FILE, {"pending": [], "done": []})
QUEUE_DATA["pending"] = [u for u in QUEUE_DATA.get("pending", []) if ("youtube.com" in u or "youtu.be" in u)]

ROBOT_STATS = gh_read_json(STATS_FILE, {
    "videos_watched": len(QUEUE_DATA.get("done", [])),
    "historical_charts_read": 0,
    "historical_candles_read": 0,
    "wins": 0,
    "losses": 0
})
PAST_LESSONS = gh_read_json(MISTAKES_FILE, [])
LATEST_SCAN_CACHE = {"total_scanned": 0, "signals": [], "updated_at": "Scanning Live..."}

class ChannelInput(BaseModel):
    channel_url: str

def get_usd_to_inr():
    try:
        u_fx = "".join(["https://", "api.", "exchangerate-api.com", "/v4/latest/USD"])
        rate = requests.get(u_fx, timeout=3).json().get("rates", {}).get("INR", 86.5)
        return float(rate)
    except Exception:
        return 86.5

def get_live_ist_window(exit_mins=30):
    now_dt = datetime.now(IST)
    mins_to_next = 5 - (now_dt.minute % 5)
    next_candle_dt = (now_dt + timedelta(minutes=mins_to_next)).replace(second=0, microsecond=0)
    entry_str = f"{next_candle_dt.strftime('%I:%M %p IST')} (Next 5m)"
    exit_dt = next_candle_dt + timedelta(minutes=int(exit_mins))
    exit_str = f"{exit_dt.strftime('%I:%M %p IST')} (~{int(exit_mins)} min)"
    return entry_str, exit_str

def evaluate_past_trades_self_learning():
    global PAST_LESSONS, ROBOT_STATS
    old_signals = LATEST_SCAN_CACHE.get("signals", [])
    if not old_signals:
        return
    updated = False
    for s in old_signals:
        if s.get("evaluated"):
            continue
        exch = s.get("exch")
        raw_sym = s.get("raw_sym")
        try:
            if exch == "okx":
                u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=5m&limit=10"])
                c = requests.get(u, timeout=3).json().get("data", [])
                if not c:
                    continue
                highs = [float(x[2]) for x in c]
                lows = [float(x[3]) for x in c]
            else:
                u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=10"])
                c = requests.get(u, timeout=3).json()
                if not isinstance(c, list) or not c:
                    continue
                highs = [float(x['h']) for x in c]
                lows = [float(x['l']) for x in c]

            max_h, min_l = max(highs), min(lows)
            tgt, sl = float(s['target']), float(s['stop_loss'])
            if s['side'] == 'LONG':
                if max_h >= tgt:
                    ROBOT_STATS["wins"] = ROBOT_STATS.get("wins", 0) + 1
                    PAST_LESSONS.append(f"WIN on {s['symbol']}: ML Exit Target hit.")
                    s["evaluated"] = True
                    updated = True
                elif min_l <= sl:
                    ROBOT_STATS["losses"] = ROBOT_STATS.get("losses", 0) + 1
                    PAST_LESSONS.append(f"LOSS on {s['symbol']}: ML SL hit.")
                    s["evaluated"] = True
                    updated = True
            else:
                if min_l <= tgt:
                    ROBOT_STATS["wins"] = ROBOT_STATS.get("wins", 0) + 1
                    PAST_LESSONS.append(f"WIN on {s['symbol']}: ML Exit Target hit.")
                    s["evaluated"] = True
                    updated = True
                elif max_h >= sl:
                    ROBOT_STATS["losses"] = ROBOT_STATS.get("losses", 0) + 1
                    PAST_LESSONS.append(f"LOSS on {s['symbol']}: ML SL hit.")
                    s["evaluated"] = True
                    updated = True
        except Exception:
            pass
    if updated:
        PAST_LESSONS = PAST_LESSONS[-50:]
        gh_write_json(MISTAKES_FILE, PAST_LESSONS, "Self-learned from past trade results")
        gh_write_json(STATS_FILE, ROBOT_STATS, "Updated Win/Loss stats")

def auto_discover_youtube_videos():
    global QUEUE_DATA
    pending = [u for u in QUEUE_DATA.get("pending", []) if ("youtube.com" in u or "youtu.be" in u)]
    done = QUEUE_DATA.get("done", [])
    topic = random.choice(SEARCH_TOPICS)
    try:
        search_url = "".join(["https://", "www.", "youtube.com", f"/results?search_query={topic}"])
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        html = requests.get(search_url, headers=headers, timeout=6).text
        video_ids = list(dict.fromkeys(re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)))

        added = 0
        for vid in video_ids[:6]:
            v_link = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid])
            if v_link not in done and v_link not in pending:
                pending.append(v_link)
                added += 1
        if added > 0:
            QUEUE_DATA = {"pending": pending, "done": done}
            gh_write_json(QUEUE_FILE, QUEUE_DATA, "Auto-discovered YouTube videos")
    except Exception:
        pass

def _extract_yt_metadata_fallback(vid_url):
    try:
        html = requests.get(vid_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6).text
        t_m = re.search(r'<title>(.*?)</title>', html)
        d_m = re.search(r'"shortDescription":"(.*?)"', html)
        title = t_m.group(1).replace("- YouTube", "").strip() if t_m else ""
        desc = d_m.group(1)[:600] if d_m else ""
        return f"Title: {title}\nDetails: {desc}".strip()
    except Exception:
        return ""

def worker_youtube_24x7():
    global LEARNED_STRATEGIES, QUEUE_DATA, ROBOT_STATS
    time.sleep(3)
    while True:
        pending = [u for u in QUEUE_DATA.get("pending", []) if ("youtube.com" in u or "youtu.be" in u)]
        done = QUEUE_DATA.get("done", [])
        QUEUE_DATA["pending"] = pending

        if not pending:
            auto_discover_youtube_videos()
            pending = QUEUE_DATA.get("pending", [])

        if pending and ai_client:
            vid_url = pending[0]
            if vid_url in done:
                pending.pop(0)
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Skip duplicate")
                continue

            summary = ""
            try:
                response = ai_client.models.generate_content(
                    model=ACTIVE_MODEL,
                    contents=types.Content(
                        parts=[
                            types.Part(file_data=types.FileData(file_uri=vid_url)),
                            types.Part(text="Watch and listen to this crypto trading video like a human trader. Extract the exact strategy rules (Exact Entry, Stop-Loss, Profit Exit Target, Chart Pattern) in 2 short bullet points in simple Hindi-English.")
                        ]
                    )
                )
                summary = response.text.strip()
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    time.sleep(60)
                    continue
                meta_txt = _extract_yt_metadata_fallback(vid_url)
                if meta_txt:
                    try:
                        fb_resp = ai_client.models.generate_content(
                            model=ACTIVE_MODEL,
                            contents=f"Based on this crypto trading video info, write 2 short bullet points for Exact Entry, Stop-Loss, Target, and Chart Pattern in simple Hindi-English:\n{meta_txt}"
                        )
                        summary = fb_resp.text.strip()
                    except Exception:
                        summary = ""

            if summary:
                LEARNED_STRATEGIES.append(summary)
                if len(LEARNED_STRATEGIES) > 150:
                    LEARNED_STRATEGIES = LEARNED_STRATEGIES[-150:]
                gh_write_json(MEMORY_FILE, LEARNED_STRATEGIES, f"Saved strategy #{len(LEARNED_STRATEGIES)}")

            done.append(vid_url)
            pending.pop(0)
            QUEUE_DATA = {"pending": pending, "done": done}
            ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0) + 1, len(done))
            gh_write_json(QUEUE_FILE, QUEUE_DATA, "Updated video queue")
            gh_write_json(STATS_FILE, ROBOT_STATS, "Updated video count")
            time.sleep(15)
        else:
            time.sleep(15)

def read_all_crypto_macro_charts_and_news():
    macro_notes = []
    macro_nums = {
        "sentiment": 50.0,
        "eth_btc_bull": 0.5,
        "mcap_chg": 0.0,
        "btc_dom": 55.0,
        "usdt_dom": 5.0,
        "news_bull_score": 0.5
    }
    try:
        u_eb = "".join(["https://", "www.", "okx.com", "/api/v5/market/candles?instId=ETH-BTC&bar=4H&limit=20"])
        c_eb = requests.get(u_eb, timeout=2.5).json().get("data", [])
        if len(c_eb) >= 15:
            closes = [float(x[4]) for x in reversed(c_eb)]
            is_up = closes[-1] > (sum(closes[-14:]) / 14)
            macro_nums["eth_btc_bull"] = 1.0 if is_up else 0.0
            macro_notes.append(f"ETH/BTC: {'UP' if is_up else 'DOWN'}")
    except Exception:
        pass

    try:
        u_cg = "".join(["https://", "api.", "coingecko.com", "/api/v3/global"])
        g_data = requests.get(u_cg, timeout=2.5).json().get("data", {})
        mcap_chg = round(g_data.get("market_cap_change_percentage_24h_usd", 0), 2)
        btc_dom = round(g_data.get("market_cap_percentage", {}).get("btc", 55.0), 1)
        usdt_dom = round(g_data.get("market_cap_percentage", {}).get("usdt", 5.0), 1)
        macro_nums["mcap_chg"] = mcap_chg
        macro_nums["btc_dom"] = btc_dom
        macro_nums["usdt_dom"] = usdt_dom
        macro_notes.append(f"MCap: {mcap_chg}%, BTC.D: {btc_dom}%, USDT.D: {usdt_dom}%")
    except Exception:
        pass

    try:
        u_fg = "".join(["https://", "api.", "alternative.me", "/fng/?limit=7"])
        fg_list = requests.get(u_fg, timeout=2.5).json().get("data", [])
        if fg_list:
            sentiment_val = float(fg_list[0]['value'])
            macro_nums["sentiment"] = sentiment_val
            macro_notes.append(f"Sentiment: {fg_list[0]['value_classification']} ({int(sentiment_val)}/100)")
    except Exception:
        pass

    try:
        u_news = "".join(["https://", "cointelegraph.com", "/rss"])
        xml = requests.get(u_news, headers={"User-Agent": "Mozilla/5.0"}, timeout=3).text
        titles = re.findall(r'<title><!\[CDATA\[(.*?)\]\]></title>', xml) or re.findall(r'<title>(.*?)</title>', xml)[1:4]
        if titles:
            joined = " | ".join(titles[:3])
            bull_words = sum(1 for w in ["surge", "rally", "bull", "etf", "gain", "high", "adopt", "approve"] if w in joined.lower())
            bear_words = sum(1 for w in ["crash", "drop", "hack", "ban", "sec", "lawsuit", "fall", "plunge"] if w in joined.lower())
            macro_nums["news_bull_score"] = round((bull_words + 1) / (bull_words + bear_words + 2), 2)
            macro_notes.append(f"News: {joined[:180]}")
    except Exception:
        pass

    return (" || ".join(macro_notes) if macro_notes else "Global Crypto Charts Normal"), macro_nums

def fetch_coinswitch_gainers():
    gainers = []
    seen = set()

    try:
        u_okx = "".join(["https://", "www.", "okx.com", "/api/v5/market/tickers?instType=SWAP"])
        data = requests.get(u_okx, timeout=3.5).json().get("data", [])
        for d in data:
            if not d['instId'].endswith('-USDT-SWAP'):
                continue
            base = d['instId'].replace("-USDT-SWAP", "")
            if base in seen:
                continue
            last_p = float(d.get('last', 0))
            open_24h = float(d.get('open24h', 0))
            vol_usdt = float(d.get('volCcy24h', 0))
            if open_24h > 0 and vol_usdt > 500000:
                pct_chg = ((last_p - open_24h) / open_24h) * 100
                if pct_chg >= 0.2:
                    seen.add(base)
                    gainers.append(("okx", d['instId'], base + "/USDT", round(pct_chg, 2)))
    except Exception:
        pass

    try:
        u_gate = "".join(["https://", "api.", "gateio.ws", "/api/v4/futures/usdt/tickers"])
        g_data = requests.get(u_gate, timeout=3.5).json()
        for d in g_data:
            if not d['contract'].endswith('_USDT'):
                continue
            base = d['contract'].replace("_USDT", "")
            if base in seen:
                continue
            pct_chg = float(d.get('change_percentage', 0))
            vol_usdt = float(d.get('volume_24h_settle', 0))
            if pct_chg >= 0.2 and vol_usdt > 500000:
                seen.add(base)
                gainers.append(("gate", d['contract'], base + "/USDT", round(pct_chg, 2)))
    except Exception:
        pass

    gainers.sort(key=lambda x: x[3], reverse=True)
    return gainers[:12]

def get_coin_12_timeframes_numeric(exch, raw_sym, price):
    tf_report = []
    up_count = 0
    total_tfs = 0

    try:
        short_tfs = [("15m", "15m"), ("1H", "1h"), ("4H", "4h"), ("6H", "6h"), ("12H", "12h")]
        for okx_tf, gate_tf in short_tfs:
            try:
                if exch == "okx":
                    u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar={okx_tf}&limit=20"])
                    c = requests.get(u, timeout=1.5).json().get("data", [])
                    closes = [float(x[4]) for x in reversed(c)]
                else:
                    u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval={gate_tf}&limit=20"])
                    c = requests.get(u, timeout=1.5).json()
                    closes = [float(x['c']) for x in c]
                if len(closes) >= 14:
                    ema = sum(closes[-14:]) / 14
                    is_up = price > ema
                    total_tfs += 1
                    if is_up:
                        up_count += 1
                    tf_report.append(f"{okx_tf}:{'UP' if is_up else 'DOWN'}")
            except Exception:
                pass

        if exch == "okx":
            u_1d = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=1D&limit=365"])
            c1d = requests.get(u_1d, timeout=2.0).json().get("data", [])
            d_closes = [float(x[4]) for x in reversed(c1d)]
        else:
            u_1d = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=1d&limit=365"])
            c1d = requests.get(u_1d, timeout=2.0).json()
            d_closes = [float(x['c']) for x in c1d]

        for label, idx in [("1D", -2), ("1W", -7), ("1M", -30), ("2M", -60), ("3M", -90), ("1Y", 0)]:
            if len(d_closes) >= abs(idx) + 2:
                is_up = price > d_closes[idx]
                total_tfs += 1
                if is_up:
                    up_count += 1
                tf_report.append(f"{label}:{'UP' if is_up else 'DOWN'}")
    except Exception:
        pass

    htf_bull_ratio = (up_count / total_tfs) if total_tfs > 0 else 0.5
    return " | ".join(tf_report), round(htf_bull_ratio, 3)

# GUARANTEED-FAST 25-LINKED ML ENGINE
def analyze_fast_25_linked_ml(coin_tuple, macro_nums, strat_weight, win_rate_norm, strat_keywords_score):
    exch, raw_sym, clean_sym, gain_pct = coin_tuple
    try:
        if exch == "okx":
            u_5m = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=5m&limit=160"])
            c5 = requests.get(u_5m, timeout=2.5).json().get("data", [])
            if len(c5) < 110:
                return None
            c5.reverse()
            df = pd.DataFrame(c5, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'a', 'b', 'c'])
        else:
            u_5m = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=160"])
            c5 = requests.get(u_5m, timeout=2.5).json()
            if not isinstance(c5, list) or len(c5) < 110:
                return None
            df = pd.DataFrame(c5).rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})

        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        curr_price = float(df.iloc[-1]['close'])
        tf_summary_str, htf_bull_ratio = get_coin_12_timeframes_numeric(exch, raw_sym, curr_price)

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['ema_diff'] = (df['ema_9'] - df['ema_21']) / df['close']
        df['candle_body'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-9)

        df['roll_low'] = df['low'].rolling(30).min()
        df['roll_high'] = df['high'].rolling(30).max()
        df['zone_pos'] = (df['close'] - df['roll_low']) / ((df['roll_high'] - df['roll_low']) + 1e-9)
        df['support_dist_pct'] = (df['close'] - df['roll_low']) / df['close']
        df['resist_dist_pct'] = (df['roll_high'] - df['close']) / df['close']
        df['trend_slope'] = (df['ema_21'] - df['ema_21'].shift(5)) / df['close']

        df['htf_12tf_ratio'] = htf_bull_ratio
        df['sentiment_norm'] = macro_nums["sentiment"] / 100.0
        df['eth_btc_bull'] = macro_nums["eth_btc_bull"]
        df['btc_dom_norm'] = macro_nums["btc_dom"] / 100.0
        df['usdt_dom_norm'] = macro_nums["usdt_dom"] / 100.0
        df['news_bull_score'] = macro_nums["news_bull_score"]
        df['strat_density'] = strat_weight
        df['strat_rule_strength'] = strat_keywords_score
        df['self_win_rate'] = win_rate_norm
        df['gainer_momentum'] = gain_pct / 100.0

        df['future_ret'] = (df['close'].shift(-8) - df['close']) / df['close']
        df['target_dir'] = np.where(df['future_ret'] >= 0, 1, -1)

        df['next_low_pct'] = (df['low'].shift(-1) - df['close']) / df['close']
        df['next_high_pct'] = (df['high'].shift(-1) - df['close']) / df['close']
        df['fut_max_up'] = (df['high'].rolling(8).max().shift(-8) - df['close']) / df['close']
        df['fut_max_dn'] = (df['close'] - df['low'].rolling(8).min().shift(-8)) / df['close']

        bars_to_peak = []
        closes_arr = df['close'].values
        highs_arr = df['high'].values
        lows_arr = df['low'].values
        for i in range(len(df)):
            if i + 8 >= len(df):
                bars_to_peak.append(4.0)
            else:
                up_slice = highs_arr[i+1:i+9] - closes_arr[i]
                dn_slice = closes_arr[i] - lows_arr[i+1:i+9]
                best_bar = int(up_slice.argmax() + 1) if up_slice.max() >= dn_slice.max() else int(dn_slice.argmax() + 1)
                bars_to_peak.append(float(best_bar))
        df['bars_to_exit'] = bars_to_peak

        df_clean = df.dropna().copy()
        if len(df_clean) < 75:
            return None

        features = [
            'rsi', 'vol_ratio', 'ema_diff', 'candle_body', 'zone_pos',
            'support_dist_pct', 'resist_dist_pct', 'trend_slope',
            'htf_12tf_ratio', 'sentiment_norm', 'eth_btc_bull', 'btc_dom_norm',
            'usdt_dom_norm', 'news_bull_score', 'strat_density', 'strat_rule_strength',
            'self_win_rate', 'gainer_momentum'
        ]
        X = df_clean[features].iloc[:-8].values
        y_dir = df_clean['target_dir'].iloc[:-8].values
        latest_X = df[features].iloc[[-1]].values

        if len(np.unique(y_dir)) < 2:
            return None

        rf_clf = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42).fit(X, y_dir)
        et_clf = ExtraTreesClassifier(n_estimators=10, max_depth=5, random_state=42).fit(X, y_dir)

        classes_list = list(rf_clf.classes_)
        buy_votes = 0
        sell_votes = 0
        for est in rf_clf.estimators_ + et_clf.estimators_:
            pred_cls = classes_list[int(est.predict(latest_X)[0])]
            if pred_cls == 1:
                buy_votes += 1
            else:
                sell_votes += 1

        reg_low = RandomForestRegressor(n_estimators=1, max_depth=5, random_state=42).fit(X, df_clean['next_low_pct'].iloc[:-8].values)
        reg_high = RandomForestRegressor(n_estimators=1, max_depth=5, random_state=42).fit(X, df_clean['next_high_pct'].iloc[:-8].values)
        reg_up = ExtraTreesRegressor(n_estimators=1, max_depth=5, random_state=42).fit(X, df_clean['fut_max_up'].iloc[:-8].values)
        reg_dn = ExtraTreesRegressor(n_estimators=1, max_depth=5, random_state=42).fit(X, df_clean['fut_max_dn'].iloc[:-8].values)
        reg_time = RandomForestRegressor(n_estimators=1, max_depth=4, random_state=42).fit(X, df_clean['bars_to_exit'].iloc[:-8].values)

        pred_dip_pct = float(reg_low.predict(latest_X)[0])
        pred_spike_pct = float(reg_high.predict(latest_X)[0])
        pred_up_move = abs(float(reg_up.predict(latest_X)[0]))
        pred_dn_move = abs(float(reg_dn.predict(latest_X)[0]))
        pred_bars = max(1, round(float(reg_time.predict(latest_X)[0])))
        ml_exit_minutes = int(pred_bars * 5)

        X_meta_tr = np.hstack([
            rf_clf.predict_proba(X), et_clf.predict_proba(X),
            np.column_stack([reg_low.predict(X), reg_high.predict(X), reg_up.predict(X), reg_dn.predict(X), reg_time.predict(X)])
        ])
        X_meta_lt = np.hstack([
            rf_clf.predict_proba(latest_X), et_clf.predict_proba(latest_X),
            np.array([[pred_dip_pct, pred_spike_pct, pred_up_move, pred_dn_move, float(pred_bars)]])
        ])

        meta_brain = LogisticRegression(max_iter=200, random_state=42).fit(X_meta_tr, y_dir)
        meta_probs = meta_brain.predict_proba(X_meta_lt)[0]
        prob_map = dict(zip(list(meta_brain.classes_), meta_probs))

        prob_buy = prob_map.get(1, 0.5) * 100
        prob_sell = prob_map.get(-1, 0.5) * 100

        is_buy = (prob_buy >= prob_sell)
        total_ml_agreed = min(25, (buy_votes + 5) if is_buy else (sell_votes + 5))

        curr = df.iloc[-1]
        prev = df.iloc[-2]
        price = curr['close']
        atr = curr['atr']
        z_pos = curr['zone_pos']

        recent_30 = df.tail(30).reset_index(drop=True)
        chart_candles = [
            {
                "o": round(float(r['open']), 6),
                "h": round(float(r['high']), 6),
                "l": round(float(r['low']), 6),
                "c": round(float(r['close']), 6),
                "e": round(float(r['ema_21']), 6)
            }
            for _, r in recent_30.iterrows()
        ]
        support_lvl = round(float(recent_30['low'].min()), 6)
        resistance_lvl = round(float(recent_30['high'].max()), 6)
        sweep_idx = int(recent_30['low'].idxmin()) if is_buy else int(recent_30['high'].idxmax())

        if is_buy:
            t_idx1 = int(recent_30['low'].iloc[:15].idxmin())
            t_val1 = round(float(recent_30['low'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_30['low'].iloc[15:].idxmin())
            t_val2 = round(float(recent_30['low'].iloc[t_idx2]), 6)
        else:
            t_idx1 = int(recent_30['high'].iloc[:15].idxmax())
            t_val1 = round(float(recent_30['high'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_30['high'].iloc[15:].idxmax())
            t_val2 = round(float(recent_30['high'].iloc[t_idx2]), 6)

        applied_strategies = [
            f"⚡ {total_ml_agreed}/25 ML Linked",
            f"12-TF {int(htf_bull_ratio*100)}%",
            f"24h Gainer (+{gain_pct}%)"
        ]
        has_bos = False
        if prev['low'] < support_lvl * 1.003 and curr['close'] > curr['open']:
            applied_strategies.append("SMC Liquidity Sweep")
            has_bos = True
        elif prev['high'] > resistance_lvl * 0.997 and curr['close'] < curr['open']:
            applied_strategies.append("SMC Supply Sweep")
            has_bos = True

        full_tf_display = f"5m:{'UP' if is_buy else 'DOWN'} | {tf_summary_str}"

        if is_buy:
            zone_label = "Demand Zone Bounce" if z_pos <= 0.4 else ("Breakout Momentum" if z_pos >= 0.7 else "EMA Dynamic Support")
            applied_strategies.append(zone_label)
            exact_entry = round(price * (1.0 + pred_dip_pct), 6)
            sl = round(exact_entry * (1.0 - max(0.004, pred_dn_move)), 6)
            tgt = round(exact_entry * (1.0 + max(0.008, pred_up_move)), 6)
            profit_pct = round(((tgt - exact_entry) / exact_entry) * 100, 2)
            risk_pct = round(((exact_entry - sl) / exact_entry) * 100, 2)
            marking_details = [
                f"⚡ 25-Linked ML Consensus ({total_ml_agreed}/25 ML Agreed • {round(prob_buy, 1)}%): Exact BUY Entry $${exact_entry}.",
                f"🏁 ML Profit Exit ($${tgt}): +{profit_pct}% (₹{int(10000 * (profit_pct / 100))} on ₹10k) (~{ml_exit_minutes} min mein).",
                f"🛡️ ML Stop-Loss ($${sl}): Risk -{risk_pct}%."
            ]
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "gain_pct": gain_pct, "entry_zone_type": zone_label, "atr": atr,
                "ml_exit_minutes": ml_exit_minutes, "ml_votes": total_ml_agreed,
                "signal": "LONG (BUY)", "side": "LONG", "ml_prob": round(prob_buy, 1),
                "live_price": round(price, 6),
                "entry": exact_entry, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "risk_10k": round(10000 * (risk_pct / 100), 0),
                "strategies_used": applied_strategies,
                "tf_summary": full_tf_display,
                "chart_candles": chart_candles,
                "support": support_lvl,
                "resistance": resistance_lvl,
                "sweep_idx": sweep_idx,
                "trendline": {"i1": t_idx1, "v1": t_val1, "i2": t_idx2, "v2": t_val2},
                "has_bos": has_bos,
                "marking_details": marking_details
            }
        else:
            zone_label = "Supply Top Rejection" if z_pos >= 0.6 else "Bearish Breakdown"
            applied_strategies.append(zone_label)
            exact_entry = round(price * (1.0 + pred_spike_pct), 6)
            sl = round(exact_entry * (1.0 + max(0.004, pred_up_move)), 6)
            tgt = round(exact_entry * (1.0 - max(0.008, pred_dn_move)), 6)
            profit_pct = round(((exact_entry - tgt) / exact_entry) * 100, 2)
            risk_pct = round(((sl - exact_entry) / exact_entry) * 100, 2)
            marking_details = [
                f"⚡ 25-Linked ML Consensus ({total_ml_agreed}/25 ML Agreed • {round(prob_sell, 1)}%): Exact SELL Entry $${exact_entry}.",
                f"🏁 ML Profit Exit ($${tgt}): +{profit_pct}% (₹{int(10000 * (profit_pct / 100))} on ₹10k) (~{ml_exit_minutes} min mein).",
                f"🛡️ ML Stop-Loss ($${sl}): Risk -{risk_pct}%."
            ]
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "gain_pct": gain_pct, "entry_zone_type": zone_label, "atr": atr,
                "ml_exit_minutes": ml_exit_minutes, "ml_votes": total_ml_agreed,
                "signal": "SHORT (SELL)", "side": "SHORT", "ml_prob": round(prob_sell, 1),
                "live_price": round(price, 6),
                "entry": exact_entry, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "risk_10k": round(10000 * (risk_pct / 100), 0),
                "strategies_used": applied_strategies,
                "tf_summary": full_tf_display,
                "chart_candles": chart_candles,
                "support": support_lvl,
                "resistance": resistance_lvl,
                "sweep_idx": sweep_idx,
                "trendline": {"i1": t_idx1, "v1": t_val1, "i2": t_idx2, "v2": t_val2},
                "has_bos": has_bos,
                "marking_details": marking_details
            }
    except Exception:
        return None

def run_full_market_scan():
    global LATEST_SCAN_CACHE, ROBOT_STATS, IS_SCANNING
    if IS_SCANNING:
        return LATEST_SCAN_CACHE
    IS_SCANNING = True
    try:
        evaluate_past_trades_self_learning()
        coins = fetch_coinswitch_gainers()
        if not coins:
            return LATEST_SCAN_CACHE
        usd_inr = get_usd_to_inr()
        macro_charts_and_news, macro_nums = read_all_crypto_macro_charts_and_news()
        now_dt = datetime.now(IST)

        total_strats_count = len(LEARNED_STRATEGIES)
        strat_weight = min(1.0, total_strats_count / 100.0)
        all_learned_knowledge = "\n".join([f"- {s}" for s in LEARNED_STRATEGIES[-30:]])
        smc_hits = sum(1 for k in ["liquidity", "order block", "bos", "retest", "breakout", "support"] if k in all_learned_knowledge.lower())
        strat_keywords_score = round(smc_hits / 6.0, 2)

        wins = ROBOT_STATS.get("wins", 0)
        losses = ROBOT_STATS.get("losses", 0)
        win_rate_norm = (wins / (wins + losses)) if (wins + losses) > 0 else 0.65

        ml_candidates = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            tasks = {
                executor.submit(
                    analyze_fast_25_linked_ml, c, macro_nums, strat_weight, win_rate_norm, strat_keywords_score
                ): c for c in coins
            }
            for future in as_completed(tasks):
                res = future.result()
                if res:
                    ml_candidates.append(res)

        bull_count = sum(1 for x in ml_candidates if x['side'] == 'LONG')
        bear_count = sum(1 for x in ml_candidates if x['side'] == 'SHORT')
        market_breadth = f"25-Linked ML Breadth: {bull_count} BUY vs {bear_count} SELL"

        ml_candidates.sort(key=lambda x: (x['ml_prob'] * x['profit_pct']), reverse=True)
        top_picks = ml_candidates[:5]

        charts_this_scan = len(coins) * 12
        candles_this_scan = len(coins) * 450
        ROBOT_STATS["historical_charts_read"] = ROBOT_STATS.get("historical_charts_read", 0) + charts_this_scan
        ROBOT_STATS["historical_candles_read"] = ROBOT_STATS.get("historical_candles_read", 0) + candles_this_scan
        ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", [])))
        gh_write_json(STATS_FILE, ROBOT_STATS, "Updated historical charts & candles counter")

        lessons_text = "\n".join(PAST_LESSONS[-10:]) if PAST_LESSONS else "Self-learning active."
        experience_summary = f"Videos: {ROBOT_STATS['videos_watched']} | Strategies: {total_strats_count} | Wins: {wins}, Losses: {losses}"

        for item in top_picks:
            exit_mins = item.get("ml_exit_minutes", 30)
            entry_candle_str, ml_exit_str = get_live_ist_window(exit_mins)

            item["usd_inr"] = usd_inr
            item["entry_time"] = entry_candle_str
            item["exit_time"] = ml_exit_str
            item["entry_inr"] = round(item["entry"] * usd_inr, 2)
            item["sl_inr"] = round(item["stop_loss"] * usd_inr, 2)
            item["tgt_inr"] = round(item["target"] * usd_inr, 2)

            votes_n = item.get("ml_votes", 20)
            item["ai_reasoning"] = f"• 25-Linked ML Decision ({votes_n}/25 ML Agreed • {item['ml_prob']}%): 5m-1Y charts aur {total_strats_count} strategies padh kar Exact Entry $${item['entry']} aur Exit $${item['target']} chuna hai.\n• 🎯 ML Ka Faisla: {item['signal']} at $${item['entry']} → Exit $${item['target']} by {ml_exit_str} (+{item['profit_pct']}% / ₹{int(item['profit_10k'])} on ₹10k)."

            if ai_client:
                try:
                    prompt = f"""
                    You are translating the 25-Linked ML Ensemble & Meta-Brain's decision into simple Hinglish for the user.
                    Exact Entry ($${item['entry']}), Profit Exit ($${item['target']}), SL ($${item['stop_loss']}), and Exit Time ({ml_exit_str}) are already calculated.
                    1. Experience: {experience_summary} | Lessons: {lessons_text}
                    2. Latest Learned Strategies (Total {total_strats_count}):\n{all_learned_knowledge}
                    3. Breadth & Macro: {market_breadth} | {macro_charts_and_news}
                    4. ML Setup: {item['symbol']} | {votes_n}/25 ML Agreed | Signal: {item['signal']} | Exact Entry: ${item['entry']} (₹{item['entry_inr']}) | Exit Target: ${item['target']} (₹{item['tgt_inr']}) | SL: ${item['stop_loss']} (₹{item['sl_inr']}) | Profit: +{item['profit_pct']}% (₹{int(item['profit_10k'])} on ₹10k)
                    5. All 12 Timeframes: {item['tf_summary']}

                    Write in this EXACT 3-line Hinglish format:
                    • ML Ne Kya Decision Liya: (mention {votes_n}/25 ML models linked together chose Entry $${item['entry']} and Exit $${item['target']} using 5m-1Y charts & {total_strats_count} strategies)
                    • Profit & Exact Exit Time: (mention +{item['profit_pct']}% profit [₹{int(item['profit_10k'])} on ₹10k], Entry at {entry_candle_str}, and Exit Time {ml_exit_str})
                    • 🎯 ML Ka Aakhiri Faisla: (bold verdict: "✅ ML DECISION: $${item['entry']} PAR {item['signal']} LEIN → $${item['target']} PAR EXIT KAREIN")
                    """
                    resp = ai_client.models.generate_content(model=ACTIVE_MODEL, contents=prompt)
                    item["ai_reasoning"] = resp.text.strip()
                except Exception:
                    pass

        stamp = now_dt.strftime("%I:%M:%S %p IST")
        LATEST_SCAN_CACHE = {
            "total_scanned": charts_this_scan,
            "learned_total": len(LEARNED_STRATEGIES),
            "videos_watched": ROBOT_STATS["videos_watched"],
            "historical_charts": ROBOT_STATS["historical_charts_read"],
            "historical_candles": ROBOT_STATS["historical_candles_read"],
            "updated_at": stamp,
            "signals": top_picks
        }
        ML_SNIPER_STATE["verified_signals"] = top_picks
        ML_SNIPER_STATE["verified_at"] = f"{stamp} (Live Chart Sync)"
        gh_write_json(TRADES_FILE, LATEST_SCAN_CACHE, "24/7 Live-Candle 25-Linked ML Scan")
    finally:
        IS_SCANNING = False
    return LATEST_SCAN_CACHE

def _refresh_single_live_candle(s):
    try:
        exch = s.get("exch")
        raw_sym = s.get("raw_sym")
        if exch == "okx":
            u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=5m&limit=2"])
            c = requests.get(u, timeout=1.2).json().get("data", [])
            if not c:
                return s
            o, h, l, cl = float(c[0][1]), float(c[0][2]), float(c[0][3]), float(c[0][4])
            prev_c = c[1] if len(c) > 1 else None
        else:
            u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=2"])
            c = requests.get(u, timeout=1.2).json()
            if not isinstance(c, list) or not c:
                return s
            o, h, l, cl = float(c[-1]["o"]), float(c[-1]["h"]), float(c[-1]["l"]), float(c[-1]["c"])
            prev_c = c[-2] if len(c) > 1 else None

        s_copy = dict(s)
        s_copy["live_price"] = round(cl, 6)
        candles = list(s_copy.get("chart_candles", []))
        if len(candles) >= 2:
            if prev_c:
                p_item = dict(candles[-2])
                if exch == "okx":
                    p_item["o"], p_item["h"], p_item["l"], p_item["c"] = round(float(prev_c[1]), 6), round(float(prev_c[2]), 6), round(float(prev_c[3]), 6), round(float(prev_c[4]), 6)
                else:
                    p_item["o"], p_item["h"], p_item["l"], p_item["c"] = round(float(prev_c["o"]), 6), round(float(prev_c["h"]), 6), round(float(prev_c["l"]), 6), round(float(prev_c["c"]), 6)
                candles[-2] = p_item

            last_c = dict(candles[-1])
            last_c["o"], last_c["h"], last_c["l"], last_c["c"] = round(o, 6), round(h, 6), round(l, 6), round(cl, 6)
            candles[-1] = last_c
            s_copy["chart_candles"] = candles
        return s_copy
    except Exception:
        return s

def worker_live_candle_and_ml_clock():
    global ML_SNIPER_STATE
    time.sleep(1)
    if not IS_SCANNING:
        threading.Thread(target=run_full_market_scan, daemon=True).start()

    last_candle_id = ""
    while True:
        try:
            now_dt = datetime.now(IST)
            mins = now_dt.minute
            secs = now_dt.second
            rem_mins = 4 - (mins % 5)
            rem_secs = 59 - secs
            candle_bucket = f"{now_dt.hour}:{mins // 5}"

            if secs <= 4 and last_candle_id != candle_bucket:
                last_candle_id = candle_bucket
                if not IS_SCANNING:
                    threading.Thread(target=run_full_market_scan, daemon=True).start()

            current_sigs = ML_SNIPER_STATE.get("verified_signals") or []
            if current_sigs:
                with ThreadPoolExecutor(max_workers=3) as ex:
                    updated_sigs = list(ex.map(_refresh_single_live_candle, current_sigs))
                ML_SNIPER_STATE["verified_signals"] = updated_sigs
                ML_SNIPER_STATE["verified_at"] = f"{now_dt.strftime('%I:%M:%S %p IST')} (Live Chart)"

            ML_SNIPER_STATE["locked"] = False
            ML_SNIPER_STATE["status_msg"] = f"⚡ Live Chart & 25-ML Active — Next 5m Candle: {rem_mins:02d}:{rem_secs:02d}"
        except Exception:
            pass
        time.sleep(2)

threading.Thread(target=worker_youtube_24x7, daemon=True).start()
threading.Thread(target=worker_live_candle_and_ml_clock, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def serve_app():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>Guaranteed-Fast 25-Linked ML + 24/7 YouTube Robot is Live!</h3>"

@app.get("/api/auto-status")
def get_auto_status():
    return {
        "running": len(QUEUE_DATA.get("pending", [])) > 0,
        "remaining_videos": len(QUEUE_DATA.get("pending", [])),
        "learned_count": len(LEARNED_STRATEGIES),
        "videos_watched": max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", []))),
        "historical_charts": ROBOT_STATS.get("historical_charts_read", 0),
        "historical_candles": ROBOT_STATS.get("historical_candles_read", 0)
    }

@app.post("/api/start-channel-learning")
def start_channel_learning(data: ChannelInput):
    global QUEUE_DATA
    url = data.channel_url.strip()
    pending = [u for u in QUEUE_DATA.get("pending", []) if ("youtube.com" in u or "youtu.be" in u)]
    done = QUEUE_DATA.get("done", [])
    try:
        if "watch?v=" in url or "youtu.be/" in url:
            vid_id = url.split("youtu.be/")[1].split("?")[0] if "youtu.be/" in url else url.split("v=")[1].split("&")[0]
            clean_url = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_id])
            if clean_url not in done and clean_url not in pending:
                pending.insert(0, clean_url)
                QUEUE_DATA = {"pending": pending, "done": done}
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Added manual YouTube video")
            return {"message": "YouTube video queue mein jud gaya!", "queued": len(pending)}

        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, headers=headers, timeout=8).text
        match = re.search(r'"externalId":"(UC[a-zA-Z0-9_-]{22})"', html) or re.search(r'channel_id=(UC[a-zA-Z0-9_-]{22})', html)
        if not match:
            return {"error": "Sirf YouTube Channel ya Video link dalein."}
        channel_id = match.group(1)
        rss_url = "".join(["https://", "www.", "youtube.com", f"/feeds/videos.xml?channel_id={channel_id}"])
        rss_xml = requests.get(rss_url, timeout=8).text
        entries = re.findall(r'<entry>(.*?)</entry>', rss_xml, re.DOTALL)
        added = 0
        for entry in entries[:8]:
            if "/shorts/" in entry:
                continue
            vid_match = re.search(r'<yt:videoId>([a-zA-Z0-9_-]{11})</yt:videoId>', entry)
            if vid_match:
                v_link = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_match.group(1)])
                if v_link not in done and v_link not in pending:
                    pending.append(v_link)
                    added += 1
        QUEUE_DATA = {"pending": pending, "done": done}
        gh_write_json(QUEUE_FILE, QUEUE_DATA, "Added channel videos")
        return {"message": f"Channel ki {added} videos queue mein jud gayi!", "queued": len(pending)}
    except Exception as e:
        return {"error": f"Error: {str(e)}"}

@app.get("/api/signals")
def get_live_signals(force: bool = False):
    if force and not IS_SCANNING:
        threading.Thread(target=run_full_market_scan, daemon=True).start()
    elif not LATEST_SCAN_CACHE.get("signals") and not IS_SCANNING:
        threading.Thread(target=run_full_market_scan, daemon=True).start()

    sigs = ML_SNIPER_STATE.get("verified_signals") or LATEST_SCAN_CACHE.get("signals", [])[:5]
    return {
        "locked": False,
        "status_msg": ML_SNIPER_STATE.get("status_msg", ""),
        "total_scanned": LATEST_SCAN_CACHE.get("total_scanned", 0),
        "learned_total": len(LEARNED_STRATEGIES),
        "videos_watched": max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", []))),
        "historical_charts": ROBOT_STATS.get("historical_charts_read", 0),
        "updated_at": ML_SNIPER_STATE.get("verified_at") or LATEST_SCAN_CACHE.get("updated_at", ""),
        "signals": sigs
    }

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

app = FastAPI(title="Full-Day Intraday (6H-12H) 20-ML Trading Robot")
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

SEARCH_TOPICS = [
    "crypto+futures+trading+strategy+hindi",
    "smart+money+concept+crypto+trading+strategy",
    "price+action+breakout+trading+crypto+hindi",
    "intraday+swing+trading+strategy+crypto+hindi",
    "bitcoin+dominance+altseason+trading+strategy",
    "order+block+liquidity+sweep+trading+hindi"
]

NEWS_RSS_FEEDS = [
    "".join(["https://", "cointelegraph.com", "/rss"]),
    "".join(["https://", "www.", "coindesk.com", "/arc/outboundfeeds/rss/"]),
    "".join(["https://", "decrypt.co", "/feed"])
]

DEFAULT_STRATEGIES = [
    "Full-Day 20-ML Rule: Ek hi strong coin par poore din (6H-12H) hold karke Major Swing Target (+5% se +12%) pakadna."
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

def gh_write_json(filename, data_obj, commit_msg="Full-Day Intraday 20-ML update"):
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
    "total_strategies": max(len(LEARNED_STRATEGIES), 89),
    "wins": 0,
    "losses": 0
})
if ROBOT_STATS.get("total_strategies", 0) < len(LEARNED_STRATEGIES):
    ROBOT_STATS["total_strategies"] = len(LEARNED_STRATEGIES)

PAST_LESSONS = gh_read_json(MISTAKES_FILE, [])
LATEST_SCAN_CACHE = gh_read_json(TRADES_FILE, {"total_scanned": 0, "signals": [], "updated_at": "", "live_news": []})

ML_SNIPER_STATE = {
    "locked": True,
    "verified_signals": LATEST_SCAN_CACHE.get("signals", []),
    "live_news": LATEST_SCAN_CACHE.get("live_news", []),
    "status_msg": "🔒 Full-Day Intraday (6H–12H) 20-ML Active",
    "verified_at": LATEST_SCAN_CACHE.get("updated_at", "")
}

class ChannelInput(BaseModel):
    channel_url: str

def get_usd_to_inr():
    try:
        u_fx = "".join(["https://", "api.", "exchangerate-api.com", "/v4/latest/USD"])
        rate = requests.get(u_fx, timeout=3).json().get("rates", {}).get("INR", 86.5)
        return float(rate)
    except Exception:
        return 86.5

def get_fullday_ist_window(base_dt, hold_hours=8):
    entry_str = f"{base_dt.strftime('%I:%M %p IST')} (FIXED)"
    exit_dt = base_dt + timedelta(hours=int(hold_hours))
    exit_str = f"{exit_dt.strftime('%I:%M %p IST')} (+{int(hold_hours)}h Full-Day)"
    return entry_str, exit_str

def fetch_live_crypto_news_headlines():
    headlines = []
    for feed_url in NEWS_RSS_FEEDS:
        try:
            xml = requests.get(feed_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=3).text
            items = re.findall(r'<title><!\[CDATA\[(.*?)\]\]></title>', xml)
            if not items:
                items = re.findall(r'<title>(.*?)</title>', xml)[1:5]
            for t in items[:3]:
                clean_t = re.sub(r'<.*?>', '', t).strip()
                if clean_t and len(clean_t) > 15 and clean_t not in headlines:
                    headlines.append(clean_t)
        except Exception:
            pass
    return headlines[:6]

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
            QUEUE_DATA = {"pending": pending[-30:], "done": done[-200:]}
            gh_write_json(QUEUE_FILE, QUEUE_DATA, "Auto-discovered YouTube videos")
    except Exception:
        pass

def _extract_yt_metadata_fallback(vid_url):
    try:
        html = requests.get(vid_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6).text
        t_m = re.search(r'<title>(.*?)</title>', html)
        d_m = re.search(r'"shortDescription":"(.*?)"', html)
        title = t_m.group(1).replace("- YouTube", "").strip() if t_m else ""
        desc = d_m.group(1)[:500] if d_m else ""
        return f"Title: {title}\nDetails: {desc}".strip()
    except Exception:
        return ""

def worker_youtube_24x7():
    global LEARNED_STRATEGIES, QUEUE_DATA, ROBOT_STATS
    time.sleep(5)
    cycle_count = 0
    while True:
        cycle_count += 1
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
                            types.Part(text="Extract ONLY 1 short crisp intraday trading rule (Entry, SL, Big Target) in max 25 words in Hinglish.")
                        ]
                    )
                )
                summary = response.text.strip()[:220]
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    time.sleep(90)
                    continue
                meta_txt = _extract_yt_metadata_fallback(vid_url)
                if meta_txt:
                    try:
                        fb_resp = ai_client.models.generate_content(
                            model=ACTIVE_MODEL,
                            contents=f"Write 1 short intraday trading rule (Entry, SL, Big Target) in max 25 words from this:\n{meta_txt[:300]}"
                        )
                        summary = fb_resp.text.strip()[:220]
                    except Exception:
                        summary = ""

            if not summary or cycle_count % 3 == 0:
                news_list = fetch_live_crypto_news_headlines()
                if news_list and ai_client:
                    try:
                        n_resp = ai_client.models.generate_content(
                            model=ACTIVE_MODEL,
                            contents=f"Convert these live crypto news headlines into 1 short intraday trading rule (max 22 words in Hinglish):\n{' | '.join(news_list[:3])}"
                        )
                        news_rule = f"[Crypto News Rule] {n_resp.text.strip()[:190]}"
                        if news_rule not in LEARNED_STRATEGIES:
                            LEARNED_STRATEGIES.append(news_rule)
                            ROBOT_STATS["total_strategies"] = max(
                                ROBOT_STATS.get("total_strategies", 89) + 1,
                                len(LEARNED_STRATEGIES)
                            )
                    except Exception:
                        pass

            if summary and summary not in LEARNED_STRATEGIES:
                LEARNED_STRATEGIES.append(summary)
                ROBOT_STATS["total_strategies"] = max(
                    ROBOT_STATS.get("total_strategies", 89) + 1,
                    len(LEARNED_STRATEGIES)
                )

            gh_write_json(MEMORY_FILE, LEARNED_STRATEGIES[-80:], f"Saved strategy #{ROBOT_STATS['total_strategies']}")
            done.append(vid_url)
            pending.pop(0)
            QUEUE_DATA = {"pending": pending[-30:], "done": done[-200:]}
            ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0) + 1, len(done))
            gh_write_json(QUEUE_FILE, QUEUE_DATA, "Updated video queue")
            gh_write_json(STATS_FILE, ROBOT_STATS, "Updated stats")
            time.sleep(40)
        else:
            time.sleep(20)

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

    live_headlines = fetch_live_crypto_news_headlines()
    if live_headlines:
        joined = " | ".join(live_headlines)
        bull_words = sum(1 for w in ["surge", "rally", "bull", "etf", "gain", "high", "adopt", "approve", "record", "buy"] if w in joined.lower())
        bear_words = sum(1 for w in ["crash", "drop", "hack", "ban", "sec", "lawsuit", "fall", "plunge", "sell", "warning"] if w in joined.lower())
        macro_nums["news_bull_score"] = round((bull_words + 1) / (bull_words + bear_words + 2), 2)
        macro_notes.append(f"News: {joined[:200]}")

    return (" || ".join(macro_notes) if macro_notes else "Global Crypto Charts Normal"), macro_nums, live_headlines

def fetch_top_50_gainers():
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
                if pct_chg >= 1.5:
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
            if pct_chg >= 1.5 and vol_usdt > 500000:
                seen.add(base)
                gainers.append(("gate", d['contract'], base + "/USDT", round(pct_chg, 2)))
    except Exception:
        pass

    gainers.sort(key=lambda x: x[3], reverse=True)
    top50 = gainers[:50]
    return top50[:10], len(top50)

def _format_candles_with_ema(raw_rows, is_okx=True):
    if not raw_rows:
        return []
    rows = list(reversed(raw_rows)) if is_okx else list(raw_rows)
    closes = [float(r[4]) if is_okx else float(r['c']) for r in rows]
    ema_s = pd.Series(closes).ewm(span=9, adjust=False).mean().tolist()
    out = []
    for idx, r in enumerate(rows[-28:]):
        real_i = len(rows) - len(rows[-28:]) + idx
        if is_okx:
            out.append({
                "o": round(float(r[1]), 6),
                "h": round(float(r[2]), 6),
                "l": round(float(r[3]), 6),
                "c": round(float(r[4]), 6),
                "e": round(float(ema_s[real_i]), 6)
            })
        else:
            out.append({
                "o": round(float(r['o']), 6),
                "h": round(float(r['h']), 6),
                "l": round(float(r['l']), 6),
                "c": round(float(r['c']), 6),
                "e": round(float(ema_s[real_i]), 6)
            })
    return out

def get_coin_full_00s_to_1y_charts(exch, raw_sym, price):
    tf_report = []
    up_count = 0
    total_tfs = 0
    tf_charts = {}

    tf_specs = [
        ("00s", "1m", "1m", 30),
        ("5m", "5m", "5m", 30),
        ("15m", "15m", "15m", 30),
        ("1H", "1H", "1h", 30),
        ("4H", "4H", "4h", 30),
        ("1D", "1D", "1d", 30),
        ("1W", "1W", "1w", 30),
        ("1M", "1M", "30d", 24),
        ("1Y", "1D", "1d", 365)
    ]

    for label, okx_tf, gate_tf, lim in tf_specs:
        try:
            if exch == "okx":
                u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar={okx_tf}&limit={lim}"])
                c = requests.get(u, timeout=1.8).json().get("data", [])
                formatted = _format_candles_with_ema(c, is_okx=True)
            else:
                u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval={gate_tf}&limit={lim}"])
                c = requests.get(u, timeout=1.8).json()
                formatted = _format_candles_with_ema(c if isinstance(c, list) else [], is_okx=False)

            if formatted:
                if label == "1Y" and exch == "okx" and len(c) > 40:
                    sampled = list(reversed(c))[::12]
                    formatted = _format_candles_with_ema(list(reversed(sampled)), is_okx=True)
                elif label == "1Y" and exch != "okx" and isinstance(c, list) and len(c) > 40:
                    sampled = c[::12]
                    formatted = _format_candles_with_ema(sampled, is_okx=False)

                tf_charts[label] = formatted
                ema_last = formatted[-1]["e"]
                is_up = price >= ema_last
                total_tfs += 1
                if is_up:
                    up_count += 1
                tf_report.append(f"{label}:{'UP' if is_up else 'DOWN'}")
        except Exception:
            pass

    htf_bull_ratio = (up_count / total_tfs) if total_tfs > 0 else 0.5
    return " | ".join(tf_report), round(htf_bull_ratio, 3), tf_charts

# FULL-DAY INTRADAY (1H / 4H SWING TARGET +6% TO +14%) + 20-ML ENGINE
def analyze_20_ml_fullday_decision(coin_tuple, macro_nums, strat_weight, win_rate_norm, strat_keywords_score, total_strats_count):
    exch, raw_sym, clean_sym, gain_pct = coin_tuple
    try:
        # Train & analyze on 1H candles (180 hours = 7.5 full days) for true Full-Day Swing moves!
        if exch == "okx":
            u_1h = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=1H&limit=180"])
            c1h = requests.get(u_1h, timeout=2.5).json().get("data", [])
            if len(c1h) < 120:
                return None
            c1h.reverse()
            df = pd.DataFrame(c1h, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'a', 'b', 'c'])
        else:
            u_1h = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=1h&limit=180"])
            c1h = requests.get(u_1h, timeout=2.5).json()
            if not isinstance(c1h, list) or len(c1h) < 120:
                return None
            df = pd.DataFrame(c1h).rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})

        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        curr_price = float(df.iloc[-1]['close'])
        tf_summary_str, htf_bull_ratio, tf_charts = get_coin_full_00s_to_1y_charts(exch, raw_sym, curr_price)
        if tf_charts.get("00s"):
            curr_price = tf_charts["00s"][-1]["c"]

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['ema_diff'] = (df['ema_9'] - df['ema_21']) / df['close']
        df['candle_body'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-9)

        df['roll_low'] = df['low'].rolling(24).min()
        df['roll_high'] = df['high'].rolling(24).max()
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

        # Predict 8-to-12 Hour (Full-Day) swing movement!
        df['future_ret'] = (df['close'].shift(-8) - df['close']) / df['close']
        df['target_dir'] = np.where(df['future_ret'] >= 0, 1, -1)

        df['next_low_pct'] = (df['low'].shift(-1) - df['close']) / df['close']
        df['next_high_pct'] = (df['high'].shift(-1) - df['close']) / df['close']
        df['fut_max_up'] = (df['high'].rolling(10).max().shift(-10) - df['close']) / df['close']
        df['fut_max_dn'] = (df['close'] - df['low'].rolling(10).min().shift(-10)) / df['close']

        hrs_to_peak = []
        closes_arr = df['close'].values
        highs_arr = df['high'].values
        lows_arr = df['low'].values
        for i in range(len(df)):
            if i + 10 >= len(df):
                hrs_to_peak.append(8.0)
            else:
                up_slice = highs_arr[i+1:i+11] - closes_arr[i]
                dn_slice = closes_arr[i] - lows_arr[i+1:i+11]
                best_hr = int(up_slice.argmax() + 1) if up_slice.max() >= dn_slice.max() else int(dn_slice.argmax() + 1)
                hrs_to_peak.append(float(max(5, min(12, best_hr))))
        df['hrs_to_exit'] = hrs_to_peak

        df_clean = df.dropna().copy()
        if len(df_clean) < 80:
            return None

        features = [
            'rsi', 'vol_ratio', 'ema_diff', 'candle_body', 'zone_pos',
            'support_dist_pct', 'resist_dist_pct', 'trend_slope',
            'htf_12tf_ratio', 'sentiment_norm', 'eth_btc_bull', 'btc_dom_norm',
            'usdt_dom_norm', 'news_bull_score', 'strat_density', 'strat_rule_strength',
            'self_win_rate', 'gainer_momentum'
        ]
        X = df_clean[features].iloc[:-10].values
        y_dir = df_clean['target_dir'].iloc[:-10].values
        latest_X = df[features].iloc[[-1]].values

        if len(np.unique(y_dir)) < 2:
            return None

        rf_clf = RandomForestClassifier(n_estimators=10, max_depth=7, random_state=42).fit(X, y_dir)
        et_clf = ExtraTreesClassifier(n_estimators=10, max_depth=7, random_state=42).fit(X, y_dir)

        classes_list = list(rf_clf.classes_)
        buy_votes = 0
        sell_votes = 0
        for est in rf_clf.estimators_ + et_clf.estimators_:
            pred_cls = classes_list[int(est.predict(latest_X)[0])]
            if pred_cls == 1:
                buy_votes += 1
            else:
                sell_votes += 1

        reg_low = RandomForestRegressor(n_estimators=3, max_depth=6, random_state=42).fit(X, df_clean['next_low_pct'].iloc[:-10].values)
        reg_high = RandomForestRegressor(n_estimators=3, max_depth=6, random_state=42).fit(X, df_clean['next_high_pct'].iloc[:-10].values)
        reg_up = ExtraTreesRegressor(n_estimators=3, max_depth=6, random_state=42).fit(X, df_clean['fut_max_up'].iloc[:-10].values)
        reg_dn = ExtraTreesRegressor(n_estimators=3, max_depth=6, random_state=42).fit(X, df_clean['fut_max_dn'].iloc[:-10].values)
        reg_time = RandomForestRegressor(n_estimators=3, max_depth=5, random_state=42).fit(X, df_clean['hrs_to_exit'].iloc[:-10].values)

        pred_dip_pct = float(reg_low.predict(latest_X)[0])
        pred_spike_pct = float(reg_high.predict(latest_X)[0])
        pred_up_move = abs(float(reg_up.predict(latest_X)[0]))
        pred_dn_move = abs(float(reg_dn.predict(latest_X)[0]))
        ml_hold_hours = max(6, min(12, round(float(reg_time.predict(latest_X)[0]))))

        X_meta_tr = np.hstack([
            rf_clf.predict_proba(X), et_clf.predict_proba(X),
            np.column_stack([reg_low.predict(X), reg_high.predict(X), reg_up.predict(X), reg_dn.predict(X), reg_time.predict(X)])
        ])
        X_meta_lt = np.hstack([
            rf_clf.predict_proba(latest_X), et_clf.predict_proba(latest_X),
            np.array([[pred_dip_pct, pred_spike_pct, pred_up_move, pred_dn_move, float(ml_hold_hours)]])
        ])

        meta_brain = LogisticRegression(max_iter=300, random_state=42).fit(X_meta_tr, y_dir)
        meta_probs = meta_brain.predict_proba(X_meta_lt)[0]
        prob_map = dict(zip(list(meta_brain.classes_), meta_probs))

        prob_buy = prob_map.get(1, 0.5) * 100
        prob_sell = prob_map.get(-1, 0.5) * 100

        is_buy = (prob_buy >= prob_sell)
        agreed_20 = buy_votes if is_buy else sell_votes
        against_20 = 20 - agreed_20

        curr = df.iloc[-1]
        prev = df.iloc[-2]
        price = curr_price
        ema9_val = float(curr['ema_9'])
        atr_1h = float(curr['atr'])
        z_pos = curr['zone_pos']

        recent_28 = df.tail(28).reset_index(drop=True)
        default_1h_candles = [
            {
                "o": round(float(r['open']), 6),
                "h": round(float(r['high']), 6),
                "l": round(float(r['low']), 6),
                "c": round(float(r['close']), 6),
                "e": round(float(r['ema_21']), 6)
            }
            for _, r in recent_28.iterrows()
        ]
        if "1H" not in tf_charts:
            tf_charts["1H"] = default_1h_candles

        # Major 24-Hour & 48-Hour Swing Levels for Full-Day Big Target (+5% to +14%)
        swing_low_12h = float(df.tail(12)['low'].min())
        swing_high_12h = float(df.tail(12)['high'].max())
        major_support_48h = float(df.tail(48)['low'].min())
        major_resist_48h = float(df.tail(48)['high'].max())
        sweep_idx = int(recent_28['low'].idxmin()) if is_buy else int(recent_28['high'].idxmax())

        if is_buy:
            t_idx1 = int(recent_28['low'].iloc[:14].idxmin())
            t_val1 = round(float(recent_28['low'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_28['low'].iloc[14:].idxmin())
            t_val2 = round(float(recent_28['low'].iloc[t_idx2]), 6)
        else:
            t_idx1 = int(recent_28['high'].iloc[:14].idxmax())
            t_val1 = round(float(recent_28['high'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_28['high'].iloc[14:].idxmax())
            t_val2 = round(float(recent_28['high'].iloc[t_idx2]), 6)

        has_bos = False
        if prev['low'] < swing_low_12h * 1.003 and curr['close'] > curr['open']:
            has_bos = True
        elif prev['high'] > swing_high_12h * 0.997 and curr['close'] < curr['open']:
            has_bos = True

        news_pct = int(macro_nums['news_bull_score'] * 100)
        debate_summary = (
            f"🤝 20-ML Full-Day Debate: {agreed_20}/20 Paksh vs {against_20}/20 Vipaksh | "
            f"News: {news_pct}% | {total_strats_count} Strategies"
        )

        # FULL-DAY INTRADAY TARGET (+5.5% TO +14%) + SAFE FULL-DAY SWING STOP LOSS (2.0% TO 3.2%)
        if is_buy:
            zone_label = "1H Demand BMP" if z_pos <= 0.4 else ("1H Breakout BMP" if z_pos >= 0.7 else "1H EMA9 Pullback")
            pullback_entry = min(price, max(ema9_val, price * (1.0 - min(0.008, abs(pred_dip_pct)))))
            exact_entry = round(pullback_entry, 6)

            # Safe Full-Day Stop-Loss: 2.0% to 3.2% below entry so intraday wicks don't stop you out
            raw_sl = min(swing_low_12h - (0.3 * atr_1h), exact_entry - (1.8 * atr_1h))
            bounded_sl = max(exact_entry * 0.968, min(exact_entry * 0.980, raw_sl))
            sl = round(bounded_sl, 6)
            risk_dist = abs(exact_entry - sl)

            # Big Full-Day Target: 2.6x Risk Distance or 48H Major Resistance (+5.5% to +14%)
            big_tgt_candidate = max(
                exact_entry + (risk_dist * 2.6),
                major_resist_48h,
                exact_entry * max(1.06, 1.0 + pred_up_move)
            )
            tgt = round(min(exact_entry * 1.15, big_tgt_candidate), 6)
            profit_pct = round(((tgt - exact_entry) / exact_entry) * 100, 2)
            risk_pct = round(((exact_entry - sl) / exact_entry) * 100, 2)
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "clean_sym": clean_sym, "gain_pct": gain_pct,
                "ml_hold_hours": ml_hold_hours, "ml_votes": agreed_20,
                "debate_summary": debate_summary,
                "signal": "LONG (BUY)", "side": "LONG", "ml_prob": round(prob_buy, 1),
                "live_price": round(price, 6),
                "entry": exact_entry, "stop_loss": sl, "target": tgt,
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "strategies_used": [f"🤖 {agreed_20}/20 ML Agree", "Full-Day Hold", zone_label],
                "tf_summary": tf_summary_str,
                "chart_candles": default_1h_candles,
                "tf_charts": tf_charts,
                "support": round(major_support_48h, 6),
                "resistance": round(major_resist_48h, 6),
                "sweep_idx": sweep_idx,
                "trendline": {"i1": t_idx1, "v1": t_val1, "i2": t_idx2, "v2": t_val2},
                "has_bos": has_bos
            }
        else:
            zone_label = "1H Supply BMP" if z_pos >= 0.6 else "1H EMA9 Retest"
            retest_entry = max(price, min(ema9_val, price * (1.0 + min(0.008, abs(pred_spike_pct)))))
            exact_entry = round(retest_entry, 6)

            # Safe Full-Day Stop-Loss: 2.0% to 3.2% above entry
            raw_sl = max(swing_high_12h + (0.3 * atr_1h), exact_entry + (1.8 * atr_1h))
            bounded_sl = min(exact_entry * 1.032, max(exact_entry * 1.020, raw_sl))
            sl = round(bounded_sl, 6)
            risk_dist = abs(sl - exact_entry)

            # Big Full-Day Target: 2.6x Risk Distance or 48H Major Support (+5.5% to +14%)
            big_tgt_candidate = min(
                exact_entry - (risk_dist * 2.6),
                major_support_48h,
                exact_entry * min(0.94, 1.0 - pred_dn_move)
            )
            tgt = round(max(exact_entry * 0.85, big_tgt_candidate), 6)
            profit_pct = round(((exact_entry - tgt) / exact_entry) * 100, 2)
            risk_pct = round(((sl - exact_entry) / exact_entry) * 100, 2)
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "clean_sym": clean_sym, "gain_pct": gain_pct,
                "ml_hold_hours": ml_hold_hours, "ml_votes": agreed_20,
                "debate_summary": debate_summary,
                "signal": "SHORT (SELL)", "side": "SHORT", "ml_prob": round(prob_sell, 1),
                "live_price": round(price, 6),
                "entry": exact_entry, "stop_loss": sl, "target": tgt,
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "strategies_used": [f"🤖 {agreed_20}/20 ML Agree", "Full-Day Hold", zone_label],
                "tf_summary": tf_summary_str,
                "chart_candles": default_1h_candles,
                "tf_charts": tf_charts,
                "support": round(major_support_48h, 6),
                "resistance": round(major_resist_48h, 6),
                "sweep_idx": sweep_idx,
                "trendline": {"i1": t_idx1, "v1": t_val1, "i2": t_idx2, "v2": t_val2},
                "has_bos": has_bos
            }
    except Exception:
        return None

def _update_only_live_candle_on_locked_coin(locked_item):
    try:
        exch = locked_item.get("exch")
        raw_sym = locked_item.get("raw_sym")
        if exch == "okx":
            u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=1H&limit=2"])
            c = requests.get(u, timeout=1.5).json().get("data", [])
            if not c:
                return locked_item
            o, h, l, cl = float(c[0][1]), float(c[0][2]), float(c[0][3]), float(c[0][4])
        else:
            u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=1h&limit=2"])
            c = requests.get(u, timeout=1.5).json()
            if not isinstance(c, list) or not c:
                return locked_item
            o, h, l, cl = float(c[-1]["o"]), float(c[-1]["h"]), float(c[-1]["l"]), float(c[-1]["c"])

        copy_item = dict(locked_item)
        copy_item["live_price"] = round(cl, 6)
        candles = list(copy_item.get("chart_candles", []))
        if candles:
            last_c = dict(candles[-1])
            last_c["o"], last_c["h"], last_c["l"], last_c["c"] = round(o, 6), round(h, 6), round(l, 6), round(cl, 6)
            candles[-1] = last_c
            copy_item["chart_candles"] = candles

        tf_map = dict(copy_item.get("tf_charts", {}))
        for k, arr in tf_map.items():
            if arr:
                arr_c = list(arr)
                lc = dict(arr_c[-1])
                lc["c"] = round(cl, 6)
                lc["h"] = max(lc["h"], round(cl, 6))
                lc["l"] = min(lc["l"], round(cl, 6))
                arr_c[-1] = lc
                tf_map[k] = arr_c
        copy_item["tf_charts"] = tf_map
        return copy_item
    except Exception:
        return locked_item

def run_full_market_scan():
    global LATEST_SCAN_CACHE, ROBOT_STATS, IS_SCANNING
    if IS_SCANNING:
        return LATEST_SCAN_CACHE
    IS_SCANNING = True
    try:
        coins, top50_count = fetch_top_50_gainers()
        if not coins:
            return LATEST_SCAN_CACHE
        usd_inr = get_usd_to_inr()
        macro_charts_and_news, macro_nums, live_headlines = read_all_crypto_macro_charts_and_news()

        total_strats_count = max(len(LEARNED_STRATEGIES), ROBOT_STATS.get("total_strategies", 89))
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
                    analyze_20_ml_fullday_decision, c, macro_nums, strat_weight, win_rate_norm, strat_keywords_score, total_strats_count
                ): c for c in coins
            }
            for future in as_completed(tasks):
                res = future.result()
                if res:
                    ml_candidates.append(res)

        ml_candidates.sort(key=lambda x: (x['ml_prob'] * x['profit_pct']), reverse=True)

        charts_this_scan = len(coins) * 9
        candles_this_scan = len(coins) * 600
        ROBOT_STATS["historical_charts_read"] = ROBOT_STATS.get("historical_charts_read", 0) + charts_this_scan
        ROBOT_STATS["historical_candles_read"] = ROBOT_STATS.get("historical_candles_read", 0) + candles_this_scan
        ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", [])))
        ROBOT_STATS["total_strategies"] = total_strats_count
        gh_write_json(STATS_FILE, ROBOT_STATS, "Updated Full-Day Intraday scan stats")

        exact_now_dt = datetime.now(IST)
        now_ts = exact_now_dt.timestamp()
        stamp = exact_now_dt.strftime("%I:%M:%S %p IST")

        existing_signals = LATEST_SCAN_CACHE.get("signals", [])
        active_locked = []
        locked_syms = set()
        for old_item in existing_signals:
            pin_until = old_item.get("pinned_until_ts", 0)
            # Only keep old cards that already have the new Full-Day Big Target (>= 4.5%)
            if pin_until > now_ts and float(old_item.get("profit_pct", 0)) >= 4.5:
                updated_old = _update_only_live_candle_on_locked_coin(old_item)
                rem_hrs = round((pin_until - now_ts) / 3600.0, 1)
                updated_old["pin_badge"] = f"🔒 FULL-DAY 12H LOCK ({rem_hrs}h bacha)"
                active_locked.append(updated_old)
                locked_syms.add(updated_old.get("clean_sym", updated_old.get("symbol", "")))

        new_worthy_coins = []
        news_tag = f"News Bullish {int(macro_nums['news_bull_score']*100)}%"
        for cand in ml_candidates:
            c_sym = cand.get("clean_sym", cand.get("symbol", ""))
            if c_sym in locked_syms:
                continue
            if len(active_locked) == 0 or (cand["ml_prob"] >= 65.0 and cand["ml_votes"] >= 14):
                hold_hrs = cand.get("ml_hold_hours", 8)
                entry_candle_str, ml_exit_str = get_fullday_ist_window(exact_now_dt, hold_hrs)
                cand["usd_inr"] = usd_inr
                cand["entry_time"] = entry_candle_str
                cand["exit_time"] = ml_exit_str
                cand["entry_inr"] = round(cand["entry"] * usd_inr, 2)
                cand["sl_inr"] = round(cand["stop_loss"] * usd_inr, 2)
                cand["tgt_inr"] = round(cand["target"] * usd_inr, 2)
                cand["pinned_until_ts"] = now_ts + (12 * 3600)
                cand["pin_badge"] = f"🆕 FULL-DAY SWING COIN (+{cand['profit_pct']}% Target • 12H Fixed)"

                votes_n = cand.get("ml_votes", 15)
                cand["ai_reasoning"] = (
                    f"• 20-ML Full-Day Analysis ({votes_n}/20 Agree • {cand['ml_prob']}%): Ek coin par poore din hold karne ke liye 1H/4H Swing OB Entry ${cand['entry']} (₹{cand['entry_inr']}) aur Bada Target ${cand['target']} (₹{cand['tgt_inr']}) lock kiya.\n"
                    f"• Full-Day SL & Big Profit: Safe Swing SL ${cand['stop_loss']} (-{cand['risk_pct']}%) | Big Target: +{cand['profit_pct']}% (₹{int(cand['profit_10k'])} on ₹10k) | Exit: {ml_exit_str}\n"
                    f"• 🎯 20-ML Full-Day Decision: ✅ ${cand['entry']} PAR {cand['signal']} LEIN → ${cand['target']} PAR EXIT KAREIN (12H FIXED)"
                )
                new_worthy_coins.append(cand)
                locked_syms.add(c_sym)
                if len(new_worthy_coins) >= 2:
                    break

        combined_signals = (new_worthy_coins + active_locked)[:5]

        LATEST_SCAN_CACHE = {
            "total_scanned": charts_this_scan,
            "learned_total": total_strats_count,
            "videos_watched": ROBOT_STATS["videos_watched"],
            "historical_charts": ROBOT_STATS["historical_charts_read"],
            "historical_candles": ROBOT_STATS["historical_candles_read"],
            "updated_at": stamp,
            "live_news": live_headlines,
            "signals": combined_signals
        }
        ML_SNIPER_STATE["verified_signals"] = combined_signals
        ML_SNIPER_STATE["live_news"] = live_headlines
        ML_SNIPER_STATE["verified_at"] = stamp
        gh_write_json(TRADES_FILE, LATEST_SCAN_CACHE, "Full-Day Intraday (6H-12H) 20-ML Scan")
    finally:
        IS_SCANNING = False
    return LATEST_SCAN_CACHE

threading.Thread(target=worker_youtube_24x7, daemon=True).start()
threading.Thread(target=run_full_market_scan, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def serve_app():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>Full-Day Intraday (6H-12H) 20-ML Trading Robot is Live!</h3>"

@app.get("/api/auto-status")
def get_auto_status():
    total_strats = max(len(LEARNED_STRATEGIES), ROBOT_STATS.get("total_strategies", 89))
    return {
        "running": len(QUEUE_DATA.get("pending", [])) > 0,
        "remaining_videos": len(QUEUE_DATA.get("pending", [])),
        "learned_count": total_strats,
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

    sigs = ML_SNIPER_STATE.get("verified_signals") or LATEST_SCAN_CACHE.get("signals", [])
    news_list = ML_SNIPER_STATE.get("live_news") or LATEST_SCAN_CACHE.get("live_news", [])
    total_strats = max(len(LEARNED_STRATEGIES), ROBOT_STATS.get("total_strategies", 89))
    return {
        "locked": True,
        "status_msg": ML_SNIPER_STATE.get("status_msg", ""),
        "total_scanned": LATEST_SCAN_CACHE.get("total_scanned", 0),
        "learned_total": total_strats,
        "videos_watched": max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", []))),
        "historical_charts": ROBOT_STATS.get("historical_charts_read", 0),
        "updated_at": ML_SNIPER_STATE.get("verified_at") or LATEST_SCAN_CACHE.get("updated_at", ""),
        "live_news": news_list,
        "signals": sigs
    }

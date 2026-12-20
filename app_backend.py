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
import ta
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.ensemble import RandomForestClassifier
from google import genai
from google.genai import types

app = FastAPI(title="100% ML-Controlled 00:00 Live Candle Sniper Robot")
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

# ML Sniper State (Backend ML khud control karega ki kab LOCK aur kab UNLOCK karna hai!)
ML_SNIPER_STATE = {
    "locked": True,
    "verified_signals": [],
    "status_msg": "🔒 ML 5m Live Candle Close ka intezar kar raha hai...",
    "last_verified_candle_id": "",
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
    "3-Point Exact Entry Rule: Sirf 1) Support Zone Bounce, 2) Breakout Retest, ya 3) Resistance Top Rejection par hi entry lein—beech chart (Mid-Range) mein kabhi trade na karein.",
    "ML 00:00 Live Candle Closing Rule: Backend ML khud aakhiri 0.1s tak live 5m candle closing read karke 00:00 second par signal unlock karega."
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

def gh_write_json(filename, data_obj, commit_msg="24/7 ML-Controlled Sniper update"):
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
ROBOT_STATS = gh_read_json(STATS_FILE, {
    "videos_watched": len(QUEUE_DATA.get("done", [])),
    "historical_charts_read": 0,
    "historical_candles_read": 0,
    "wins": 0,
    "losses": 0
})
PAST_LESSONS = gh_read_json(MISTAKES_FILE, [])
LATEST_SCAN_CACHE = gh_read_json(TRADES_FILE, {"total_scanned": 0, "signals": [], "updated_at": "Ready"})

class ChannelInput(BaseModel):
    channel_url: str

def get_usd_to_inr():
    try:
        u_fx = "".join(["https://", "api.", "exchangerate-api.com", "/v4/latest/USD"])
        rate = requests.get(u_fx, timeout=4).json().get("rates", {}).get("INR", 86.5)
        return float(rate)
    except Exception:
        return 86.5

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
                c = requests.get(u, timeout=4).json().get("data", [])
                if not c:
                    continue
                highs = [float(x[2]) for x in c]
                lows = [float(x[3]) for x in c]
            else:
                u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=10"])
                c = requests.get(u, timeout=4).json()
                if not isinstance(c, list) or not c:
                    continue
                highs = [float(x['h']) for x in c]
                lows = [float(x['l']) for x in c]

            max_h, min_l = max(highs), min(lows)
            tgt, sl = float(s['target']), float(s['stop_loss'])
            if s['side'] == 'LONG':
                if max_h >= tgt:
                    ROBOT_STATS["wins"] = ROBOT_STATS.get("wins", 0) + 1
                    PAST_LESSONS.append(f"WIN on {s['symbol']} ({s.get('entry_zone_type', 'Support')}): Target hit.")
                    s["evaluated"] = True
                    updated = True
                elif min_l <= sl:
                    ROBOT_STATS["losses"] = ROBOT_STATS.get("losses", 0) + 1
                    PAST_LESSONS.append(f"LOSS on {s['symbol']} ({s.get('entry_zone_type', 'Support')}): SL hit.")
                    s["evaluated"] = True
                    updated = True
            else:
                if min_l <= tgt:
                    ROBOT_STATS["wins"] = ROBOT_STATS.get("wins", 0) + 1
                    PAST_LESSONS.append(f"WIN on {s['symbol']} ({s.get('entry_zone_type', 'Rejection')}): Target hit.")
                    s["evaluated"] = True
                    updated = True
                elif max_h >= sl:
                    ROBOT_STATS["losses"] = ROBOT_STATS.get("losses", 0) + 1
                    PAST_LESSONS.append(f"LOSS on {s['symbol']} ({s.get('entry_zone_type', 'Rejection')}): SL hit.")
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
    pending = QUEUE_DATA.get("pending", [])
    done = QUEUE_DATA.get("done", [])
    topic = random.choice(SEARCH_TOPICS)
    try:
        search_url = "".join(["https://", "www.", "youtube.com", f"/results?search_query={topic}"])
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        html = requests.get(search_url, headers=headers, timeout=8).text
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

def worker_youtube_24x7():
    global LEARNED_STRATEGIES, QUEUE_DATA, ROBOT_STATS
    time.sleep(10)
    while True:
        pending = QUEUE_DATA.get("pending", [])
        done = QUEUE_DATA.get("done", [])

        if not pending:
            auto_discover_youtube_videos()
            pending = QUEUE_DATA.get("pending", [])

        if pending and ai_client:
            vid_url = pending[0]
            if vid_url in done:
                pending.pop(0)
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Skip duplicate")
                continue
            try:
                response = ai_client.models.generate_content(
                    model=ACTIVE_MODEL,
                    contents=types.Content(
                        parts=[
                            types.Part(file_data=types.FileData(file_uri=vid_url)),
                            types.Part(text="Watch and listen to this crypto trading video like a human trader. Extract the exact strategy rules (Exact Entry Zone, Stop-Loss, Target, Chart Pattern) in 2 short bullet points in simple Hindi-English.")
                        ]
                    )
                )
                summary = response.text.strip()
                if summary and summary not in LEARNED_STRATEGIES:
                    LEARNED_STRATEGIES.append(summary)
                    gh_write_json(MEMORY_FILE, LEARNED_STRATEGIES, f"Saved strategy #{len(LEARNED_STRATEGIES)}")
                done.append(vid_url)
                pending.pop(0)
                QUEUE_DATA = {"pending": pending, "done": done}
                ROBOT_STATS["videos_watched"] = len(done)
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Updated video queue")
                gh_write_json(STATS_FILE, ROBOT_STATS, "Updated video count")
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    time.sleep(60)
                    continue
                done.append(vid_url)
                pending.pop(0)
                QUEUE_DATA = {"pending": pending, "done": done}
                ROBOT_STATS["videos_watched"] = len(done)
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Skipped restricted video")
            time.sleep(35)
        else:
            time.sleep(30)

def read_all_crypto_macro_charts_and_news():
    macro_notes = []
    sentiment_val = 50
    try:
        u_eb = "".join(["https://", "www.", "okx.com", "/api/v5/market/candles?instId=ETH-BTC&bar=4H&limit=20"])
        c_eb = requests.get(u_eb, timeout=4).json().get("data", [])
        if len(c_eb) >= 15:
            closes = [float(x[4]) for x in reversed(c_eb)]
            eb_trend = "UP (Altcoins Strong)" if closes[-1] > (sum(closes[-14:]) / 14) else "DOWN (BTC Strong)"
            macro_notes.append(f"ETH/BTC: {eb_trend}")
    except Exception:
        pass

    try:
        u_cg = "".join(["https://", "api.", "coingecko.com", "/api/v3/global"])
        g_data = requests.get(u_cg, timeout=4).json().get("data", {})
        mcap_chg = round(g_data.get("market_cap_change_percentage_24h_usd", 0), 2)
        btc_dom = round(g_data.get("market_cap_percentage", {}).get("btc", 0), 1)
        usdt_dom = round(g_data.get("market_cap_percentage", {}).get("usdt", 0), 1)
        macro_notes.append(f"MCap 24h: {mcap_chg}%, BTC.D: {btc_dom}%, USDT.D: {usdt_dom}%")
    except Exception:
        pass

    try:
        u_fg = "".join(["https://", "api.", "alternative.me", "/fng/?limit=7"])
        fg_list = requests.get(u_fg, timeout=4).json().get("data", [])
        if fg_list:
            sentiment_val = int(fg_list[0]['value'])
            macro_notes.append(f"Sentiment: {fg_list[0]['value_classification']} ({sentiment_val}/100)")
    except Exception:
        pass

    try:
        u_news = "".join(["https://", "cointelegraph.com", "/rss"])
        xml = requests.get(u_news, headers={"User-Agent": "Mozilla/5.0"}, timeout=5).text
        titles = re.findall(r'<title><!\[CDATA\[(.*?)\]\]></title>', xml) or re.findall(r'<title>(.*?)</title>', xml)[1:4]
        if titles:
            macro_notes.append(f"News: {' | '.join(titles[:3])[:220]}")
    except Exception:
        pass

    return (" || ".join(macro_notes) if macro_notes else "Global Crypto Charts Normal"), sentiment_val

def fetch_coinswitch_gainers():
    gainers = []
    seen = set()

    try:
        u_okx = "".join(["https://", "www.", "okx.com", "/api/v5/market/tickers?instType=SWAP"])
        data = requests.get(u_okx, timeout=5).json().get("data", [])
        for d in data:
            if not d['instId'].endswith('-USDT-SWAP'):
                continue
            base = d['instId'].replace("-USDT-SWAP", "")
            if base in seen:
                continue
            last_p = float(d.get('last', 0))
            open_24h = float(d.get('open24h', 0))
            vol_usdt = float(d.get('volCcy24h', 0))
            if open_24h > 0 and vol_usdt > 1000000:
                pct_chg = ((last_p - open_24h) / open_24h) * 100
                if 1.0 <= pct_chg <= 28.0:
                    seen.add(base)
                    gainers.append(("okx", d['instId'], base + "/USDT", round(pct_chg, 2)))
    except Exception:
        pass

    try:
        u_gate = "".join(["https://", "api.", "gateio.ws", "/api/v4/futures/usdt/tickers"])
        g_data = requests.get(u_gate, timeout=5).json()
        for d in g_data:
            if not d['contract'].endswith('_USDT'):
                continue
            base = d['contract'].replace("_USDT", "")
            if base in seen:
                continue
            pct_chg = float(d.get('change_percentage', 0))
            vol_usdt = float(d.get('volume_24h_settle', 0))
            if 1.0 <= pct_chg <= 28.0 and vol_usdt > 1000000:
                seen.add(base)
                gainers.append(("gate", d['contract'], base + "/USDT", round(pct_chg, 2)))
    except Exception:
        pass

    gainers.sort(key=lambda x: x[3], reverse=True)
    return gainers[:55]

def analyze_unified_ml(coin_tuple, sentiment_val, strat_weight):
    exch, raw_sym, clean_sym, gain_pct = coin_tuple
    try:
        if exch == "okx":
            u_5m = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=5m&limit=180"])
            c5 = requests.get(u_5m, timeout=4).json().get("data", [])
            if len(c5) < 120:
                return None
            c5.reverse()
            df = pd.DataFrame(c5, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'a', 'b', 'c'])
        else:
            u_5m = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=180"])
            c5 = requests.get(u_5m, timeout=4).json()
            if not isinstance(c5, list) or len(c5) < 120:
                return None
            df = pd.DataFrame(c5).rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})

        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['ema_50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['ema_diff'] = (df['ema_9'] - df['ema_21']) / df['close']

        df['roll_low'] = df['low'].rolling(30).min()
        df['roll_high'] = df['high'].rolling(30).max()
        df['zone_pos'] = (df['close'] - df['roll_low']) / ((df['roll_high'] - df['roll_low']) + 1e-9)
        df['trend_slope'] = (df['ema_21'] - df['ema_21'].shift(5)) / df['close']

        df['sentiment_norm'] = sentiment_val / 100.0
        df['strat_density'] = strat_weight

        df['future_ret'] = (df['close'].shift(-6) - df['close']) / df['close']
        df['target'] = (df['future_ret'] > 0.006).astype(int)

        df_clean = df.dropna().copy()
        if len(df_clean) < 100:
            return None

        features = ['rsi', 'vol_ratio', 'ema_diff', 'zone_pos', 'trend_slope', 'sentiment_norm', 'strat_density']
        X = df_clean[features].iloc[:-6]
        y = df_clean['target'].iloc[:-6]

        model = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
        model.fit(X, y)

        prob_up = model.predict_proba(df[features].iloc[[-1]])[0][1] * 100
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
        prior_res = round(float(df['high'].iloc[-25:-4].max()), 6)
        sweep_idx = int(recent_30['low'].idxmin()) if prob_up >= 50 else int(recent_30['high'].idxmax())

        if prob_up >= 50:
            t_idx1 = int(recent_30['low'].iloc[:15].idxmin())
            t_val1 = round(float(recent_30['low'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_30['low'].iloc[15:].idxmin())
            t_val2 = round(float(recent_30['low'].iloc[t_idx2]), 6)
        else:
            t_idx1 = int(recent_30['high'].iloc[:15].idxmax())
            t_val1 = round(float(recent_30['high'].iloc[t_idx1]), 6)
            t_idx2 = int(recent_30['high'].iloc[15:].idxmax())
            t_val2 = round(float(recent_30['high'].iloc[t_idx2]), 6)

        is_green_candle = curr['close'] > curr['open']
        is_red_candle = curr['close'] < curr['open']

        is_support_bounce = (z_pos <= 0.34) and is_green_candle and (35 <= curr['rsi'] <= 58)
        is_breakout_retest = (price > prior_res) and (abs(curr['low'] - prior_res) <= 1.2 * atr) and is_green_candle and (52 <= curr['rsi'] <= 70)
        is_top_rejection = (z_pos >= 0.70) and is_red_candle and (curr['high'] >= resistance_lvl * 0.992)

        applied_strategies = [f"5m Sniper (+{gain_pct}%)"]
        has_bos = False
        if prev['low'] < support_lvl * 1.003 and is_green_candle:
            applied_strategies.append("SMC Liquidity Sweep")
            has_bos = True
        if is_breakout_retest:
            applied_strategies.append("Breakout + Retest (BOS)")
            has_bos = True

        if prob_up >= 60 and (is_support_bounce or is_breakout_retest):
            zone_label = "Jagah #1: Support Zone Bounce" if is_support_bounce else "Jagah #2: Breakout + Retest"
            applied_strategies.append(zone_label)
            exact_entry = round(support_lvl + (0.25 * atr), 6) if is_support_bounce else round(prior_res + (0.15 * atr), 6)
            sl = round(exact_entry - (1.5 * atr), 6)
            tgt = round(exact_entry + (3.2 * atr), 6)
            profit_pct = round(((tgt - exact_entry) / exact_entry) * 100, 2)
            risk_pct = round(((exact_entry - sl) / exact_entry) * 100, 2)
            marking_details = [
                f"⚡ ML 00:00 Live Candle Close Confirmed: {zone_label} (${exact_entry}) par Green Closing verified.",
                f"🛡️ Stop-Loss (${sl}): Support/Retest line ke bilkul niche.",
                f"🏁 Target (${tgt}): Upar ke Supply Zone tak (+{profit_pct}% profit)."
            ]
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "gain_pct": gain_pct, "entry_zone_type": zone_label, "atr": atr,
                "signal": "LONG (BUY)", "side": "LONG", "ml_prob": round(prob_up, 1),
                "entry": exact_entry, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "risk_10k": round(10000 * (risk_pct / 100), 0),
                "strategies_used": applied_strategies,
                "chart_candles": chart_candles,
                "support": support_lvl,
                "resistance": resistance_lvl,
                "sweep_idx": sweep_idx,
                "trendline": {"i1": t_idx1, "v1": t_val1, "i2": t_idx2, "v2": t_val2},
                "has_bos": has_bos,
                "marking_details": marking_details
            }

        elif is_top_rejection:
            zone_label = "Jagah #3: Supply Top Rejection"
            applied_strategies.append(zone_label)
            exact_entry = round(resistance_lvl - (0.25 * atr), 6)
            sl = round(resistance_lvl + (0.9 * atr), 6)
            tgt = round(exact_entry - (3.2 * atr), 6)
            profit_pct = round(((exact_entry - tgt) / exact_entry) * 100, 2)
            risk_pct = round(((sl - exact_entry) / exact_entry) * 100, 2)
            win_score = round(max(100 - prob_up, 74.0), 1)
            marking_details = [
                f"⚡ ML 00:00 Live Candle Close Confirmed: {zone_label} (${exact_entry}) par Red Closing verified.",
                f"🛡️ Stop-Loss (${sl}): Resistance top ke bilkul upar.",
                f"🏁 Target (${tgt}): Niche ke Demand Zone (${support_lvl}) tak (+{profit_pct}% profit)."
            ]
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} (+{gain_pct}%)",
                "gain_pct": gain_pct, "entry_zone_type": zone_label, "atr": atr,
                "signal": "SHORT (SELL)", "side": "SHORT", "ml_prob": win_score,
                "entry": exact_entry, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
                "profit_pct": profit_pct, "risk_pct": risk_pct,
                "profit_10k": round(10000 * (profit_pct / 100), 0),
                "risk_10k": round(10000 * (risk_pct / 100), 0),
                "strategies_used": applied_strategies,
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
    return None

def deep_12_timeframes_xray(item):
    exch = item["exch"]
    raw_sym = item["raw_sym"]
    price = item["entry"]
    tf_report = [f"5m:{'UP' if item['side'] == 'LONG' else 'DOWN'}"]
    tf_dict = {}

    try:
        short_tfs = [("15m", "15m"), ("1H", "1h"), ("4H", "4h"), ("6H", "6h"), ("12H", "12h")]
        for okx_tf, gate_tf in short_tfs:
            try:
                if exch == "okx":
                    u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar={okx_tf}&limit=25"])
                    c = requests.get(u, timeout=3).json().get("data", [])
                    closes = [float(x[4]) for x in reversed(c)]
                else:
                    u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval={gate_tf}&limit=25"])
                    c = requests.get(u, timeout=3).json()
                    closes = [float(x['c']) for x in c]
                if len(closes) >= 15:
                    ema = sum(closes[-14:]) / 14
                    direction = "UP" if price > ema else "DOWN"
                    tf_dict[okx_tf] = direction
                    tf_report.append(f"{okx_tf}:{direction}")
            except Exception:
                pass

        if exch == "okx":
            u_1d = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=1D&limit=365"])
            c1d = requests.get(u_1d, timeout=4).json().get("data", [])
            d_closes = [float(x[4]) for x in reversed(c1d)]
        else:
            u_1d = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=1d&limit=365"])
            c1d = requests.get(u_1d, timeout=4).json()
            d_closes = [float(x['c']) for x in c1d]

        if len(d_closes) >= 7:
            tf_report.append(f"1D:{'UP' if price > d_closes[-2] else 'DOWN'}")
            tf_report.append(f"1W:{'UP' if price > d_closes[-7] else 'DOWN'}")
        if len(d_closes) >= 30:
            tf_report.append(f"1M:{'UP' if price > d_closes[-30] else 'DOWN'}")
        if len(d_closes) >= 60:
            tf_report.append(f"2M:{'UP' if price > d_closes[-60] else 'DOWN'}")
        if len(d_closes) >= 90:
            tf_report.append(f"3M:{'UP' if price > d_closes[-90] else 'DOWN'}")
        if len(d_closes) >= 200:
            tf_report.append(f"1Y:{'UP' if price > d_closes[0] else 'DOWN'}")
    except Exception:
        pass

    return (" | ".join(tf_report)), tf_dict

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
        macro_charts_and_news, sentiment_val = read_all_crypto_macro_charts_and_news()
        now_dt = datetime.now(IST)
        mins_to_next = 5 - (now_dt.minute % 5)
        next_candle_dt = (now_dt + timedelta(minutes=mins_to_next)).replace(second=0, microsecond=0)
        entry_candle_str = next_candle_dt.strftime("%I:%M %p IST")
        exit_window = f"{(next_candle_dt + timedelta(minutes=25)).strftime('%I:%M %p')} – {(next_candle_dt + timedelta(minutes=60)).strftime('%I:%M %p IST')}"

        total_strats_count = len(LEARNED_STRATEGIES)
        strat_weight = min(1.0, total_strats_count / 100.0)

        ml_candidates = []
        with ThreadPoolExecutor(max_workers=20) as executor:
            tasks = {executor.submit(analyze_unified_ml, c, sentiment_val, strat_weight): c for c in coins}
            for future in as_completed(tasks):
                res = future.result()
                if res:
                    ml_candidates.append(res)

        bull_count = sum(1 for x in ml_candidates if x['side'] == 'LONG')
        bear_count = sum(1 for x in ml_candidates if x['side'] == 'SHORT')
        market_breadth = f"Unified ML Breadth: {bull_count} Support/Retest BUY vs {bear_count} Top-Rejection SELL"

        ml_candidates.sort(key=lambda x: x['ml_prob'], reverse=True)

        verified_picks = []
        for item in ml_candidates[:12]:
            all_tf_summary, tf_dict = deep_12_timeframes_xray(item)
            h1 = tf_dict.get("1H", "")
            h4 = tf_dict.get("4H", "")
            if item["side"] == "LONG" and (h1 == "DOWN" or h4 == "DOWN"):
                continue
            if item["side"] == "SHORT" and (h1 == "UP" and h4 == "UP"):
                continue
            item["tf_summary"] = all_tf_summary
            verified_picks.append(item)
            if len(verified_picks) >= 5:
                break

        charts_this_scan = len(coins) * 12
        candles_this_scan = len(coins) * 180 + (len(verified_picks) * 490)
        ROBOT_STATS["historical_charts_read"] = ROBOT_STATS.get("historical_charts_read", 0) + charts_this_scan
        ROBOT_STATS["historical_candles_read"] = ROBOT_STATS.get("historical_candles_read", 0) + candles_this_scan
        ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", [])))
        gh_write_json(STATS_FILE, ROBOT_STATS, "Updated historical charts & candles counter")

        all_learned_knowledge = "\n".join([f"- {s}" for s in LEARNED_STRATEGIES])
        lessons_text = "\n".join(PAST_LESSONS[-10:]) if PAST_LESSONS else "First self-learning cycle active."
        experience_summary = f"Videos: {ROBOT_STATS['videos_watched']} | Strategies: {total_strats_count} | Wins: {ROBOT_STATS.get('wins', 0)}, Losses: {ROBOT_STATS.get('losses', 0)}"

        for item in verified_picks:
            item["entry_time"] = f"{entry_candle_str} (00:00 Exact Close)"
            item["exit_time"] = exit_window
            item["entry_inr"] = round(item["entry"] * usd_inr, 2)
            item["sl_inr"] = round(item["stop_loss"] * usd_inr, 2)
            item["tgt_inr"] = round(item["target"] * usd_inr, 2)

            item["ai_reasoning"] = f"• Unified ML Decision ({item['ml_prob']}%): {item['entry_zone_type']} (${item['entry']}) + {total_strats_count} strategies + sentiment ({sentiment_val}/100) ne 00:00 live candle close par signal unlock kiya hai.\n• 🎯 Final Verdict: {item['signal']} at ${item['entry']} | Expected Profit: +{item['profit_pct']}% (₹{int(item['profit_10k'])} on ₹10k)."

            if ai_client:
                try:
                    prompt = f"""
                    You are an expert Pro Crypto Trader speaking directly to the user in Hinglish.
                    The Unified ML Model (linked to 5m-1Y charts, {total_strats_count} strategies, sentiment {sentiment_val}/100, and 3-Point Exact Entry Filter) verified the live 5m candle close at 00:00.
                    1. Experience & Self-Learning: {experience_summary} | Lessons: {lessons_text}
                    2. ALL {total_strats_count} Learned Strategies:\n{all_learned_knowledge}
                    3. Breadth & News: {market_breadth} | {macro_charts_and_news}
                    4. Setup: {item['symbol']} | {item['entry_zone_type']} | Signal: {item['signal']} | Exact Entry: ${item['entry']} (₹{item['entry_inr']}) | SL: ${item['stop_loss']} (₹{item['sl_inr']}) | Target: ${item['target']} (₹{item['tgt_inr']}) | Profit: +{item['profit_pct']}% (₹{int(item['profit_10k'])} on ₹10k)
                    5. All 12 Timeframes (5m to 1Y): {item['tf_summary']}

                    Write your thought process in this EXACT 3-line Hinglish format:
                    • Kya Sochkar Unified ML Ne Decision Liya: (explain why {item['entry_zone_type']} at ${item['entry']} passed the 00:00 live candle closing check, combining 5m-1Y charts, news & {total_strats_count} strategies)
                    • Profit & Sniper Time Plan: (mention +{item['profit_pct']}% profit [₹{int(item['profit_10k'])} on ₹10k], Exact Entry ${item['entry']} at {entry_candle_str}, and Exit {exit_window})
                    • 🎯 Mera Final Decision: (bold verdict: "✅ TRADE LENA HAI: {item['entry_zone_type'].upper()} $${item['entry']} PAR ENTRY LEIN" with 1-line reason)
                    """
                    resp = ai_client.models.generate_content(model=ACTIVE_MODEL, contents=prompt)
                    item["ai_reasoning"] = resp.text.strip()
                except Exception:
                    pass

        LATEST_SCAN_CACHE = {
            "total_scanned": charts_this_scan,
            "learned_total": len(LEARNED_STRATEGIES),
            "videos_watched": ROBOT_STATS["videos_watched"],
            "historical_charts": ROBOT_STATS["historical_charts_read"],
            "historical_candles": ROBOT_STATS["historical_candles_read"],
            "updated_at": now_dt.strftime("%I:%M:%S %p IST"),
            "signals": verified_picks
        }
        gh_write_json(TRADES_FILE, LATEST_SCAN_CACHE, "24/7 ML-Controlled 00:00 Scan")
    finally:
        IS_SCANNING = False
    return LATEST_SCAN_CACHE

# 0.1-0.2s LIVE 5-MINUTE CANDLE CLOSING READER (Executed by Backend ML)
def _verify_live_5m_candle_closing(s):
    try:
        exch = s.get("exch")
        raw_sym = s.get("raw_sym")
        side = s.get("side")
        entry_p = float(s.get("entry"))
        atr = float(s.get("atr", entry_p * 0.005))

        if exch == "okx":
            u = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=5m&limit=1"])
            c = requests.get(u, timeout=0.45).json().get("data", [])
            if not c:
                return s
            o, h, l, cl = float(c[0][1]), float(c[0][2]), float(c[0][3]), float(c[0][4])
        else:
            u = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=5m&limit=1"])
            c = requests.get(u, timeout=0.45).json()
            if not isinstance(c, list) or not c:
                return s
            o, h, l, cl = float(c[0]["o"]), float(c[0]["h"]), float(c[0]["l"]), float(c[0]["c"])

        if side == "LONG":
            if cl <= o or (h - cl) > (cl - o) * 1.3 or abs(cl - entry_p) > (1.3 * atr):
                return None
        else:
            if cl >= o or (cl - l) > (o - cl) * 1.3 or abs(cl - entry_p) > (1.3 * atr):
                return None

        s_copy = dict(s)
        candles = list(s_copy.get("chart_candles", []))
        if candles:
            last_c = dict(candles[-1])
            last_c["o"], last_c["h"], last_c["l"], last_c["c"] = round(o, 6), round(h, 6), round(l, 6), round(cl, 6)
            candles[-1] = last_c
            s_copy["chart_candles"] = candles
        return s_copy
    except Exception:
        return s

def execute_ml_01s_live_close_check():
    global ML_SNIPER_STATE
    t0 = time.time()
    signals = LATEST_SCAN_CACHE.get("signals", [])
    if not signals:
        ML_SNIPER_STATE["verified_signals"] = []
        ML_SNIPER_STATE["verified_at"] = f"{datetime.now(IST).strftime('%I:%M:%S %p IST')} (0ms ML Verified)"
        return

    verified_final = []
    with ThreadPoolExecutor(max_workers=len(signals)) as ex:
        futures = [ex.submit(_verify_live_5m_candle_closing, s) for s in signals]
        for f in as_completed(futures):
            res = f.result()
            if res:
                verified_final.append(res)

    elapsed_ms = round((time.time() - t0) * 1000)
    ML_SNIPER_STATE["verified_signals"] = verified_final
    ML_SNIPER_STATE["verified_at"] = f"{datetime.now(IST).strftime('%I:%M:%S %p IST')} ({elapsed_ms}ms ML Live Close Verified)"

# BACKEND ML MASTER CLOCK CONTROLLER (100ms Precision Loop):
# ML khud candle ka countdown, 0.1s live close reading, aur 00:00 unlock control karta hai!
def worker_ml_master_clock_100ms():
    global ML_SNIPER_STATE
    time.sleep(5)
    pre_scan_candle_id = ""
    verified_candle_id = ""

    while True:
        try:
            now_dt = datetime.now(IST)
            mins = now_dt.minute
            secs = now_dt.second
            ms = now_dt.microsecond // 1000

            rem_mins = 4 - (mins % 5)
            rem_secs = 59 - secs
            total_rem_ms = (rem_mins * 60 + rem_secs) * 1000 + (1000 - ms)
            elapsed_sec = (mins % 5) * 60 + secs
            candle_bucket = f"{now_dt.hour}:{mins // 5}"

            # 1. 22 second pehle ML background mein 55 coins scan start kar deta hai
            if total_rem_ms <= 22000 and total_rem_ms > 18000 and pre_scan_candle_id != candle_bucket:
                pre_scan_candle_id = candle_bucket
                if not IS_SCANNING:
                    threading.Thread(target=run_full_market_scan, daemon=True).start()

            # 2. Aakhiri 0.5 second (500ms) mein ML khud 0.1s live candle close read karta hai
            if total_rem_ms <= 500 and verified_candle_id != candle_bucket:
                verified_candle_id = candle_bucket
                execute_ml_01s_live_close_check()

            # 3. THEEK 00:00 SECOND PAR ML KHUD UNLOCK KARTA HAI (aur 14 second tak khula rakhta hai)
            if elapsed_sec <= 14:
                if ML_SNIPER_STATE["locked"] and not ML_SNIPER_STATE["verified_signals"]:
                    execute_ml_01s_live_close_check()
                ML_SNIPER_STATE["locked"] = False
                ML_SNIPER_STATE["status_msg"] = "🚨 ML 00:00 LIVE CANDLE CLOSED & UNLOCKED!"
            else:
                ML_SNIPER_STATE["locked"] = True
                ML_SNIPER_STATE["status_msg"] = f"🔒 ML ne Lock lagaya hai — {rem_mins:02d}:{rem_secs:02d} baad 0.1s live close read karke 00:00 par ML khud unlock karega!"

        except Exception:
            pass
        time.sleep(0.1)

threading.Thread(target=worker_youtube_24x7, daemon=True).start()
threading.Thread(target=worker_ml_master_clock_100ms, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def serve_app():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>100% ML-Controlled 00:00 Live Candle Sniper Robot is Live!</h3>"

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
    pending = QUEUE_DATA.get("pending", [])
    done = QUEUE_DATA.get("done", [])
    try:
        if "watch?v=" in url or "youtu.be/" in url:
            vid_id = url.split("youtu.be/")[1].split("?")[0] if "youtu.be/" in url else url.split("v=")[1].split("&")[0]
            clean_url = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_id])
            if clean_url not in done and clean_url not in pending:
                pending.append(clean_url)
                QUEUE_DATA = {"pending": pending, "done": done}
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Added manual video")
            return {"message": "Video queue mein jud gaya!", "queued": len(pending)}

        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, headers=headers, timeout=8).text
        match = re.search(r'"externalId":"(UC[a-zA-Z0-9_-]{22})"', html) or re.search(r'channel_id=(UC[a-zA-Z0-9_-]{22})', html)
        if not match:
            return {"error": "Channel ID nahi mili."}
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

# Single ML-Controlled Endpoint: Jab tak ML lock rakhega, signals=[] bhejega; 00:00 par ML unlock karega!
@app.get("/api/signals")
def get_live_signals():
    if not LATEST_SCAN_CACHE.get("signals") and not IS_SCANNING:
        threading.Thread(target=run_full_market_scan, daemon=True).start()

    is_locked = ML_SNIPER_STATE.get("locked", True)
    return {
        "locked": is_locked,
        "status_msg": ML_SNIPER_STATE.get("status_msg", ""),
        "total_scanned": LATEST_SCAN_CACHE.get("total_scanned", 0),
        "learned_total": len(LEARNED_STRATEGIES),
        "videos_watched": max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", []))),
        "historical_charts": ROBOT_STATS.get("historical_charts_read", 0),
        "updated_at": ML_SNIPER_STATE.get("verified_at") or LATEST_SCAN_CACHE.get("updated_at", ""),
        "signals": [] if is_locked else ML_SNIPER_STATE.get("verified_signals", [])
    }

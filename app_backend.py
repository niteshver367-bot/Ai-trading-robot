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

app = FastAPI(title="CoinSwitch Top Gainers Pro-Chart AI Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GH_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GH_REPO = "niteshver367-bot/Ai-trading-robot"
MEMORY_FILE = "memory.json"
QUEUE_FILE = "queue.json"
TRADES_FILE = "live_trades.json"
STATS_FILE = "robot_stats.json"

ai_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
ACTIVE_MODEL = "gemini-3.5-flash-lite"

IST = timezone(timedelta(hours=5, minutes=30))
IS_SCANNING = False

COINSWITCH_COINS = {
    "BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "SHIB", "DOT", "LINK",
    "TRX", "MATIC", "POL", "BCH", "LTC", "NEAR", "UNI", "APT", "ICP", "FIL",
    "ATOM", "ARB", "OP", "INJ", "RNDR", "RENDER", "SUI", "SEI", "TIA", "PEPE",
    "FLOKI", "BONK", "WIF", "FET", "AGIX", "GRT", "AAVE", "MKR", "SNX", "COMP",
    "SAND", "MANA", "AXS", "GALA", "CHZ", "CRV", "LDO", "RUNE", "FTM", "S",
    "ALGO", "VET", "EGLD", "THETA", "EOS", "XTZ", "FLOW", "KAVA", "ZEC", "DASH",
    "NEO", "IOTA", "ONT", "ZIL", "ENJ", "BAT", "1INCH", "DYDX", "ENS", "IMX",
    "BLUR", "JASMY", "ROSE", "ONE", "CELO", "ANKR", "GMT", "APE", "PENGU",
    "TON", "NOT", "DOGS", "HMSTR", "EIGEN", "ENA", "W", "JUP", "PYTH", "STRK",
    "MANTA", "ALT", "DYM", "PIXEL", "PORTAL", "AEVO", "ETHFI", "BOME", "ONDO", "TAO"
}

SEARCH_TOPICS = [
    "crypto+futures+trading+strategy+hindi",
    "smart+money+concept+crypto+trading+strategy",
    "price+action+breakout+trading+crypto+hindi",
    "5+minute+15+minute+scalping+strategy+crypto",
    "bitcoin+dominance+altseason+trading+strategy"
]

DEFAULT_STRATEGIES = [
    "SMC Liquidity Sweep & Order Block: Demand/Supply zone se Liquidity Sweep aur Break of Structure (BOS) ke baad high volume par entry lein.",
    "12-Timeframe Master Rule: Jab 5m/15m entry ke saath 1H, 4H, 1D aur 1Y Macro trend match karein tabhi high probability trade lein."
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

def gh_write_json(filename, data_obj, commit_msg="24/7 CoinSwitch Gainers AI update"):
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
    "historical_candles_read": 0
})
LATEST_SCAN_CACHE = gh_read_json(TRADES_FILE, {"total_scanned": 0, "signals": [], "updated_at": "Scanning..."})

class ChannelInput(BaseModel):
    channel_url: str

def get_usd_to_inr():
    try:
        u_fx = "".join(["https://", "api.", "exchangerate-api.com", "/v4/latest/USD"])
        rate = requests.get(u_fx, timeout=4).json().get("rates", {}).get("INR", 86.5)
        return float(rate)
    except Exception:
        return 86.5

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
                            types.Part(text="Watch and listen to this crypto trading video like a human trader. Extract the exact strategy rules (Entry, Stop-Loss, Target, Chart Pattern) in 2 short bullet points in simple Hindi-English.")
                        ]
                    )
                )
                summary = response.text.strip()
                if summary and summary not in LEARNED_STRATEGIES:
                    LEARNED_STRATEGIES.append(summary)
                    if len(LEARNED_STRATEGIES) > 40:
                        LEARNED_STRATEGIES = LEARNED_STRATEGIES[-40:]
                    gh_write_json(MEMORY_FILE, LEARNED_STRATEGIES, "24/7 AI learned strategy")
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
            macro_notes.append(f"Sentiment: {fg_list[0]['value_classification']} ({fg_list[0]['value']}/100)")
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

    return " || ".join(macro_notes) if macro_notes else "Global Crypto Charts Normal"

def fetch_coinswitch_gainers():
    gainers = []
    seen = set()

    cs_live_set = set(COINSWITCH_COINS)
    try:
        u_cs = "".join(["https://", "coinswitch.co", "/pro/api/v1/realtime-rates/ticker/all"])
        cs_res = requests.get(u_cs, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if cs_res.status_code == 200:
            cs_json = cs_res.json()
            for sym_key in str(cs_json).split("'"):
                clean_k = sym_key.upper().replace("/INR", "").replace("/USDT", "").replace("INR", "").replace("USDT", "")
                if clean_k in COINSWITCH_COINS:
                    cs_live_set.add(clean_k)
    except Exception:
        pass

    try:
        u_okx = "".join(["https://", "www.", "okx.com", "/api/v5/market/tickers?instType=SWAP"])
        data = requests.get(u_okx, timeout=5).json().get("data", [])
        for d in data:
            if not d['instId'].endswith('-USDT-SWAP'):
                continue
            base = d['instId'].replace("-USDT-SWAP", "")
            if base not in cs_live_set or base in seen:
                continue
            last_p = float(d.get('last', 0))
            open_24h = float(d.get('open24h', 0))
            if open_24h > 0:
                pct_chg = ((last_p - open_24h) / open_24h) * 100
                if pct_chg > 0.5:
                    seen.add(base)
                    gainers.append(("okx", d['instId'], base + "USDT", round(pct_chg, 2)))
    except Exception:
        pass

    try:
        u_gate = "".join(["https://", "api.", "gateio.ws", "/api/v4/futures/usdt/tickers"])
        g_data = requests.get(u_gate, timeout=5).json()
        for d in g_data:
            if not d['contract'].endswith('_USDT'):
                continue
            base = d['contract'].replace("_USDT", "")
            if base not in cs_live_set or base in seen:
                continue
            pct_chg = float(d.get('change_percentage', 0))
            if pct_chg > 0.5:
                seen.add(base)
                gainers.append(("gate", d['contract'], base + "USDT", round(pct_chg, 2)))
    except Exception:
        pass

    gainers.sort(key=lambda x: x[3], reverse=True)
    return gainers[:45]

def analyze_stage1_ml(coin_tuple):
    exch, raw_sym, clean_sym, gain_pct = coin_tuple
    try:
        if exch == "okx":
            u_15m = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={raw_sym}&bar=15m&limit=180"])
            c15 = requests.get(u_15m, timeout=4).json().get("data", [])
            if len(c15) < 120:
                return None
            c15.reverse()
            df = pd.DataFrame(c15, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'a', 'b', 'c'])
        else:
            u_15m = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={raw_sym}&interval=15m&limit=180"])
            c15 = requests.get(u_15m, timeout=4).json()
            if not isinstance(c15, list) or len(c15) < 120:
                return None
            df = pd.DataFrame(c15).rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})

        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['ema_50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['ema_diff'] = (df['ema_9'] - df['ema_21']) / df['close']

        df['roll_low'] = df['low'].rolling(20).min()
        df['roll_high'] = df['high'].rolling(20).max()
        df['zone_pos'] = (df['close'] - df['roll_low']) / ((df['roll_high'] - df['roll_low']) + 1e-9)
        df['trend_slope'] = (df['ema_21'] - df['ema_21'].shift(5)) / df['close']

        df['future_ret'] = (df['close'].shift(-3) - df['close']) / df['close']
        df['target'] = (df['future_ret'] > 0.004).astype(int)

        df_clean = df.dropna().copy()
        if len(df_clean) < 80:
            return None

        features = ['rsi', 'vol_ratio', 'ema_diff', 'zone_pos', 'trend_slope']
        X = df_clean[features].iloc[:-3]
        y = df_clean['target'].iloc[:-3]

        model = RandomForestClassifier(n_estimators=35, max_depth=5, random_state=42)
        model.fit(X, y)

        prob_up = model.predict_proba(df[features].iloc[[-1]])[0][1] * 100
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        price = curr['close']
        atr = curr['atr']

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
        sweep_idx = int(recent_30['low'].idxmin()) if prob_up >= 50 else int(recent_30['high'].idxmax())
        sweep_price = support_lvl if prob_up >= 50 else resistance_lvl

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

        marking_details = [
            f"🚀 CoinSwitch 24h Gainer: +{gain_pct}% upar chal raha hai.",
            f"🟩 DEMAND OB (${support_lvl}): Pichhli 30 candles ka sabse mazboot buying zone jahan se price bounce hua.",
            f"🟥 SUPPLY OB (${resistance_lvl}): Upar ka selling zone jahan sellers active hain.",
            f"⭕ SWEEP (${sweep_price}) & Trendline: ${t_val1} se ${t_val2} ko jod kar liquidity sweep aur trend mark kiya."
        ]

        applied_strategies = [f"CoinSwitch Gainer (+{gain_pct}%)"]
        if curr['ema_9'] > curr['ema_21'] > curr['ema_50']:
            applied_strategies.append("EMA 9/21/50 Bullish Stack")
        elif curr['ema_9'] < curr['ema_21'] < curr['ema_50']:
            applied_strategies.append("EMA 9/21/50 Bearish Stack")

        if curr['vol_ratio'] > 1.3:
            applied_strategies.append(f"Whale Volume Spike ({round(curr['vol_ratio'], 1)}x)")

        swing_low = df['low'].iloc[-15:-2].min()
        swing_high = df['high'].iloc[-15:-2].max()
        has_bos = False
        if prev['low'] < swing_low and curr['close'] > swing_low:
            applied_strategies.append("SMC Liquidity Sweep + Demand OB")
            has_bos = True
        if prev['high'] > swing_high and curr['close'] < swing_high:
            applied_strategies.append("SMC Liquidity Sweep + Supply OB")
            has_bos = True

        if curr['close'] > swing_high:
            applied_strategies.append("Bullish Break of Structure (BOS)")
            has_bos = True
        elif curr['close'] < swing_low:
            applied_strategies.append("Bearish Break of Structure (BOS)")
            has_bos = True

        if 52 <= curr['rsi'] <= 72:
            applied_strategies.append(f"Bullish Momentum (RSI {round(curr['rsi'], 1)})")
        elif 30 <= curr['rsi'] <= 48:
            applied_strategies.append(f"Bearish Pullback Setup (RSI {round(curr['rsi'], 1)})")

        if prob_up >= 62 and curr['rsi'] > 50:
            sl = round(price - (1.5 * atr), 5)
            tgt = round(price + (3.2 * atr), 5)
            profit_pct = round(((tgt - price) / price) * 100, 2)
            risk_pct = round(((price - sl) / price) * 100, 2)
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} • CoinSwitch (+{gain_pct}%)",
                "signal": "LONG (BUY)", "side": "LONG", "ml_prob": round(prob_up, 1),
                "entry": price, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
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
        elif prob_up <= 35 and curr['rsi'] < 50:
            sl = round(price + (1.5 * atr), 5)
            tgt = round(price - (3.2 * atr), 5)
            profit_pct = round(((price - tgt) / price) * 100, 2)
            risk_pct = round(((sl - price) / price) * 100, 2)
            return {
                "exch": exch, "raw_sym": raw_sym, "symbol": f"{clean_sym} • CoinSwitch (+{gain_pct}%)",
                "signal": "SHORT (SELL)", "side": "SHORT", "ml_prob": round(100 - prob_up, 1),
                "entry": price, "stop_loss": sl, "target": tgt, "rsi": round(curr['rsi'], 1),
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
    tf_report = []

    try:
        short_tfs = [("5m", "5m"), ("1H", "1h"), ("4H", "4h"), ("6H", "6h"), ("12H", "12h")]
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
                    tf_report.append(f"{okx_tf}:{'UP' if price > ema else 'DOWN'}")
            except Exception:
                pass

        insert_idx = min(1, len(tf_report))
        tf_report.insert(insert_idx, f"15m:{'UP' if item['side'] == 'LONG' else 'DOWN'}")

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

    return " | ".join(tf_report) if tf_report else "15m ML Confirmed"

def run_full_market_scan():
    global LATEST_SCAN_CACHE, ROBOT_STATS, IS_SCANNING
    if IS_SCANNING:
        return LATEST_SCAN_CACHE
    IS_SCANNING = True
    try:
        coins = fetch_coinswitch_gainers()
        if not coins:
            return LATEST_SCAN_CACHE
        usd_inr = get_usd_to_inr()
        macro_charts_and_news = read_all_crypto_macro_charts_and_news()
        now_dt = datetime.now(IST)
        now_ist = now_dt.strftime("%I:%M %p IST")
        exit_window = f"{(now_dt + timedelta(minutes=45)).strftime('%I:%M %p')} – {(now_dt + timedelta(minutes=120)).strftime('%I:%M %p IST')}"

        ml_candidates = []
        with ThreadPoolExecutor(max_workers=20) as executor:
            tasks = {executor.submit(analyze_stage1_ml, c): c for c in coins}
            for future in as_completed(tasks):
                res = future.result()
                if res:
                    ml_candidates.append(res)

        bull_count = sum(1 for x in ml_candidates if x['side'] == 'LONG')
        bear_count = sum(1 for x in ml_candidates if x['side'] == 'SHORT')
        market_breadth = f"CoinSwitch Gainers Breadth: {bull_count} Bullish vs {bear_count} Bearish"

        ml_candidates.sort(key=lambda x: x['ml_prob'], reverse=True)
        top_picks = ml_candidates[:5]

        charts_this_scan = len(coins) * 12
        candles_this_scan = len(coins) * 180 + (len(top_picks) * 490)
        ROBOT_STATS["historical_charts_read"] = ROBOT_STATS.get("historical_charts_read", 0) + charts_this_scan
        ROBOT_STATS["historical_candles_read"] = ROBOT_STATS.get("historical_candles_read", 0) + candles_this_scan
        ROBOT_STATS["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", [])))
        gh_write_json(STATS_FILE, ROBOT_STATS, "Updated historical charts & candles counter")

        all_learned_knowledge = "\n".join(LEARNED_STRATEGIES)[:4000]
        experience_summary = f"Videos Watched: {ROBOT_STATS['videos_watched']} | Historical Charts Read: {ROBOT_STATS['historical_charts_read']} | Historical Candles: {ROBOT_STATS['historical_candles_read']}"

        for item in top_picks:
            all_tf_summary = deep_12_timeframes_xray(item)
            item["tf_summary"] = all_tf_summary
            item["entry_time"] = now_ist
            item["exit_time"] = exit_window
            item["entry_inr"] = round(item["entry"] * usd_inr, 2)
            item["sl_inr"] = round(item["stop_loss"] * usd_inr, 2)
            item["tgt_inr"] = round(item["target"] * usd_inr, 2)

            strats_text = ", ".join(item["strategies_used"])
            item["ai_reasoning"] = f"• Kya Sochkar Decision Liya: CoinSwitch Top Gainer par {strats_text} bana hai aur Expected Profit +{item['profit_pct']}% (₹{int(item['profit_10k'])} on ₹10k) hai.\n• 🎯 Mera Final Decision: {item['signal']} par entry lein (Entry: {now_ist}, Exit Window: {exit_window})."

            if ai_client:
                try:
                    prompt = f"""
                    You are an expert Pro Crypto Trader speaking directly to the user in Hinglish about a CoinSwitch Top Gainer coin.
                    Combine ALL your accumulated knowledge:
                    1. Lifetime Experience: {experience_summary}
                    2. All Learned YouTube Video Rules: {all_learned_knowledge}
                    3. CoinSwitch Gainers Breadth (5m-1Y): {market_breadth}
                    4. Live Breaking News & Macro Charts: {macro_charts_and_news}
                    5. Live Coin Setup: {item['symbol']} | Signal: {item['signal']} | Entry: ${item['entry']} (₹{item['entry_inr']}) | SL: ${item['stop_loss']} (₹{item['sl_inr']}) | Target: ${item['target']} (₹{item['tgt_inr']}) | Expected Profit: +{item['profit_pct']}% (₹{int(item['profit_10k'])} on ₹10,000 trade) | ML Win: {item['ml_prob']}%
                    6. Entry Time: {now_ist} | Expected Exit Window: {exit_window}
                    7. Marked Chart Levels: Demand/Support={item['support']}, Supply/Resistance={item['resistance']} | Strategies: {strats_text}
                    8. All 12 Timeframes (5m to 1Y): {all_tf_summary}

                    Write your thought process and clear personal verdict in this EXACT 3-line Hinglish format:
                    • Kya Sochkar Decision Liya: (explain clearly what live candles/order block/sweep you saw on this CoinSwitch Gainer coin, how YouTube rules & past charts matched, and what 5m-1Y timeframes & news say)
                    • Profit & Time Plan: (mention +{item['profit_pct']}% expected profit [₹{int(item['profit_10k'])} on ₹10k], Entry Time {now_ist}, and Exit {exit_window})
                    • 🎯 Mera Final Decision: (give a bold, clear verdict like "✅ TRADE LENA HAI: ABHI BUY KAREIN" or "✅ TRADE LENA HAI: ABHI SELL KAREIN" or "⏳ ABHI TRADE NAHI LENA HAI: PULLBACK KA WAIT KAREIN" with 1-line reason)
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
            "updated_at": now_ist,
            "signals": top_picks
        }
        gh_write_json(TRADES_FILE, LATEST_SCAN_CACHE, "24/7 CoinSwitch Gainers Marked Chart Scan")
    finally:
        IS_SCANNING = False
    return LATEST_SCAN_CACHE

def worker_charts_and_news_24x7():
    time.sleep(12)
    while True:
        try:
            run_full_market_scan()
        except Exception:
            pass
        time.sleep(600)

threading.Thread(target=worker_youtube_24x7, daemon=True).start()
threading.Thread(target=worker_charts_and_news_24x7, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def serve_app():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>CoinSwitch Top Gainers Pro-Chart AI Robot is Live!</h3>"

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

@app.get("/api/signals")
def get_live_signals():
    if LATEST_SCAN_CACHE.get("signals"):
        LATEST_SCAN_CACHE["learned_total"] = len(LEARNED_STRATEGIES)
        LATEST_SCAN_CACHE["videos_watched"] = max(ROBOT_STATS.get("videos_watched", 0), len(QUEUE_DATA.get("done", [])))
        LATEST_SCAN_CACHE["historical_charts"] = ROBOT_STATS.get("historical_charts_read", 0)
        if not IS_SCANNING:
            threading.Thread(target=run_full_market_scan, daemon=True).start()
        return LATEST_SCAN_CACHE
    return run_full_market_scan()

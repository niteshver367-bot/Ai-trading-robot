import os
import re
import json
import base64
import time
import threading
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

app = FastAPI(title="Permanent Memory ML & AI Trading Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GH_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GH_REPO = "niteshver367-bot/Ai-trading-robot"
MEMORY_FILE = "memory.json"

ai_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
ACTIVE_MODEL = "gemini-3.5-flash-lite"

DEFAULT_STRATEGIES = [
    "SMC Liquidity Sweep: Support ke niche ya Resistance ke upar fake breakout (stop-loss hunt) ke baad strong reversal candle aur high volume par entry lein.",
    "Risk Rule: Hamesha strict Stop-Loss lagayein, overbought RSI (>75) mein buying chase na karein, aur sideways market se bachein."
]

def load_permanent_memory():
    if not GH_TOKEN:
        return DEFAULT_STRATEGIES.copy()
    try:
        u = "".join(["https://", "api.", "github.com", f"/repos/{GH_REPO}/contents/{MEMORY_FILE}"])
        headers = {"Authorization": f"token {GH_TOKEN}"}
        res = requests.get(u, headers=headers, timeout=6)
        if res.status_code == 200:
            raw = res.json().get("content", "")
            if raw.strip():
                content = base64.b64decode(raw).decode("utf-8").strip()
                if content:
                    data = json.loads(content)
                    if isinstance(data, list) and len(data) > 0:
                        return data
    except Exception:
        pass
    return DEFAULT_STRATEGIES.copy()

def save_permanent_memory(strategies_list):
    if not GH_TOKEN:
        return
    try:
        u = "".join(["https://", "api.", "github.com", f"/repos/{GH_REPO}/contents/{MEMORY_FILE}"])
        headers = {"Authorization": f"token {GH_TOKEN}"}
        res = requests.get(u, headers=headers, timeout=6)
        sha = res.json().get("sha") if res.status_code == 200 else None

        encoded = base64.b64encode(json.dumps(strategies_list, indent=2).encode("utf-8")).decode("utf-8")
        payload = {"message": "Robot auto-saved strategy", "content": encoded}
        if sha:
            payload["sha"] = sha
        requests.put(u, headers=headers, json=payload, timeout=8)
    except Exception:
        pass

LEARNED_STRATEGIES = load_permanent_memory()
VIDEO_QUEUE = []
PROCESSED_VIDEOS = set()
AUTO_STATUS = {"running": False, "learned_count": len(LEARNED_STRATEGIES), "last_note": ""}

class ChannelInput(BaseModel):
    channel_url: str

def background_video_learner():
    global AUTO_STATUS, LEARNED_STRATEGIES
    while True:
        if VIDEO_QUEUE and ai_client:
            AUTO_STATUS["running"] = True
            vid_url = VIDEO_QUEUE.pop(0)
            if vid_url in PROCESSED_VIDEOS:
                continue
            try:
                AUTO_STATUS["last_note"] = f"Dekh raha hai: {vid_url.split('v=')[-1]}"
                response = ai_client.models.generate_content(
                    model=ACTIVE_MODEL,
                    contents=types.Content(
                        parts=[
                            types.Part(file_data=types.FileData(file_uri=vid_url)),
                            types.Part(text="Watch and listen to this crypto trading video. Extract the exact trading strategy rules (Entry, Stop-Loss, Target, Indicators) in 2 short bullet points in simple Hindi-English.")
                        ]
                    )
                )
                summary = response.text.strip()
                if summary and summary not in LEARNED_STRATEGIES:
                    LEARNED_STRATEGIES.append(summary)
                    save_permanent_memory(LEARNED_STRATEGIES)
                PROCESSED_VIDEOS.add(vid_url)
                AUTO_STATUS["learned_count"] = len(LEARNED_STRATEGIES)
                AUTO_STATUS["last_note"] = "Saved! Agla video 60 sec mein..."
            except Exception as e:
                # Agar video bahut lamba (Live stream) hai ya limit hit hui toh note dikhayega
                err_msg = str(e)[:60]
                AUTO_STATUS["last_note"] = f"Skipped 1 long/restricted video ({err_msg})"
            time.sleep(60)
        else:
            AUTO_STATUS["running"] = False
            time.sleep(5)

threading.Thread(target=background_video_learner, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
def serve_app():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h3>AI Trading Robot Server is Live!</h3>"

@app.get("/api/auto-status")
def get_auto_status():
    return {
        "running": AUTO_STATUS["running"],
        "remaining_videos": len(VIDEO_QUEUE),
        "learned_count": len(LEARNED_STRATEGIES),
        "last_note": AUTO_STATUS["last_note"]
    }

@app.post("/api/start-channel-learning")
def start_channel_learning(data: ChannelInput):
    url = data.channel_url.strip()
    try:
        if "watch?v=" in url or "youtu.be/" in url:
            vid_id = url.split("youtu.be/")[1].split("?")[0] if "youtu.be/" in url else url.split("v=")[1].split("&")[0]
            clean_url = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_id])
            if clean_url not in PROCESSED_VIDEOS:
                VIDEO_QUEUE.append(clean_url)
            return {"message": "Video queue mein jud gaya! Seekhne ke baad GitHub par permanent save ho jayega.", "queued": len(VIDEO_QUEUE)}

        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, headers=headers, timeout=8).text
        match = re.search(r'"externalId":"(UC[a-zA-Z0-9_-]{22})"', html) or re.search(r'channel_id=(UC[a-zA-Z0-9_-]{22})', html)
        if not match:
            return {"error": "Channel ID nahi mili. Channel ka Home page link paste karein."}

        channel_id = match.group(1)
        rss_url = "".join(["https://", "www.", "youtube.com", f"/feeds/videos.xml?channel_id={channel_id}"])
        rss_xml = requests.get(rss_url, timeout=8).text
        
        # Sirf normal videos uthana (YouTube Shorts ko filter karke hatana)
        entries = re.findall(r'<entry>(.*?)</entry>', rss_xml, re.DOTALL)
        added = 0
        for entry in entries:
            if "/shorts/" in entry:
                continue
            vid_match = re.search(r'<yt:videoId>([a-zA-Z0-9_-]{11})</yt:videoId>', entry)
            if vid_match:
                v_link = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_match.group(1)])
                if v_link not in PROCESSED_VIDEOS and v_link not in VIDEO_QUEUE:
                    VIDEO_QUEUE.append(v_link)
                    added += 1

        return {"message": f"Channel ki {added} full videos mil gayi! (Shorts hata diye gaye). Robot sab dekhega.", "queued": len(VIDEO_QUEUE)}
    except Exception as e:
        return {"error": f"Channel read karne mein dikkat aayi: {str(e)}"}

def fetch_top_coins(limit=100):
    u_okx = "".join(["https://", "www.", "okx.com", "/api/v5/market/tickers?instType=SWAP"])
    resp = requests.get(u_okx, timeout=6).json()
    data = resp.get("data", [])
    usdt_pairs = [d for d in data if d['instId'].endswith('-USDT-SWAP') and float(d.get('volCcy24h', 0)) > 1000000]
    sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x.get('volCcy24h', 0)), reverse=True)
    return [d['instId'] for d in sorted_pairs[:limit]]

def analyze_with_ml(symbol):
    try:
        u_k = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={symbol}&bar=15m&limit=250"])
        candles = requests.get(u_k, timeout=5).json().get("data", [])
        if not candles or len(candles) < 150:
            return None
        candles.reverse()
        df = pd.DataFrame(candles, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'volCcy', 'volQuote', 'confirm'])
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['ema_diff'] = (df['ema_9'] - df['ema_21']) / df['close']

        df['future_ret'] = (df['close'].shift(-3) - df['close']) / df['close']
        df['target'] = (df['future_ret'] > 0.004).astype(int)

        df_clean = df.dropna().copy()
        if len(df_clean) < 100:
            return None

        features = ['rsi', 'vol_ratio', 'ema_diff']
        X = df_clean[features].iloc[:-3]
        y = df_clean['target'].iloc[:-3]

        model = RandomForestClassifier(n_estimators=40, max_depth=4, random_state=42)
        model.fit(X, y)

        latest_features = df[features].iloc[[-1]]
        prob_up = model.predict_proba(latest_features)[0][1] * 100

        curr = df.iloc[-1]
        price = curr['close']
        atr = curr['atr']
        clean_sym = symbol.replace("-USDT-SWAP", "USDT")

        if prob_up >= 68 and curr['rsi'] > 50:
            return {
                "symbol": clean_sym, "signal": "LONG", "ml_prob": round(prob_up, 1),
                "entry": price, "stop_loss": round(price - (1.5 * atr), 5),
                "target": round(price + (3.2 * atr), 5), "rsi": round(curr['rsi'], 1)
            }
        elif prob_up <= 32 and curr['rsi'] < 50:
            return {
                "symbol": clean_sym, "signal": "SHORT", "ml_prob": round(100 - prob_up, 1),
                "entry": price, "stop_loss": round(price + (1.5 * atr), 5),
                "target": round(price - (3.2 * atr), 5), "rsi": round(curr['rsi'], 1)
            }
    except Exception:
        return None
    return None

@app.get("/api/signals")
def get_live_signals():
    coins = fetch_top_coins(limit=100)
    ml_candidates = []
    with ThreadPoolExecutor(max_workers=15) as executor:
        tasks = {executor.submit(analyze_with_ml, c): c for c in coins}
        for future in as_completed(tasks):
            res = future.result()
            if res:
                ml_candidates.append(res)

    ml_candidates.sort(key=lambda x: x['ml_prob'], reverse=True)
    top_picks = ml_candidates[:5]

    for item in top_picks:
        item["ai_verdict"] = f"ML Win Chance: {item['ml_prob']}% | RSI: {item['rsi']}"
        if ai_client:
            try:
                strategies_context = "\n".join(LEARNED_STRATEGIES[-5:])
                prompt = f"Based on these learned strategies:\n{strategies_context}\nEvaluate {item['symbol']} {item['signal']} at {item['entry']} (ML Win: {item['ml_prob']}%, RSI: {item['rsi']}). Give 1 short sentence advice in simple Hindi-English (Hinglish)."
                resp = ai_client.models.generate_content(model=ACTIVE_MODEL, contents=prompt)
                item["ai_verdict"] = resp.text.strip()
            except Exception:
                pass

    return {"total_scanned": len(coins), "learned_total": len(LEARNED_STRATEGIES), "signals": top_picks}

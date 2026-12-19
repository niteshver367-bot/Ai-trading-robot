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

app = FastAPI(title="Crash-Proof ML & AI Trading Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GH_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GH_REPO = "niteshver367-bot/Ai-trading-robot"
MEMORY_FILE = "memory.json"
QUEUE_FILE = "queue.json"

ai_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
ACTIVE_MODEL = "gemini-3.5-flash-lite"

DEFAULT_STRATEGIES = [
    "SMC Liquidity Sweep: Support ke niche ya Resistance ke upar fake breakout (stop-loss hunt) ke baad strong reversal candle aur high volume par entry lein.",
    "Risk Rule: Hamesha strict Stop-Loss lagayein, overbought RSI (>75) mein buying chase na karein, aur sideways market se bachein."
]

# GitHub se kisi bhi JSON file ko read karna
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

# GitHub par kisi bhi JSON file ko permanent save karna
def gh_write_json(filename, data_obj, commit_msg="Robot auto-update"):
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
AUTO_STATUS = {"running": False, "last_note": ""}

class ChannelInput(BaseModel):
    channel_url: str

def background_video_learner():
    global AUTO_STATUS, LEARNED_STRATEGIES, QUEUE_DATA
    time.sleep(10)  # Server boot hone ke 10 sec baad shuru ho
    while True:
        pending = QUEUE_DATA.get("pending", [])
        done = QUEUE_DATA.get("done", [])
        if pending and ai_client:
            AUTO_STATUS["running"] = True
            vid_url = pending[0]
            if vid_url in done:
                pending.pop(0)
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Skip duplicate video")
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
                    gh_write_json(MEMORY_FILE, LEARNED_STRATEGIES, "Saved new video strategy")
                done.append(vid_url)
                pending.pop(0)
                QUEUE_DATA = {"pending": pending, "done": done}
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Updated video queue")
                AUTO_STATUS["last_note"] = "Saved! Agla video 90 sec mein..."
            except Exception as e:
                err_str = str(e)
                # Agar rate limit (429) hai toh video delete na karein, 2 min baad dubara try karein
                if "429" in err_str or "quota" in err_str.lower():
                    AUTO_STATUS["last_note"] = "API busy, 2 min baad dubara try karega..."
                    time.sleep(120)
                    continue
                else:
                    # Agar video restricted/too long hai toh done mein daal kar aage badhein
                    done.append(vid_url)
                    pending.pop(0)
                    QUEUE_DATA = {"pending": pending, "done": done}
                    gh_write_json(QUEUE_FILE, QUEUE_DATA, "Skipped restricted video")
                    AUTO_STATUS["last_note"] = "1 restricted/long video skip kiya"
            time.sleep(90)
        else:
            AUTO_STATUS["running"] = False
            time.sleep(10)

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
        "running": len(QUEUE_DATA.get("pending", [])) > 0,
        "remaining_videos": len(QUEUE_DATA.get("pending", [])),
        "learned_count": len(LEARNED_STRATEGIES),
        "last_note": AUTO_STATUS["last_note"]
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
                gh_write_json(QUEUE_FILE, QUEUE_DATA, "Added single video to queue")
            return {"message": "Video permanent queue mein jud gaya!", "queued": len(pending)}

        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, headers=headers, timeout=8).text
        match = re.search(r'"externalId":"(UC[a-zA-Z0-9_-]{22})"', html) or re.search(r'channel_id=(UC[a-zA-Z0-9_-]{22})', html)
        if not match:
            return {"error": "Channel ID nahi mili. Channel ka Home page link paste karein."}

        channel_id = match.group(1)
        rss_url = "".join(["https://", "www.", "youtube.com", f"/feeds/videos.xml?channel_id={channel_id}"])
        rss_xml = requests.get(rss_url, timeout=8).text

        entries = re.findall(r'<entry>(.*?)</entry>', rss_xml, re.DOTALL)
        added = 0
        for entry in entries:
            if "/shorts/" in entry:
                continue
            vid_match = re.search(r'<yt:videoId>([a-zA-Z0-9_-]{11})</yt:videoId>', entry)
            if vid_match:
                v_link = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_match.group(1)])
                if v_link not in done and v_link not in pending:
                    pending.append(v_link)
                    added += 1

        QUEUE_DATA = {"pending": pending, "done": done}
        gh_write_json(QUEUE_FILE, QUEUE_DATA, "Saved channel video queue")
        return {"message": f"Channel ki {added} full videos permanent queue mein jud gayi! Server restart hone par bhi nahi rukega.", "queued": len(pending)}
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

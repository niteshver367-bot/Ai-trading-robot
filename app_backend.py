import os
import requests
import pandas as pd
import ta
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.ensemble import RandomForestClassifier
from google import genai
from google.genai import types

app = FastAPI(title="Multimodal AI & ML Trading Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
ai_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

# Updated 2026 Active Gemini Model
ACTIVE_MODEL = "gemini-3.5-flash-lite"

LEARNED_STRATEGIES = [
    "SMC Liquidity Sweep: Look for fake breakouts below support or above resistance followed by strong reversal candle and high volume."
]

class VideoInput(BaseModel):
    youtube_url: str

@app.get("/")
def home():
    return {"status": "Multimodal ML + Gemini AI Robot is Live!", "learned_count": len(LEARNED_STRATEGIES)}

@app.post("/api/learn-video")
def learn_from_youtube(data: VideoInput):
    if not ai_client:
        return {"error": "Render mein GEMINI_API_KEY set nahi hai."}
    try:
        url = data.youtube_url.strip()
        if "youtu.be/" in url:
            vid_id = url.split("youtu.be/")[1].split("?")[0]
            url = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_id])
        elif "v=" in url:
            vid_id = url.split("v=")[1].split("&")[0]
            url = "".join(["https://", "www.", "youtube.com", "/watch?v=", vid_id])

        response = ai_client.models.generate_content(
            model=ACTIVE_MODEL,
            contents=types.Content(
                parts=[
                    types.Part(file_data=types.FileData(file_uri=url)),
                    types.Part(text="Watch and listen to this trading video carefully. Extract the exact crypto trading strategy rules (Entry, Stop-Loss, Target, Indicators, Chart Patterns) in 3 crisp bullet points in simple Hindi-English.")
                ]
            )
        )
        summary = response.text.strip()
        LEARNED_STRATEGIES.append(summary)
        return {"message": "Video dekh kar strategy seekh li gayi!", "learned_rule": summary}
    except Exception as e:
        return {"error": f"Video process karne mein dikkat aayi: {str(e)}"}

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
        item["ai_verdict"] = f"ML Model Win Chance: {item['ml_prob']}% | RSI: {item['rsi']}"
        if ai_client:
            try:
                strategies_context = "\n".join(LEARNED_STRATEGIES[-3:])
                prompt = f"Based on these learned strategies:\n{strategies_context}\nEvaluate {item['symbol']} {item['signal']} at {item['entry']} (ML Win: {item['ml_prob']}%, RSI: {item['rsi']}). Give 1 short sentence advice."
                resp = ai_client.models.generate_content(model=ACTIVE_MODEL, contents=prompt)
                item["ai_verdict"] = resp.text.strip()
            except Exception:
                pass

    return {"total_scanned": len(coins), "signals": top_picks}

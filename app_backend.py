from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import ta

app = FastAPI(title="Super-Brain AI Trading Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def home():
    return {"status": "AI Trading Robot is Online!"}

# 1. Multi-Exchange Coins Fetcher (OKX + Gate.io Global APIs - US Server Safe)
def fetch_top_coins(limit=150):
    try:
        u_okx = "".join(["https://", "www.", "okx.com", "/api/v5/market/tickers?instType=SWAP"])
        resp = requests.get(u_okx, timeout=6).json()
        data = resp.get("data", [])
        if data:
            usdt_pairs = [
                d for d in data
                if d['instId'].endswith('-USDT-SWAP') and float(d.get('volCcy24h', 0)) > 500000
            ]
            sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x.get('volCcy24h', 0)), reverse=True)
            return ("okx", [d['instId'] for d in sorted_pairs[:limit]])
    except Exception:
        pass

    u_gate = "".join(["https://", "api.", "gateio.ws", "/api/v4/futures/usdt/tickers"])
    data = requests.get(u_gate, timeout=6).json()
    usdt_pairs = [
        d for d in data
        if d['contract'].endswith('_USDT') and float(d.get('volume_24h_settle', 0)) > 500000
    ]
    sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x.get('volume_24h_settle', 0)), reverse=True)
    return ("gate", [d['contract'] for d in sorted_pairs[:limit]])

# 2. Robot Super-Brain Scanner
def robot_brain_scan(exchange, symbol):
    try:
        if exchange == "okx":
            u_k = "".join(["https://", "www.", "okx.com", f"/api/v5/market/candles?instId={symbol}&bar=15m&limit=80"])
            candles = requests.get(u_k, timeout=5).json().get("data", [])
            if not candles or len(candles) < 60:
                return None
            candles.reverse()
            df = pd.DataFrame(candles, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'volCcy', 'volQuote', 'confirm'])
            clean_sym = symbol.replace("-USDT-SWAP", "USDT")
        else:
            u_k = "".join(["https://", "api.", "gateio.ws", f"/api/v4/futures/usdt/candlesticks?contract={symbol}&interval=15m&limit=80"])
            candles = requests.get(u_k, timeout=5).json()
            if not isinstance(candles, list) or len(candles) < 60:
                return None
            df = pd.DataFrame(candles)
            df = df.rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})
            clean_sym = symbol.replace("_", "")

        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)

        df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
        df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
        df['ema_50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
        df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        df['vol_avg'] = df['volume'].rolling(20).mean()

        curr = df.iloc[-1]
        prev = df.iloc[-2]
        recent_low = df['low'].iloc[-15:-2].min()
        recent_high = df['high'].iloc[-15:-2].max()

        long_score = 0
        short_score = 0
        reasons = []

        # SMC Liquidity Sweep
        if prev['low'] < recent_low and curr['close'] > recent_low:
            long_score += 35
            reasons.append("SMC Liquidity Sweep")
        elif prev['high'] > recent_high and curr['close'] < recent_high:
            short_score += 35
            reasons.append("SMC Liquidity Sweep")

        # Trend Alignment
        if curr['ema_9'] > curr['ema_21'] > curr['ema_50']:
            long_score += 25
            reasons.append("Bullish EMA Trend")
        elif curr['ema_9'] < curr['ema_21'] < curr['ema_50']:
            short_score += 25
            reasons.append("Bearish EMA Trend")

        # RSI Momentum
        if 50 <= curr['rsi'] <= 68:
            long_score += 20
            reasons.append("Strong RSI")
        elif 32 <= curr['rsi'] <= 50:
            short_score += 20
            reasons.append("Bearish RSI")

        # Whale Volume Spike
        if curr['volume'] > (curr['vol_avg'] * 1.4):
            long_score += 20
            short_score += 20
            reasons.append("Volume Breakout")

        price = curr['close']
        atr = curr['atr']

        if long_score >= 65:
            return {
                "symbol": clean_sym,
                "signal": "LONG",
                "ai_score": min(long_score, 99),
                "entry": price,
                "stop_loss": round(price - (1.5 * atr), 5),
                "target": round(price + (3.2 * atr), 5),
                "rsi": round(curr['rsi'], 1),
                "reason": " + ".join(reasons)
            }
        elif short_score >= 65:
            return {
                "symbol": clean_sym,
                "signal": "SHORT",
                "ai_score": min(short_score, 99),
                "entry": price,
                "stop_loss": round(price + (1.5 * atr), 5),
                "target": round(price - (3.2 * atr), 5),
                "rsi": round(curr['rsi'], 1),
                "reason": " + ".join(reasons)
            }
    except Exception:
        return None
    return None

@app.get("/api/signals")
def get_live_signals():
    exchange, coins = fetch_top_coins(limit=150)
    results = []
    with ThreadPoolExecutor(max_workers=25) as executor:
        tasks = {executor.submit(robot_brain_scan, exchange, c): c for c in coins}
        for future in as_completed(tasks):
            res = future.result()
            if res:
                results.append(res)
    results.sort(key=lambda x: x['ai_score'], reverse=True)
    return {"total_scanned": len(coins), "signals": results}

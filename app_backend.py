from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import ta

app = FastAPI(title="Super-Brain AI Trading Robot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def fetch_top_coins(limit=500):
    u_byb = "".join(["https://", "api.", "bybit.com", "/v5/market/tickers?category=linear"])
    resp = requests.get(u_byb, timeout=8).json()
    data = resp.get("result", {}).get("list", [])
    usdt_pairs = [
        d for d in data
        if d['symbol'].endswith('USDT') and float(d.get('turnover24h', 0)) > 1000000
    ]
    sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x.get('turnover24h', 0)), reverse=True)
    return [d['symbol'] for d in sorted_pairs[:limit]]

def robot_brain_scan(symbol, interval="15"):
    try:
        u_k = "".join(["https://", "api.", "bybit.com", f"/v5/market/kline?category=linear&symbol={symbol}&interval={interval}&limit=100"])
        candles = requests.get(u_k, timeout=5).json().get("result", {}).get("list", [])
        if not candles or len(candles) < 60:
            return None
        candles.reverse()
        df = pd.DataFrame(candles, columns=['time', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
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

        if prev['low'] < recent_low and curr['close'] > recent_low:
            long_score += 35
            reasons.append("SMC Liquidity Sweep")
        elif prev['high'] > recent_high and curr['close'] < recent_high:
            short_score += 35
            reasons.append("SMC Liquidity Sweep")

        if curr['ema_9'] > curr['ema_21'] > curr['ema_50']:
            long_score += 25
            reasons.append("Bullish EMA Alignment")
        elif curr['ema_9'] < curr['ema_21'] < curr['ema_50']:
            short_score += 25
            reasons.append("Bearish EMA Alignment")

        if 52 <= curr['rsi'] <= 68:
            long_score += 20
            reasons.append("Strong RSI")
        elif 32 <= curr['rsi'] <= 48:
            short_score += 20
            reasons.append("Bearish RSI")

        if curr['volume'] > (curr['vol_avg'] * 1.6):
            long_score += 20
            short_score += 20
            reasons.append("Whale Volume Spike")

        price = curr['close']
        atr = curr['atr']

        if long_score >= 75:
            return {
                "symbol": symbol,
                "signal": "LONG",
                "ai_score": min(long_score, 99),
                "entry": price,
                "stop_loss": round(price - (1.5 * atr), 5),
                "target": round(price + (3.2 * atr), 5),
                "rsi": round(curr['rsi'], 1),
                "reason": " + ".join(reasons)
            }
        elif short_score >= 75:
            return {
                "symbol": symbol,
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
    coins = fetch_top_coins(limit=500)
    results = []
    with ThreadPoolExecutor(max_workers=20) as executor:
        tasks = {executor.submit(robot_brain_scan, c, "15"): c for c in coins}
        for future in as_completed(tasks):
            res = future.result()
            if res:
                results.append(res)
    results.sort(key=lambda x: x['ai_score'], reverse=True)
    return {"total_scanned": len(coins), "signals": results}

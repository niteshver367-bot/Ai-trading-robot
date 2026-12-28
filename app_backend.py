import os
import gc
import time
import pyotp
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime, timedelta
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from SmartApi import SmartConnect
from google import genai
from google.genai import types

torch.set_num_threads(2)
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Railway Environment Variables (Angel One Credentials)
ANGEL_API_KEY = os.environ.get("ANGEL_API_KEY", "")
ANGEL_CLIENT_ID = os.environ.get("ANGEL_CLIENT_ID", "")
ANGEL_PIN = os.environ.get("ANGEL_PIN", "")
ANGEL_TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "")

WEIGHTS_FILE = "unified_pytorch_brain.pt"
STATE = {
    "auto_trade_on": True,
    "live_mode": False,
    "pytorch_gen": 1
}

# ==========================================
# 1. SELF-LEARNING PYTORCH NEURAL ENGINE
# ==========================================
class UnifiedPyTorchBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 48),
            nn.GELU(),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Linear(24, 2)
        )

    def forward(self, x):
        return self.net(x)

pt_model = UnifiedPyTorchBrain()
pt_opt = torch.optim.AdamW(pt_model.parameters(), lr=0.002)
pt_loss = nn.CrossEntropyLoss()
if os.path.exists(WEIGHTS_FILE):
    pt_model.load_state_dict(torch.load(WEIGHTS_FILE, map_location="cpu"))

def pytorch_predict_and_learn(df: pd.DataFrame):
    c_range = (df["High"] - df["Low"]).replace(0, 1e-5)
    body = abs(df["Close"] - df["Open"]) / c_range
    ret = df["Close"].pct_change().fillna(0)
    ema_diff = (df["EMA_9"] - df["EMA_21"]) / df["Close"]
    vwap_diff = (df["Close"] - df["VWAP"]) / df["Close"]
    rsi_norm = (df["RSI"] - 50.0) / 50.0
    vol_r = (df["Volume"] / df["Volume"].rolling(10).mean().replace(0, 1)).fillna(1.0)

    X = np.column_stack([body, ret, ema_diff, vwap_diff, rsi_norm, vol_r]).astype(np.float32)
    y = (df["Close"].shift(-1) > df["Close"]).astype(np.int64).values

    if len(X) > 20:
        pt_model.train()
        pt_opt.zero_grad()
        loss = pt_loss(pt_model(torch.tensor(X[-20:-1])), torch.tensor(y[-20:-1]))
        loss.backward()
        pt_opt.step()
        torch.save(pt_model.state_dict(), WEIGHTS_FILE)
        STATE["pytorch_gen"] += 1

    pt_model.eval()
    with torch.no_grad():
        probs = torch.softmax(pt_model(torch.tensor(X[-1:])), dim=1)[0].numpy()
    gc.collect()
    return round(float(probs[1]) * 100, 1), round(float(probs[0]) * 100, 1)

# ==========================================
# 2. ANGEL ONE (INDIA) + BINANCE (250 CRYPTO)
# ==========================================
smart_api = None

def get_angel():
    global smart_api
    if smart_api is None:
        if not ANGEL_API_KEY or not ANGEL_CLIENT_ID:
            raise Exception("Railway Variables mein Angel One API keys missing hain.")
        obj = SmartConnect(api_key=ANGEL_API_KEY)
        totp = pyotp.TOTP(ANGEL_TOTP_SECRET).now()
        res = obj.generateSession(ANGEL_CLIENT_ID, ANGEL_PIN, totp)
        if res.get("status"):
            smart_api = obj
        else:
            raise Exception(f"Angel Login Error: {res.get('message')}")
    return smart_api

def get_mcx_gold_token():
    try:
        url = "https://angelbroking.com"
        instruments = requests.get(url, timeout=8).json()
        gold_futs = [
            x for x in instruments
            if x.get("exch_seg") == "MCX" and x.get("name") == "GOLD" and x.get("instrumenttype") == "FUTCOM"
        ]
        gold_futs.sort(key=lambda x: datetime.strptime(x["expiry"], "%d%b%Y"))
        if gold_futs:
            return gold_futs[0]["token"]
    except Exception:
        pass
    return "426258"

def fetch_unified_candles(market: str) -> pd.DataFrame:
    market = market.strip().upper()

    # A. TOP 250 CRYPTO COINS (24/7 Live via Binance Public API)
    if market.endswith("USDT"):
        url = f"https://binance.com{market}&interval=5m&limit=80"
        res = requests.get(url, timeout=8).json()
        if not isinstance(res, list) or len(res) < 35:
            return None
        df = pd.DataFrame(res, columns=[
            "OpenTime", "Open", "High", "Low", "Close", "Volume",
            "CT", "QV", "Tr", "TB", "TQ", "Ig"
        ])
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            df[c] = df[c].astype(float)
        df["Datetime"] = pd.to_datetime(df["OpenTime"], unit="ms").astype(str)
        return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]]

    # B. INDIAN MARKETS (NIFTY, BANKNIFTY, MCX GOLD via Angel One)
    api = get_angel()
    if market == "NIFTY":
        exch, token = "NSE", "99926000"
    elif market == "BANKNIFTY":
        exch, token = "NSE", "99926009"
    else:
        exch, token = "MCX", get_mcx_gold_token()

    to_dt = datetime.now()
    from_dt = to_dt - timedelta(days=4)
    res = api.getCandleData({
        "exchange": exch, "symboltoken": token, "interval": "FIVE_MINUTE",
        "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"), "todate": to_dt.strftime("%Y-%m-%d %H:%M")
    })
    if not res.get("status") or not res.get("data"):
        return None
    df = pd.DataFrame(res["data"], columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = df[c].astype(float)
    return df

# ==========================================
# 3. SMC + ANTI-SPIKE SL + PYTORCH ANALYSIS
# ==========================================
def run_unified_scan(market: str, rr_ratio: float = 2.5):
    t0 = time.perf_counter()
    market = market.strip().upper()
    df = fetch_unified_candles(market)
    if df is None or len(df) < 35:
        return None

    df["EMA_9"] = df["Close"].ewm(span=9).mean()
    df["EMA_21"] = df["Close"].ewm(span=21).mean()
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["VWAP"] = (tp * df["Volume"]).cumsum() / df["Volume"].replace(0, 1).cumsum()
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, 1e-5))))
    atr = float((df["High"] - df["Low"]).rolling(14).mean().iloc[-1])

    buy_p, sell_p = pytorch_predict_and_learn(df)

    # Smart Money Concepts (SMC)
    c_range = (df["High"] - df["Low"]).replace(0, 1e-5)
    body = (df["Close"] - df["Open"]).abs()
    decimals = 4 if float(df["Close"].iloc[-1]) < 10 else 2

    supply_hi = round(float(df["High"].tail(30).max()), decimals)
    demand_lo = round(float(df["Low"].tail(30).min()), decimals)
    fib_618 = round(supply_hi - (supply_hi - demand_lo) * 0.618, decimals)

    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    price = round(float(c3["Close"]), decimals)
    last_body_pct = float(body.iloc[-1] / c_range.iloc[-1])

    smc_tag = "Order Block + Fib Retracement"
    if last_body_pct < 0.15 and price >= (supply_hi - atr):
        smc_tag = "Supply Zone Doji (Bearish Reversal)"
    elif (float(c1["Close"]) < float(c1["Open"]) and
          float(body.iloc[-2] / c_range.iloc[-2]) < 0.30 and
          float(c3["Close"]) > float(c3["Open"])):
        smc_tag = "Morning Star at Demand/Fib (Bullish)"
    elif float(c3["Low"]) > float(c1["High"]):
        smc_tag = "Bullish FVG + BOS Confirmed"
    elif float(c3["High"]) < float(c1["Low"]):
        smc_tag = "Bearish FVG + BOS Confirmed"

    currency = "$" if market.endswith("USDT") else "₹"
    signal, soft_sl, hard_sl, target = "WAIT (NO SETUP)", 0.0, 0.0, 0.0

    if buy_p >= 60.0 and "Bearish" not in smc_tag:
        signal = "A+ BUY"
        soft_sl = round(price - (1.0 * atr), decimals)
        hard_sl = round(price - (1.5 * atr), decimals)
        target = round(price + (1.5 * atr * rr_ratio), decimals)
    elif sell_p >= 60.0 and "Bullish" not in smc_tag:
        signal = "A+ SELL"
        soft_sl = round(price + (1.0 * atr), decimals)
        hard_sl = round(price + (1.5 * atr), decimals)
        target = round(price - (1.5 * atr * rr_ratio), decimals)

    recent = df.tail(35)
    candles = [{
        "time": str(r["Datetime"])[11:16],
        "open": round(float(r["Open"]), decimals),
        "high": round(float(r["High"]), decimals),
        "low": round(float(r["Low"]), decimals),
        "close": round(float(r["Close"]), decimals)
    } for _, r in recent.iterrows()]

    return {
        "market": market, "currency": currency,
        "signal": signal, "buy_prob": buy_p, "sell_prob": sell_p,
        "smc_pattern": smc_tag, "supply": supply_hi, "demand": demand_lo,
        "fib_618": fib_618, "entry": price,
        "soft_sl": soft_sl, "hard_sl": hard_sl, "target": target,
        "pytorch_gen": STATE["pytorch_gen"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "candles": candles
    }

# ==========================================
# 4. API ROUTES
# ==========================================
class ScanReq(BaseModel):
    market: str
    gemini_key: str = ""

class ChatReq(BaseModel):
    message: str
    market: str
    market_data: dict
    gemini_key: str = ""

class ToggleReq(BaseModel):
    auto_trade_on: bool
    live_mode: bool

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/toggle")
async def toggle_bot(req: ToggleReq):
    STATE["auto_trade_on"] = req.auto_trade_on
    STATE["live_mode"] = req.live_mode
    return {"status": "OK", "state": STATE}

@app.get("/api/all-markets")
async def get_unified_market_list():
    indian = ["NIFTY", "BANKNIFTY", "GOLD"]
    try:
        res = requests.get("https://binance.com", timeout=10).json()
        usdt = [
            x for x in res
            if x["symbol"].endswith("USDT") and not any(k in x["symbol"] for k in ["UPUSDT", "DOWNUSDT", "USDC", "FDUSD"])
        ]
        usdt.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
        crypto_250 = [x["symbol"] for x in usdt[:250]]
        return {"markets": indian + crypto_250, "total": len(indian) + len(crypto_250)}
    except Exception:
        return {"markets": indian + ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT"], "total": 10}

@app.post("/api/scan")
async def scan(req: ScanReq):
    try:
        data = run_unified_scan(req.market)
        if not data:
            return JSONResponse({"error": f"{req.market} ka data load nahi hua. Market hours ya API keys check karein."}, status_code=500)

        reply = "⚠️ Top bar mein Gemini API Key dalein taaki Hinglish AI Mentor live guide kare."
        if req.gemini_key:
            client = genai.Client(api_key=req.gemini_key)
            c = data["currency"]
            prompt = (
                f"Market: {data['market']} | Signal: {data['signal']} | SMC: {data['smc_pattern']} | "
                f"PyTorch Buy/Sell: {data['buy_prob']}%/{data['sell_prob']}% | "
                f"Entry: {c}{data['entry']} | Soft-SL: {c}{data['soft_sl']} | Hard-SL: {c}{data['hard_sl']} | Target: {c}{data['target']}. "
                f"Simple Hinglish mein 3 chhote points mein SMC analysis aur trade plan batao."
            )
            res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            reply = res.text

        return {"ai1": data, "ai2": reply}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/chat")
async def chat(req: ChatReq):
    if not req.gemini_key:
        return {"reply": "⚠️ Pehle top bar mein apni Gemini API Key dalein."}
    client = genai.Client(api_key=req.gemini_key)
    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Market: {req.market} | SMC Data: {req.market_data} | User: {req.message}",
        config=types.GenerateContentConfig(
            system_instruction="Tum Indian Stock Market (Nifty/BankNifty/Gold) aur 250 Crypto Coins ke SMC expert AI Co-Pilot ho. Bilkul insaan ki tarah simple Hinglish mein seedha jawab do."
        )
    )
    return {"reply": res.text}

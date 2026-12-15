import time
import requests
import MetaTrader5 as mt5
import pandas as pd

API_URL = "http://localhost:8150/evaluate"
API_KEY = "my-secret-bridge-key"
MAGIC = 880011
LOT_SIZE = 0.01

if not mt5.initialize():
    raise RuntimeError(f"MT5 failed to start: {mt5.last_error()}")

# Auto-discover the exact Gold symbol name on this broker server
all_symbols = mt5.symbols_get()
gold_matches = [
    s.name for s in (all_symbols or [])
    if "XAUUSD" in s.name.upper() or "GOLD" in s.name.upper()
]

if not gold_matches:
    raise RuntimeError("No Gold symbols found on this broker server.")

SYMBOL = "XAUUSD" if "XAUUSD" in gold_matches else sorted(gold_matches, key=len)[0]
if not mt5.symbol_select(SYMBOL, True):
    raise RuntimeError(f"Failed to select symbol {SYMBOL} in Market Watch.")

print(f"Connected to MT5. Found Gold symbols: {gold_matches}")
print(f"Streaming {SYMBOL} to FastAPI at {API_URL}...")

while True:
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 60)
        tick = mt5.symbol_info_tick(SYMBOL)

        if rates is None or len(rates) < 50 or tick is None:
            print("Waiting for market ticks/candles...")
            time.sleep(5)
            continue

        df = pd.DataFrame(rates)
        ema50 = float(df["close"].ewm(span=50, adjust=False).mean().iloc[-2])
        atr = float((df["high"] - df["low"]).rolling(14).mean().iloc[-2])

        response = requests.post(
            API_URL,
            headers={"x-api-key": API_KEY},
            json={
                "bid": float(tick.bid),
                "ask": float(tick.ask),
                "ema50": ema50,
                "atr": atr,
            },
            timeout=5,
        )
        res = response.json()

        # Check existing open positions managed by this bot
        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]

        if res.get("action") == "BUY" and len(positions) == 0:
            order_request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": LOT_SIZE,
                "type": mt5.ORDER_TYPE_BUY,
                "price": float(tick.ask),
                "sl": float(res["sl"]),
                "tp": float(res["tp"]),
                "deviation": 20,
                "magic": MAGIC,
                "comment": "AI_XAUUSD",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            order_res = mt5.order_send(order_request)
            print("Order executed:", order_res)

        print(f"[{SYMBOL}] Bid: {tick.bid} | Ask: {tick.ask} | Decision: {res}")

    except Exception as e:
        print("Bridge loop error:", e)

    time.sleep(10)
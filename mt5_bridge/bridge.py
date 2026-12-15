import time
import requests
import MetaTrader5 as mt5
import pandas as pd

API_URL = "http://localhost:8150/evaluate"
API_KEY = "my-secret-bridge-key"
SYMBOL = "XAUUSDc"
MAGIC = 880011

if not mt5.initialize():
    raise RuntimeError(f"MT5 failed to start: {mt5.last_error()}")

if not mt5.symbol_select(SYMBOL, True):
    raise RuntimeError(f"Symbol {SYMBOL} not found in Market Watch")

print(f"Connected to MT5. Streaming {SYMBOL} to FastAPI...")

while True:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 60)
    tick = mt5.symbol_info_tick(SYMBOL)

    if rates is None or tick is None:
        print("Waiting for market ticks...")
        time.sleep(5)
        continue

    df = pd.DataFrame(rates)
    ema50 = float(df["close"].ewm(span=50, adjust=False).mean().iloc[-2])
    atr = float((df["high"] - df["low"]).rolling(14).mean().iloc[-2])

    res = requests.post(
        API_URL,
        headers={"x-api-key": API_KEY},
        json={"bid": tick.bid, "ask": tick.ask, "ema50": ema50, "atr": atr},
        timeout=5,
    ).json()

    positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]
    if res.get("action") == "BUY" and len(positions) == 0:
        order_res = mt5.order_send({
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": 0.01,
            "type": mt5.ORDER_TYPE_BUY,
            "price": tick.ask,
            "sl": res["sl"],
            "tp": res["tp"],
            "deviation": 20,
            "magic": MAGIC,
            "comment": "AI_XAUUSD",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        })
        print("Order executed:", order_res)

    print(f"Bid: {tick.bid} | Ask: {tick.ask} | Decision: {res}")
    time.sleep(10)
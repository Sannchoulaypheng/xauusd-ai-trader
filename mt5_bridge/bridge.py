import time
from datetime import datetime
import requests
import MetaTrader5 as mt5
import pandas as pd

BASE_URL = "http://localhost:8150"
API_KEY = "my-secret-bridge-key"
MAGIC = 880011

if not mt5.initialize():
    raise RuntimeError(f"MT5 failed to start: {mt5.last_error()}")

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

# Sync 500 historical M15 candles to train the XGBoost model & power real backtesting
hist_rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 500)
if hist_rates is not None and len(hist_rates) >= 150:
    bars_payload = [
        {
            "time": datetime.utcfromtimestamp(int(r["time"])).strftime("%m-%d %H:%M"),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
        }
        for r in hist_rates
    ]
    try:
        sync_res = requests.post(
            f"{BASE_URL}/sync-history",
            headers={"x-api-key": API_KEY},
            json={"bars": bars_payload},
            timeout=15,
        ).json()
        print("Synced MT5 History & Trained XGBoost:", sync_res)
    except Exception as e:
        print("History sync warning:", e)

print(f"Streaming {SYMBOL} ML features + Account Telemetry to FastAPI...")

while True:
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M15, 0, 80)
        tick = mt5.symbol_info_tick(SYMBOL)
        acc = mt5.account_info()

        if rates is None or len(rates) < 55 or tick is None:
            print("Waiting for market ticks/candles...")
            time.sleep(5)
            continue

        df = pd.DataFrame(rates)
        ema20 = float(df["close"].ewm(span=20, adjust=False).mean().iloc[-2])
        ema50 = float(df["close"].ewm(span=50, adjust=False).mean().iloc[-2])
        atr = float((df["high"] - df["low"]).rolling(14).mean().iloc[-2])

        # RSI(14)
        delta = df["close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean().iloc[-2]
        loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-2]
        rsi = float(100 - (100 / (1 + (gain / (loss if loss > 0 else 1e-6)))))

        # MACD Histogram
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_hist = float((macd - macd.ewm(span=9, adjust=False).mean()).iloc[-2])

        # 3-bar Momentum
        momentum = float(df["close"].diff(3).iloc[-2])

        positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]

        payload = {
            "bid": float(tick.bid),
            "ask": float(tick.ask),
            "ema20": ema20,
            "ema50": ema50,
            "atr": atr,
            "rsi": rsi,
            "macd_hist": macd_hist,
            "momentum": momentum,
            "login": int(acc.login) if acc else 0,
            "balance": float(acc.balance) if acc else 10000.0,
            "equity": float(acc.equity) if acc else 10000.0,
            "margin": float(acc.margin) if acc else 0.0,
            "free_margin": float(acc.margin_free) if acc else 10000.0,
            "profit": float(acc.profit) if acc else 0.0,
            "open_positions": len(positions),
            "currency": acc.currency if acc else "USD",
        }

        res = requests.post(
            f"{BASE_URL}/evaluate",
            headers={"x-api-key": API_KEY},
            json=payload,
            timeout=5,
        ).json()

        action = res.get("action")
        lot_size = float(res.get("lot_size", 0.01))

        if action in ("BUY", "SELL") and len(positions) == 0:
            order_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
            exec_price = float(tick.ask) if action == "BUY" else float(tick.bid)
            order_request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": lot_size,
                "type": order_type,
                "price": exec_price,
                "sl": float(res["sl"]),
                "tp": float(res["tp"]),
                "deviation": 20,
                "magic": MAGIC,
                "comment": f"XGB_{action}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            order_res = mt5.order_send(order_request)
            print(f"XGBoost {action} Order executed:", order_res)

        print(
            f"[{SYMBOL}] Ask:{tick.ask} | RSI:{rsi:.1f} | Signal:{action} "
            f"({int(res.get('confidence', 0)*100)}%) | {res.get('reason')}"
        )

    except Exception as e:
        print("Bridge loop error:", e)

    time.sleep(8)
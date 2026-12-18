import time
from datetime import datetime
import requests
import MetaTrader5 as mt5
import pandas as pd

BASE_URL = "http://localhost:8150"
API_KEY = "my-secret-bridge-key"
MAGIC = 880011
KNOWN_MODES = ("NORMAL", "AGGRESSIVE", "SNIPER", "NEWS", "ULTIMATE")

def count_positions_by_mode(positions):
    counts = {m: 0 for m in KNOWN_MODES}
    for p in positions:
        comment_upper = str(getattr(p, "comment", "") or "").upper()
        for mode in KNOWN_MODES:
            if mode in comment_upper or comment_upper.startswith(mode[:6]):
                counts[mode] += 1
                break
    return counts

def serialize_positions(positions):
    serialized = []
    for p in positions:
        pos_type = "BUY" if getattr(p, "type", 0) == mt5.POSITION_TYPE_BUY else "SELL"
        serialized.append({
            "ticket": int(getattr(p, "ticket", 0)),
            "type": pos_type,
            "volume": round(float(getattr(p, "volume", 0.0)), 2),
            "price_open": round(float(getattr(p, "price_open", 0.0)), 2),
            "sl": round(float(getattr(p, "sl", 0.0)), 2),
            "tp": round(float(getattr(p, "tp", 0.0)), 2),
            "profit": round(float(getattr(p, "profit", 0.0)), 2),
            "comment": str(getattr(p, "comment", "") or ""),
        })
    return serialized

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
            "timestamp": int(r["time"]),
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
        print("Synced MT5 History & Trained Ensemble:", sync_res)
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

        all_symbol_positions = list(mt5.positions_get(symbol=SYMBOL) or [])
        positions = [p for p in all_symbol_positions if p.magic == MAGIC]
        positions_by_mode = count_positions_by_mode(positions)
        open_positions_payload = serialize_positions(all_symbol_positions)
        latest_bars_payload = [
            {
                "timestamp": int(r["time"]),
                "time": datetime.utcfromtimestamp(int(r["time"])).strftime("%m-%d %H:%M"),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
            }
            for r in rates[-3:]
        ]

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
            "open_positions": open_positions_payload,
            "open_positions_count": len(positions),
            "open_positions_by_mode": positions_by_mode,
            "latest_bars": latest_bars_payload,
            "currency": acc.currency if acc else "USD",
        }

        res = requests.post(
            f"{BASE_URL}/evaluate",
            headers={"x-api-key": API_KEY},
            json=payload,
            timeout=5,
        ).json()

        action = res.get("action")
        ai_mode = res.get("ai_mode", "NORMAL")
        active_modes = res.get("active_modes") or ([ai_mode] if ai_mode != "OFF" else [])
        lot_size = float(res.get("lot_size", 0.01))
        orders_to_open = int(res.get("orders_to_open", 0))

        # Execute any queued manual web orders immediately (even if kill_switch is active)
        manual_orders = res.get("manual_orders", [])
        for order in manual_orders:
            m_action = str(order.get("action", "")).upper()
            if m_action not in ("BUY", "SELL"):
                continue

            live_tick = mt5.symbol_info_tick(SYMBOL) or tick
            m_lot = float(order.get("lot_size", lot_size))
            m_sl_val = float(order.get("sl_value", 10.0))
            m_tp_val = float(order.get("tp_value", 20.0))
            m_risk_mode = order.get("risk_mode", "FIXED_USD")

            sl_dist = (m_sl_val * atr) if m_risk_mode == "ATR" else m_sl_val
            tp_dist = (m_tp_val * atr) if m_risk_mode == "ATR" else m_tp_val

            if m_action == "BUY":
                m_order_type = mt5.ORDER_TYPE_BUY
                m_exec_price = float(live_tick.ask)
                m_sl = round(m_exec_price - sl_dist, 2)
                m_tp = round(m_exec_price + tp_dist, 2)
            else:
                m_order_type = mt5.ORDER_TYPE_SELL
                m_exec_price = float(live_tick.bid)
                m_sl = round(m_exec_price + sl_dist, 2)
                m_tp = round(m_exec_price - tp_dist, 2)

            manual_request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": m_lot,
                "type": m_order_type,
                "price": m_exec_price,
                "sl": m_sl,
                "tp": m_tp,
                "deviation": 20,
                "magic": MAGIC,
                "comment": "MANUAL_WEB",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            manual_res = mt5.order_send(manual_request)
            retcode = getattr(manual_res, "retcode", None)
            comment = getattr(manual_res, "comment", "")
            print(
                f">>> [MANUAL_WEB] {m_action} {m_lot} lot @ {m_exec_price:.2f} "
                f"(SL:{m_sl:.2f} TP:{m_tp:.2f}) | retcode={retcode} ({comment}) | {manual_res}"
            )

        if manual_orders:
            positions = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]

        # Multi-AI execution: iterate every order signal returned in orders_to_execute
        orders_to_execute = res.get("orders_to_execute", [])
        if not orders_to_execute and "orders_to_execute" not in res and action in ("BUY", "SELL") and orders_to_open >= 1:
            orders_to_execute = [{
                "mode": ai_mode,
                "action": action,
                "orders_to_open": orders_to_open,
                "sl": float(res.get("sl", 0.0)),
                "tp": float(res.get("tp", 0.0)),
                "lot_size": lot_size,
                "comment": ai_mode,
                "signal_reason": res.get("reason", ""),
            }]

        for order_spec in orders_to_execute:
            m_action = str(order_spec.get("action", "")).upper()
            m_count = int(order_spec.get("orders_to_open", 0))
            if m_action not in ("BUY", "SELL") or m_count < 1:
                continue

            raw_mode = str(order_spec.get("mode") or order_spec.get("comment") or ai_mode).upper()
            mode_tag = raw_mode.replace("[", "").replace("]", "").strip() or "AI"
            m_lot = float(order_spec.get("lot_size", lot_size))
            order_type = mt5.ORDER_TYPE_BUY if m_action == "BUY" else mt5.ORDER_TYPE_SELL
            base_ref_price = float(tick.ask) if m_action == "BUY" else float(tick.bid)
            res_sl = float(order_spec.get("sl", 0.0))
            res_tp = float(order_spec.get("tp", 0.0))
            sl_dist = abs(base_ref_price - res_sl) if res_sl > 0 else 0.0
            tp_dist = abs(res_tp - base_ref_price) if res_tp > 0 else 0.0

            opened_tickets = []
            for idx in range(1, m_count + 1):
                live_tick = mt5.symbol_info_tick(SYMBOL) or tick
                exec_price = float(live_tick.ask) if m_action == "BUY" else float(live_tick.bid)
                if m_action == "BUY":
                    exec_sl = round(exec_price - sl_dist, 2) if sl_dist > 0 else 0.0
                    exec_tp = round(exec_price + tp_dist, 2) if tp_dist > 0 else 0.0
                else:
                    exec_sl = round(exec_price + sl_dist, 2) if sl_dist > 0 else 0.0
                    exec_tp = round(exec_price - tp_dist, 2) if tp_dist > 0 else 0.0

                ai_comment = f"{mode_tag}_{m_action}_{idx}"[:31]
                order_request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": SYMBOL,
                    "volume": m_lot,
                    "type": order_type,
                    "price": exec_price,
                    "sl": exec_sl,
                    "tp": exec_tp,
                    "deviation": 20,
                    "magic": MAGIC,
                    "comment": ai_comment,
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                order_res = mt5.order_send(order_request)
                retcode = getattr(order_res, "retcode", None)
                ticket = getattr(order_res, "order", None) or getattr(order_res, "deal", None)
                if retcode == mt5.TRADE_RETCODE_DONE:
                    opened_tickets.append(ticket)
                print(
                    f"  [{mode_tag}] Order {idx}/{m_count} {m_action} @ {exec_price:.2f} "
                    f"(SL:{exec_sl:.2f} TP:{exec_tp:.2f}) | comment={ai_comment} | ticket={ticket} | retcode={retcode}"
                )
                if idx < m_count:
                    time.sleep(0.2)

            print(
                f"[{mode_tag}] Opened {len(opened_tickets)}/{m_count} {m_action} positions "
                f"(tickets: {opened_tickets}) | {order_spec.get('signal_reason', '')}"
            )

        modes_label = " + ".join(active_modes) if active_modes else "OFF"
        print(
            f"[{SYMBOL} | {modes_label}] Ask:{tick.ask} | Open:{len(positions)} | RSI:{rsi:.1f} | "
            f"Signal:{action} (x{orders_to_open}) ({int(res.get('confidence', 0)*100)}%) | {res.get('reason')}"
        )

    except Exception as e:
        print("Bridge loop error:", e)

    time.sleep(8)
import os
import time
from collections import deque
from datetime import datetime, timedelta
import requests
import MetaTrader5 as mt5
import pandas as pd

BASE_URL = "http://localhost:8150"
API_KEY = "my-secret-bridge-key"
MT5_SYMBOL = os.getenv("MT5_SYMBOL", "XAUUSDc")
MAGIC = 880011
KNOWN_MODES = ("NORMAL", "AGGRESSIVE", "SNIPER", "NEWS", "ULTIMATE", "PULLBACK", "TICK_SCALP")

# TICK_SCALP Fast-Cut & Break-Even Configuration (USD price move)
TICK_SL_MOVE = float(os.getenv("TICK_SL_MOVE", "2.80"))
TICK_TP_MOVE = float(os.getenv("TICK_TP_MOVE", "2.00"))
TICK_BE_TRIGGER = float(os.getenv("TICK_BE_TRIGGER", "1.20"))
TICK_BE_LOCK = float(os.getenv("TICK_BE_LOCK", "0.40"))
TICK_FLIP_MIN_MOVE = float(os.getenv("TICK_FLIP_MIN_MOVE", "0.60"))

# SNIPER Default Move & Break-Even Configuration (USD price move)
SNIPER_SL_MOVE = float(os.getenv("SNIPER_SL_MOVE", "4.00"))
SNIPER_TP_MOVE = float(os.getenv("SNIPER_TP_MOVE", "6.00"))
SNIPER_BE_TRIGGER = float(os.getenv("SNIPER_BE_TRIGGER", "2.00"))
SNIPER_BE_LOCK = float(os.getenv("SNIPER_BE_LOCK", "0.40"))

# Rolling window of the last 30 live ticks: (timestamp, bid, ask)
tick_window = deque(maxlen=30)
last_recorded_tick_msc = 0
synced_closed_tickets = set()

def compute_m5_atr(symbol):
    try:
        m5_rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 30)
        if m5_rates is None or len(m5_rates) < 15:
            return 0.0
        m5_df = pd.DataFrame(m5_rates)
        atr_series = (m5_df["high"] - m5_df["low"]).rolling(14).mean().dropna()
        if len(atr_series) >= 2:
            return round(float(atr_series.iloc[-2]), 4)
        if len(atr_series) == 1:
            return round(float(atr_series.iloc[-1]), 4)
    except Exception:
        pass
    return 0.0

def send_feedback_open(
    ticket,
    symbol,
    mode,
    direction,
    entry_price,
    spread,
    m15_rsi,
    m15_atr,
    m5_atr,
    tick_metrics,
    xgb_prob,
    ema20=None,
    ema50=None,
    macd_hist=None,
    momentum=None,
):
    if not ticket:
        return
    now_utc = datetime.utcnow()
    fb_payload = {
        "ticket": int(ticket),
        "symbol": symbol,
        "mode": str(mode).upper(),
        "direction": str(direction).upper(),
        "entry_price": round(float(entry_price), 2),
        "spread": round(float(spread), 4),
        "m15_rsi": round(float(m15_rsi), 2),
        "m15_atr": round(float(m15_atr), 4),
        "m5_atr": round(float(m5_atr), 4),
        "buy_pressure_ratio": round(float(tick_metrics.get("buy_pressure_ratio", 0.0)), 4),
        "sell_pressure_ratio": round(float(tick_metrics.get("sell_pressure_ratio", 0.0)), 4),
        "tick_velocity": round(float(tick_metrics.get("tick_velocity", 0.0)), 3),
        "xgb_prob": round(float(xgb_prob), 4) if xgb_prob is not None else None,
        "hour_of_day": now_utc.hour,
        "opened_at": now_utc.isoformat() + "Z",
        "ema20": round(float(ema20), 4) if ema20 is not None else None,
        "ema50": round(float(ema50), 4) if ema50 is not None else None,
        "macd_hist": round(float(macd_hist), 5) if macd_hist is not None else None,
        "momentum": round(float(momentum), 4) if momentum is not None else None,
    }
    try:
        r = requests.post(
            f"{BASE_URL}/feedback/open",
            headers={"x-api-key": API_KEY},
            json=fb_payload,
            timeout=5,
        )
        if r.status_code != 200:
            print(f"  [FEEDBACK OPEN WARN] ticket={ticket} HTTP {r.status_code}: {r.text[:160]}")
    except Exception as e:
        print(f"  [FEEDBACK OPEN WARN] ticket={ticket}: {e}")

def sync_closed_deals(symbol, open_positions):
    """Scan recently closed MT5 deals and report exit_price + profit to POST /feedback/close."""
    try:
        # Wide window handles broker server timezone offsets (UTC-12 to UTC+14)
        date_from = datetime.now() - timedelta(days=2)
        date_to = datetime.now() + timedelta(days=1)
        deals = mt5.history_deals_get(date_from, date_to)
        if not deals:
            return

        open_tickets = {int(getattr(p, "ticket", 0) or 0) for p in (open_positions or [])}
        closed_by_pos = {}
        out_entries = {
            mt5.DEAL_ENTRY_OUT,
            getattr(mt5, "DEAL_ENTRY_OUT_BY", 3),
            getattr(mt5, "DEAL_ENTRY_INOUT", 2),
        }

        for d in deals:
            if getattr(d, "symbol", "") != symbol:
                continue
            if getattr(d, "entry", -1) not in out_entries:
                continue
            pos_id = int(getattr(d, "position_id", 0) or getattr(d, "order", 0) or getattr(d, "ticket", 0))
            if pos_id <= 0 or pos_id in open_tickets or pos_id in synced_closed_tickets:
                continue

            deal_pnl = (
                float(getattr(d, "profit", 0.0) or 0.0)
                + float(getattr(d, "swap", 0.0) or 0.0)
                + float(getattr(d, "commission", 0.0) or 0.0)
            )
            deal_time = int(getattr(d, "time", 0) or 0)
            deal_price = float(getattr(d, "price", 0.0) or 0.0)

            agg = closed_by_pos.get(pos_id)
            if agg is None:
                closed_by_pos[pos_id] = {
                    "profit": deal_pnl,
                    "exit_price": deal_price,
                    "time": deal_time,
                }
            else:
                agg["profit"] += deal_pnl
                if deal_time >= agg["time"]:
                    agg["time"] = deal_time
                    agg["exit_price"] = deal_price

        for pos_id, info in closed_by_pos.items():
            closed_iso = (
                datetime.utcfromtimestamp(info["time"]).isoformat() + "Z"
                if info["time"] > 0
                else datetime.utcnow().isoformat() + "Z"
            )
            r = requests.post(
                f"{BASE_URL}/feedback/close",
                headers={"x-api-key": API_KEY},
                json={
                    "ticket": pos_id,
                    "exit_price": round(info["exit_price"], 2),
                    "profit": round(info["profit"], 2),
                    "closed_at": closed_iso,
                },
                timeout=5,
            )
            if r.status_code == 200:
                synced_closed_tickets.add(pos_id)
                data = r.json()
                if data.get("status") == "closed":
                    outcome_lbl = "WIN" if data.get("outcome") == 1 else "LOSS"
                    print(
                        f"  >>> [FEEDBACK CLOSE] #{pos_id} [{data.get('mode')}] "
                        f"exit={info['exit_price']:.2f} profit={info['profit']:+.2f} -> {outcome_lbl}"
                    )
                    cds = data.get("mode_cooldowns") or {}
                    if data.get("mode") in cds:
                        print(f"  >>> [COOLDOWN] {cds[data.get('mode')].get('reason')}")
    except Exception as e:
        print("  [FEEDBACK CLOSE WARN]", e)

def record_live_tick(tick, force=False):
    global last_recorded_tick_msc
    if tick is None:
        return
    t_msc = int(getattr(tick, "time_msc", 0) or 0)
    bid = float(tick.bid)
    ask = float(tick.ask)
    if not force and tick_window:
        prev_bid, prev_ask = tick_window[-1][1], tick_window[-1][2]
        if t_msc == last_recorded_tick_msc and bid == prev_bid and ask == prev_ask:
            return
    last_recorded_tick_msc = t_msc
    tick_window.append((time.time(), bid, ask))

def compute_tick_metrics():
    now_ts = time.time()
    n = len(tick_window)
    if n < 2:
        return {
            "tick_velocity": 0.0,
            "buy_pressure_ratio": 0.0,
            "sell_pressure_ratio": 0.0,
            "tick_net_move": 0.0,
        }

    recent_10s = [t for t in tick_window if (now_ts - t[0]) <= 10.0]
    if len(recent_10s) >= 2:
        elapsed = max(now_ts - recent_10s[0][0], 1.0)
        tick_velocity = round(len(recent_10s) / elapsed, 2)
    else:
        total_elapsed = max(now_ts - tick_window[0][0], 1.0)
        tick_velocity = round(n / total_elapsed, 2)

    ask_ups = 0
    bid_downs = 0
    steps = n - 1
    for i in range(1, n):
        if tick_window[i][2] > tick_window[i - 1][2]:
            ask_ups += 1
        if tick_window[i][1] < tick_window[i - 1][1]:
            bid_downs += 1

    buy_pressure_ratio = round(ask_ups / steps, 3) if steps > 0 else 0.0
    sell_pressure_ratio = round(bid_downs / steps, 3) if steps > 0 else 0.0

    oldest_mid = (tick_window[0][1] + tick_window[0][2]) / 2.0
    latest_mid = (tick_window[-1][1] + tick_window[-1][2]) / 2.0
    tick_net_move = round(latest_mid - oldest_mid, 2)

    return {
        "tick_velocity": tick_velocity,
        "buy_pressure_ratio": buy_pressure_ratio,
        "sell_pressure_ratio": sell_pressure_ratio,
        "tick_net_move": tick_net_move,
    }

def close_position_market(pos, symbol, live_tick, close_comment):
    is_buy = (pos.type == mt5.POSITION_TYPE_BUY)
    close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
    close_price = float(live_tick.bid) if is_buy else float(live_tick.ask)
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "position": int(pos.ticket),
        "volume": float(pos.volume),
        "type": close_type,
        "price": close_price,
        "deviation": 25,
        "magic": MAGIC,
        "comment": close_comment[:31],
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    res = mt5.order_send(req)
    return res, close_price

def manage_tick_scalp_positions(symbol, positions, tick, tick_metrics):
    buy_p = float(tick_metrics.get("buy_pressure_ratio", 0.0))
    sell_p = float(tick_metrics.get("sell_pressure_ratio", 0.0))
    closed_any = False

    for p in positions:
        comment_str = str(getattr(p, "comment", "") or "").strip()
        comment_upper = comment_str.upper()
        is_tick_scalp = (comment_str == "TICK_SCALP" or comment_upper.startswith("TICK_SCALP"))
        is_sniper = (comment_str == "SNIPER" or comment_upper.startswith("SNIPER"))
        if not is_tick_scalp and not is_sniper:
            continue

        live_tick = mt5.symbol_info_tick(symbol) or tick
        if live_tick is None:
            continue

        is_buy = (p.type == mt5.POSITION_TYPE_BUY)
        entry = float(p.price_open)
        cur_price = float(live_tick.bid) if is_buy else float(live_tick.ask)
        profit_move = (cur_price - entry) if is_buy else (entry - cur_price)
        cur_sl = float(getattr(p, "sl", 0.0) or 0.0)
        cur_tp = float(getattr(p, "tp", 0.0) or 0.0)

        # SNIPER Break-Even Lock (>= $2.00 move -> move SL to entry +/- $0.40)
        if is_sniper:
            if profit_move >= SNIPER_BE_TRIGGER:
                target_sl = round(entry + SNIPER_BE_LOCK, 2) if is_buy else round(entry - SNIPER_BE_LOCK, 2)
                needs_be = (cur_sl == 0.0 or cur_sl < target_sl - 0.01) if is_buy else (cur_sl == 0.0 or cur_sl > target_sl + 0.01)
                if needs_be:
                    mod_req = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "symbol": symbol,
                        "position": int(p.ticket),
                        "sl": target_sl,
                        "tp": cur_tp,
                    }
                    mod_res = mt5.order_send(mod_req)
                    retcode = getattr(mod_res, "retcode", None)
                    print(
                        f"  >>> [SNIPER BE-LOCK] #{p.ticket} SL moved {cur_sl:.2f} -> {target_sl:.2f} "
                        f"(move +${profit_move:.2f} >= ${SNIPER_BE_TRIGGER:.2f}) | retcode={retcode}"
                    )
            continue

        # 1) Profit Fast-Cut (>= $2.00 move in profit)
        if profit_move >= TICK_TP_MOVE:
            res, c_price = close_position_market(p, symbol, live_tick, "TICK_FAST_CUT")
            retcode = getattr(res, "retcode", None)
            print(
                f"  >>> [TICK_SCALP FAST-CUT] Closed #{p.ticket} {'BUY' if is_buy else 'SELL'} "
                f"@ {c_price:.2f} (move +${profit_move:.2f} >= ${TICK_TP_MOVE:.2f}) | retcode={retcode}"
            )
            closed_any = True
            continue

        # 2) Momentum-Flip Cut (positive profit above spread >= $0.60 + sharp reversal >= 70%)
        pressure_reversed = (sell_p >= 0.70) if is_buy else (buy_p >= 0.70)
        if profit_move >= TICK_FLIP_MIN_MOVE and float(getattr(p, "profit", 0.0) or 0.0) > 0 and pressure_reversed:
            res, c_price = close_position_market(p, symbol, live_tick, "TICK_FLIP_CUT")
            retcode = getattr(res, "retcode", None)
            rev_val = sell_p if is_buy else buy_p
            print(
                f"  >>> [TICK_SCALP FLIP-CUT] Banked #{p.ticket} {'BUY' if is_buy else 'SELL'} "
                f"@ {c_price:.2f} (move +${profit_move:.2f}, revP={int(rev_val*100)}%) | retcode={retcode}"
            )
            closed_any = True
            continue

        # 3) Break-Even Lock (>= $1.20 move -> move SL to entry +/- $0.40 to cover spread)
        if profit_move >= TICK_BE_TRIGGER:
            target_sl = round(entry + TICK_BE_LOCK, 2) if is_buy else round(entry - TICK_BE_LOCK, 2)
            needs_be = (cur_sl == 0.0 or cur_sl < target_sl - 0.01) if is_buy else (cur_sl == 0.0 or cur_sl > target_sl + 0.01)
            if needs_be:
                mod_req = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "symbol": symbol,
                    "position": int(p.ticket),
                    "sl": target_sl,
                    "tp": cur_tp,
                }
                mod_res = mt5.order_send(mod_req)
                retcode = getattr(mod_res, "retcode", None)
                print(
                    f"  >>> [TICK_SCALP BE-LOCK] #{p.ticket} SL moved {cur_sl:.2f} -> {target_sl:.2f} "
                    f"(move +${profit_move:.2f} >= ${TICK_BE_TRIGGER:.2f}) | retcode={retcode}"
                )

    return closed_any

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
all_symbol_names = [s.name for s in (all_symbols or [])]
gold_matches = [
    name for name in all_symbol_names
    if "XAUUSD" in name.upper() or "GOLD" in name.upper()
]

if not gold_matches:
    raise RuntimeError("No Gold symbols found on this broker server.")

if MT5_SYMBOL in all_symbol_names:
    SYMBOL = MT5_SYMBOL
else:
    ci_match = next((n for n in all_symbol_names if n.upper() == MT5_SYMBOL.upper()), None)
    SYMBOL = ci_match or ("XAUUSD" if "XAUUSD" in gold_matches else sorted(gold_matches, key=len)[0])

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

        # Record live tick into 30-tick rolling window & compute real-time order-flow metrics
        record_live_tick(tick, force=(len(tick_window) == 0))
        tick_metrics = compute_tick_metrics()

        all_symbol_positions = list(mt5.positions_get(symbol=SYMBOL) or [])
        if manage_tick_scalp_positions(SYMBOL, all_symbol_positions, tick, tick_metrics):
            all_symbol_positions = list(mt5.positions_get(symbol=SYMBOL) or [])

        # Sync any recently closed deals to PostgreSQL trade_feedback
        sync_closed_deals(SYMBOL, all_symbol_positions)

        df = pd.DataFrame(rates)
        ema20 = float(df["close"].ewm(span=20, adjust=False).mean().iloc[-2])
        ema50 = float(df["close"].ewm(span=50, adjust=False).mean().iloc[-2])
        atr = float((df["high"] - df["low"]).rolling(14).mean().iloc[-2])
        m5_atr = compute_m5_atr(SYMBOL)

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
            "symbol": SYMBOL,
            "bid": float(tick.bid),
            "ask": float(tick.ask),
            "ema20": ema20,
            "ema50": ema50,
            "atr": atr,
            "m5_atr": m5_atr,
            "rsi": rsi,
            "macd_hist": macd_hist,
            "momentum": momentum,
            "tick_velocity": tick_metrics["tick_velocity"],
            "buy_pressure_ratio": tick_metrics["buy_pressure_ratio"],
            "sell_pressure_ratio": tick_metrics["sell_pressure_ratio"],
            "tick_net_move": tick_metrics["tick_net_move"],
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
        xgb_probs = res.get("xgb_probs") or {}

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
            m_ticket = getattr(manual_res, "order", None) or getattr(manual_res, "deal", None)
            if retcode == mt5.TRADE_RETCODE_DONE and m_ticket:
                m_spread = round(float(live_tick.ask) - float(live_tick.bid), 4)
                m_xgb_prob = xgb_probs.get(m_action.lower(), res.get("confidence"))
                send_feedback_open(
                    ticket=m_ticket,
                    symbol=SYMBOL,
                    mode="MANUAL",
                    direction=m_action,
                    entry_price=m_exec_price,
                    spread=m_spread,
                    m15_rsi=rsi,
                    m15_atr=atr,
                    m5_atr=m5_atr,
                    tick_metrics=tick_metrics,
                    xgb_prob=m_xgb_prob,
                    ema20=ema20,
                    ema50=ema50,
                    macd_hist=macd_hist,
                    momentum=momentum,
                )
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
            sl_dist = (
                abs(base_ref_price - res_sl) if res_sl > 0
                else (TICK_SL_MOVE if mode_tag == "TICK_SCALP" else (SNIPER_SL_MOVE if mode_tag == "SNIPER" else 0.0))
            )
            tp_dist = (
                abs(res_tp - base_ref_price) if res_tp > 0
                else (TICK_TP_MOVE if mode_tag == "TICK_SCALP" else (SNIPER_TP_MOVE if mode_tag == "SNIPER" else 0.0))
            )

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

                ai_comment = mode_tag if mode_tag in ("TICK_SCALP", "SNIPER") else f"{mode_tag}_{m_action}_{idx}"[:31]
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
                    exec_spread = round(float(live_tick.ask) - float(live_tick.bid), 4)
                    spec_xgb_prob = order_spec.get("xgb_prob")
                    if spec_xgb_prob is None:
                        spec_xgb_prob = xgb_probs.get(m_action.lower(), order_spec.get("confidence"))
                    send_feedback_open(
                        ticket=ticket,
                        symbol=SYMBOL,
                        mode=mode_tag,
                        direction=m_action,
                        entry_price=exec_price,
                        spread=exec_spread,
                        m15_rsi=rsi,
                        m15_atr=atr,
                        m5_atr=m5_atr,
                        tick_metrics=tick_metrics,
                        xgb_prob=spec_xgb_prob,
                        ema20=ema20,
                        ema50=ema50,
                        macd_hist=macd_hist,
                        momentum=momentum,
                    )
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
            f"BuyP:{int(tick_metrics['buy_pressure_ratio']*100)}% Vel:{tick_metrics['tick_velocity']:.1f}/s Net:{tick_metrics['tick_net_move']:+.2f} | "
            f"Signal:{action} (x{orders_to_open}) ({int(res.get('confidence', 0)*100)}%) | {res.get('reason')}"
        )

        # Poll live ticks at 0.5s intervals between evaluations (faster cadence for TICK_SCALP or open SNIPER BE-lock)
        fast_manage_running = (
            ("TICK_SCALP" in active_modes)
            or (positions_by_mode.get("TICK_SCALP", 0) > 0)
            or (positions_by_mode.get("SNIPER", 0) > 0)
        )
        wait_seconds = 2.0 if fast_manage_running else 6.0
        steps = max(1, int(wait_seconds / 0.5))
        for _ in range(steps):
            time.sleep(0.5)
            sub_tick = mt5.symbol_info_tick(SYMBOL)
            record_live_tick(sub_tick)

    except Exception as e:
        print("Bridge loop error:", e)
        time.sleep(5)
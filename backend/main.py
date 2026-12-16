import os
import random
from datetime import datetime, timedelta
from typing import List, Optional
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@db:5432/{os.getenv('POSTGRES_DB')}"
)
API_KEY = os.getenv("API_SECRET_KEY")
MODEL_PATH = "/app/gold_xgb_model.pkl"

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class TradeLog(Base):
    __tablename__ = "trade_logs"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, default="XAUUSD")
    action = Column(String)
    price = Column(Float)
    sl = Column(Float)
    tp = Column(Float)
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

app = FastAPI(title="XAUUSD XGBoost AI Quant Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Historical M15 bars synced from MT5 Bridge
historical_bars: List[dict] = []
ml_model: Optional[XGBClassifier] = None

bot_state = {
    "kill_switch": False,
    "latest_bid": 0.0,
    "latest_price": 0.0,
    "ema50": 0.0,
    "atr": 0.0,
    "rsi": 50.0,
    "last_signal": "HOLD",
    "confidence": 0.0,
    "signal_reason": "Initializing XGBoost model...",
    "sl_price": 0.0,
    "tp_price": 0.0,
    "model_status": "Ready",
    "risk_mode": "FIXED_USD",
    "custom_sl_value": 10.0,
    "custom_tp_value": 20.0,
    "lot_size": 0.01,
    "max_daily_dd_pct": 3.0,
    "daily_start_balance": None,
    "account": {
        "login": 0,
        "balance": 10000.00,
        "equity": 10000.00,
        "margin": 0.00,
        "free_margin": 10000.00,
        "profit": 0.00,
        "open_positions": 0,
        "currency": "USD",
    },
}

# --- Feature Engineering & XGBoost Training ---
def compute_features_df(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["ema20"] = data["close"].ewm(span=20, adjust=False).mean()
    data["ema50"] = data["close"].ewm(span=50, adjust=False).mean()
    data["atr"] = (data["high"] - data["low"]).rolling(14).mean().bfill()

    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, 1e-6)
    rs = gain / loss
    data["rsi"] = 100 - (100 / (1 + rs))

    ema12 = data["close"].ewm(span=12, adjust=False).mean()
    ema26 = data["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    data["macd_hist"] = macd - signal

    # Normalized stationarized ML features
    safe_atr = data["atr"].replace(0, 1.0)
    data["feat_ema_spread"] = (data["ema20"] - data["ema50"]) / safe_atr
    data["feat_price_ema50"] = (data["close"] - data["ema50"]) / safe_atr
    data["feat_rsi"] = data["rsi"].fillna(50.0) / 100.0
    data["feat_macd"] = data["macd_hist"].fillna(0.0) / safe_atr
    data["feat_momentum"] = data["close"].diff(3).fillna(0.0) / safe_atr
    return data

FEATURE_COLS = [
    "feat_ema_spread",
    "feat_price_ema50",
    "feat_rsi",
    "feat_macd",
    "feat_momentum",
]

def train_xgboost_model(bars: Optional[List[dict]] = None) -> XGBClassifier:
    if bars and len(bars) >= 150:
        df = pd.DataFrame(bars)
    else:
        # Bootstrap synthetic Gold regime dataset until live MT5 history arrives
        rng = np.random.default_rng(42)
        n = 1200
        steps = rng.normal(0.05, 2.2, size=n)
        close = 3650.0 + np.cumsum(steps)
        high = close + rng.uniform(0.5, 3.0, size=n)
        low = close - rng.uniform(0.5, 3.0, size=n)
        df = pd.DataFrame({"close": close, "high": high, "low": low})

    feat_df = compute_features_df(df)
    # Target: 3-bar forward return direction (0 = SELL/DOWN, 1 = HOLD/FLAT, 2 = BUY/UP)
    fwd_ret = (feat_df["close"].shift(-3) - feat_df["close"]) / feat_df["atr"].replace(0, 1.0)
    target = np.where(fwd_ret > 0.35, 2, np.where(fwd_ret < -0.35, 0, 1))

    valid = feat_df.iloc[50:-3].copy()
    y = target[50:-3]

    model = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(valid[FEATURE_COLS], y)
    joblib.dump(model, MODEL_PATH)
    bot_state["model_status"] = f"XGBoost Trained ({len(valid)} bars)"
    return model

@app.on_event("startup")
def startup_event():
    global ml_model
    if os.path.exists(MODEL_PATH):
        ml_model = joblib.load(MODEL_PATH)
        bot_state["model_status"] = "XGBoost Loaded"
    else:
        ml_model = train_xgboost_model()

# --- Schemas ---
class CandlePayload(BaseModel):
    bid: float
    ask: float
    ema20: Optional[float] = None
    ema50: float
    atr: float
    rsi: Optional[float] = 50.0
    macd_hist: Optional[float] = 0.0
    momentum: Optional[float] = 0.0
    balance: Optional[float] = None
    equity: Optional[float] = None
    margin: Optional[float] = None
    free_margin: Optional[float] = None
    profit: Optional[float] = None
    open_positions: Optional[int] = None
    login: Optional[int] = None
    currency: Optional[str] = "USD"

class HistorySyncPayload(BaseModel):
    bars: List[dict]

class RiskConfig(BaseModel):
    risk_mode: str
    custom_sl_value: float
    custom_tp_value: float
    lot_size: float

class BacktestRequest(BaseModel):
    initial_balance: float = 10000.0
    lot_size: float = 0.01
    sl_points: float = 10.0
    tp_points: float = 20.0
    bars: int = 300
    ema_period: int = 50

def compute_sl_tp(action: str, entry: float, atr: float):
    mode = bot_state["risk_mode"]
    sl_val = bot_state["custom_sl_value"]
    tp_val = bot_state["custom_tp_value"]
    sl_dist = (sl_val * atr) if mode == "ATR" else sl_val
    tp_dist = (tp_val * atr) if mode == "ATR" else tp_val

    if action == "BUY":
        return round(entry - sl_dist, 2), round(entry + tp_dist, 2)
    elif action == "SELL":
        return round(entry + sl_dist, 2), round(entry - tp_dist, 2)
    return 0.0, 0.0

# --- Endpoints ---
@app.get("/health")
def health():
    return {
        "status": "ok",
        "kill_switch": bot_state["kill_switch"],
        "model": bot_state["model_status"],
    }

@app.post("/kill-switch")
def toggle_kill_switch(active: bool):
    bot_state["kill_switch"] = active
    if active:
        bot_state["last_signal"] = "HOLD"
        bot_state["signal_reason"] = "Emergency Kill-Switch Active"
    return {"kill_switch": bot_state["kill_switch"]}

@app.post("/risk-config")
def update_risk_config(cfg: RiskConfig):
    if cfg.risk_mode not in ("FIXED_USD", "ATR"):
        raise HTTPException(status_code=400, detail="risk_mode must be FIXED_USD or ATR")
    if cfg.custom_sl_value <= 0 or cfg.custom_tp_value <= 0 or cfg.lot_size <= 0:
        raise HTTPException(status_code=400, detail="Values must be positive")
    bot_state["risk_mode"] = cfg.risk_mode
    bot_state["custom_sl_value"] = round(cfg.custom_sl_value, 2)
    bot_state["custom_tp_value"] = round(cfg.custom_tp_value, 2)
    bot_state["lot_size"] = round(cfg.lot_size, 2)
    return {"status": "updated", "config": cfg}

@app.post("/sync-history")
def sync_history(payload: HistorySyncPayload, x_api_key: str = Header(None)):
    global historical_bars, ml_model
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    if len(payload.bars) >= 150:
        historical_bars = payload.bars
        ml_model = train_xgboost_model(historical_bars)
    return {"synced_bars": len(historical_bars), "model_status": bot_state["model_status"]}

@app.post("/evaluate")
def evaluate_market(payload: CandlePayload, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    bot_state["latest_bid"] = payload.bid
    bot_state["latest_price"] = payload.ask
    bot_state["ema50"] = round(payload.ema50, 2)
    bot_state["atr"] = round(payload.atr, 2)
    bot_state["rsi"] = round(payload.rsi or 50.0, 1)

    if payload.balance is not None:
        if bot_state["daily_start_balance"] is None:
            bot_state["daily_start_balance"] = payload.balance
        equity = payload.equity or payload.balance
        bot_state["account"] = {
            "login": payload.login or 0,
            "balance": round(payload.balance, 2),
            "equity": round(equity, 2),
            "margin": round(payload.margin or 0.0, 2),
            "free_margin": round(payload.free_margin or payload.balance, 2),
            "profit": round(payload.profit or 0.0, 2),
            "open_positions": payload.open_positions or 0,
            "currency": payload.currency or "USD",
        }
        # Daily Max Drawdown Protection ("While You Sleep" Guard)
        start_bal = bot_state["daily_start_balance"]
        if start_bal > 0:
            dd_pct = ((start_bal - equity) / start_bal) * 100.0
            if dd_pct >= bot_state["max_daily_dd_pct"]:
                bot_state["kill_switch"] = True
                bot_state["last_signal"] = "HOLD"
                bot_state["signal_reason"] = f"Auto-Frozen: Daily Drawdown {dd_pct:.2f}% >= {bot_state['max_daily_dd_pct']}%"
                return {"action": "HOLD", "reason": bot_state["signal_reason"], "lot_size": bot_state["lot_size"]}

    if bot_state["kill_switch"]:
        return {"action": "HOLD", "reason": "Kill-switch active", "lot_size": bot_state["lot_size"]}

    spread = round(payload.ask - payload.bid, 3)
    prev_signal = bot_state["last_signal"]
    action = "HOLD"
    confidence = 0.50
    reason = "Market ranging — XGBoost waiting for breakout"

    if spread >= 0.45:
        reason = f"Spread guard active ({spread} >= 0.45)"
    elif ml_model is not None:
        safe_atr = payload.atr if payload.atr > 0 else 1.0
        ema20 = payload.ema20 if payload.ema20 is not None else payload.ask
        X_live = pd.DataFrame([{
            "feat_ema_spread": (ema20 - payload.ema50) / safe_atr,
            "feat_price_ema50": (payload.ask - payload.ema50) / safe_atr,
            "feat_rsi": (payload.rsi or 50.0) / 100.0,
            "feat_macd": (payload.macd_hist or 0.0) / safe_atr,
            "feat_momentum": (payload.momentum or 0.0) / safe_atr,
        }])
        probs = ml_model.predict_proba(X_live)[0]  # [P(SELL), P(HOLD), P(BUY)]
        prob_sell, prob_hold, prob_buy = float(probs[0]), float(probs[1]), float(probs[2])

        # Hybrid Regime + ML Confirmation
        if prob_buy >= 0.55 and payload.ask > payload.ema50 and (payload.rsi or 50) < 72:
            action = "BUY"
            confidence = round(prob_buy, 2)
            reason = f"XGBoost Bullish ({int(prob_buy*100)}%) | RSI {bot_state['rsi']} | Above EMA50"
        elif prob_sell >= 0.55 and payload.bid < payload.ema50 and (payload.rsi or 50) > 28:
            action = "SELL"
            confidence = round(prob_sell, 2)
            reason = f"XGBoost Bearish ({int(prob_sell*100)}%) | RSI {bot_state['rsi']} | Below EMA50"
        else:
            confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
            reason = f"Hold (Buy:{int(prob_buy*100)}% Sell:{int(prob_sell*100)}% RSI:{bot_state['rsi']})"

    entry_price = payload.ask if action == "BUY" else (payload.bid if action == "SELL" else 0.0)
    sl, tp = compute_sl_tp(action, entry_price, payload.atr)

    bot_state["last_signal"] = action
    bot_state["confidence"] = confidence
    bot_state["signal_reason"] = reason
    bot_state["sl_price"] = sl
    bot_state["tp_price"] = tp

    # Log to PostgreSQL when a new actionable signal triggers (avoids duplicate 8s spam)
    if action in ("BUY", "SELL") and action != prev_signal:
        db = SessionLocal()
        db.add(TradeLog(action=action, price=entry_price, sl=sl, tp=tp, confidence=confidence))
        db.commit()
        db.close()

    return {
        "action": action,
        "sl": sl,
        "tp": tp,
        "confidence": confidence,
        "lot_size": bot_state["lot_size"],
        "reason": reason,
    }

@app.post("/backtest")
def run_backtest(req: BacktestRequest):
    # Use real synced MT5 historical candles if available; fallback to calibrated series
    if len(historical_bars) >= 60:
        slice_bars = historical_bars[-req.bars:]
        prices = [float(b["close"]) for b in slice_bars]
        timestamps = [b.get("time", "") for b in slice_bars]
        data_source = f"Live MT5 Historical M15 ({len(prices)} bars)"
    else:
        base_price = bot_state["latest_price"] if bot_state["latest_price"] > 100 else 3680.0
        rng = random.Random(42)
        prices = [base_price]
        trend = 0.35
        for i in range(1, req.bars):
            if i % 45 == 0:
                trend = rng.choice([-0.45, 0.45, 0.15, -0.25])
            prices.append(round(prices[-1] + trend + rng.gauss(0, 2.4), 2))
        timestamps = [
            (datetime.utcnow() - timedelta(minutes=15 * (req.bars - i))).strftime("%m-%d %H:%M")
            for i in range(req.bars)
        ]
        data_source = f"Simulated Gold Series ({len(prices)} bars)"

    balance = req.initial_balance
    peak_balance = balance
    max_drawdown = 0.0
    equity_curve = [round(balance, 2)]
    trades = []
    wins = 0
    losses = 0

    alpha = 2 / (req.ema_period + 1)
    ema = prices[0]
    in_trade = None

    for idx, price in enumerate(prices):
        ema = (price * alpha) + (ema * (1 - alpha))
        ts = timestamps[idx]

        if in_trade is not None:
            hit = None
            pnl = 0.0
            multiplier = req.lot_size * 100.0
            if in_trade["side"] == "BUY":
                if price <= in_trade["sl"]:
                    hit = "SL"
                    pnl = -req.sl_points * multiplier
                elif price >= in_trade["tp"]:
                    hit = "TP"
                    pnl = req.tp_points * multiplier
            else:
                if price >= in_trade["sl"]:
                    hit = "SL"
                    pnl = -req.sl_points * multiplier
                elif price <= in_trade["tp"]:
                    hit = "TP"
                    pnl = req.tp_points * multiplier

            if hit:
                balance = round(balance + pnl, 2)
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                peak_balance = max(peak_balance, balance)
                dd = ((peak_balance - balance) / peak_balance) * 100 if peak_balance > 0 else 0
                max_drawdown = max(max_drawdown, dd)
                trades.append({
                    "time": ts,
                    "side": in_trade["side"],
                    "entry": in_trade["entry"],
                    "exit": price,
                    "result": hit,
                    "pnl": round(pnl, 2),
                    "balance": balance,
                })
                equity_curve.append(balance)
                in_trade = None
        elif idx >= min(req.ema_period, len(prices) // 4):
            if price > ema + 1.2:
                in_trade = {
                    "side": "BUY",
                    "entry": price,
                    "sl": round(price - req.sl_points, 2),
                    "tp": round(price + req.tp_points, 2),
                }
            elif price < ema - 1.2:
                in_trade = {
                    "side": "SELL",
                    "entry": price,
                    "sl": round(price + req.sl_points, 2),
                    "tp": round(price - req.tp_points, 2),
                }

    total_trades = wins + losses
    win_rate = round((wins / total_trades) * 100, 1) if total_trades > 0 else 0.0
    net_profit = round(balance - req.initial_balance, 2)

    return {
        "data_source": data_source,
        "initial_balance": req.initial_balance,
        "final_balance": balance,
        "net_profit": net_profit,
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "max_drawdown_pct": round(max_drawdown, 2),
        "equity_curve": equity_curve,
        "recent_trades": trades[-15:][::-1],
    }

@app.get("/logs")
def get_logs():
    db = SessionLocal()
    logs = db.query(TradeLog).order_by(TradeLog.id.desc()).limit(25).all()
    db.close()
    return {"state": bot_state, "logs": logs}
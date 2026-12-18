import csv
import io
import json
import os
import random
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from xgboost import XGBClassifier
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import BigInteger, create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@db:5432/{os.getenv('POSTGRES_DB')}"
)
API_KEY = os.getenv("API_SECRET_KEY")
MT5_SYMBOL = os.getenv("MT5_SYMBOL", "XAUUSDc")
MULTI_AI_PASSWORD = os.getenv("MULTI_AI_PASSWORD", "laypheng123")
MAX_CORE_AI_MODELS = 5
MAX_MULTI_AI_MODELS = MAX_CORE_AI_MODELS
MODEL_PATH = "/app/gold_xgb_model.pkl"
ENSEMBLE_PATH = "/app/gold_ensemble_models.pkl"
FEEDBACK_CACHE_PATH = "/app/feedback_features_cache.json"
LOSS_COOLDOWN_STREAK = 3
LOSS_COOLDOWN_WINDOW_MINUTES = 60
LOSS_COOLDOWN_PAUSE_MINUTES = 15
MIN_RETRAIN_CLOSED_TRADES = 30

VALID_AI_MODES = ("NORMAL", "AGGRESSIVE", "SNIPER", "NEWS", "ULTIMATE", "PULLBACK", "TICK_SCALP", "OFF")
ACTIVE_AI_MODES = ("NORMAL", "AGGRESSIVE", "SNIPER", "NEWS", "ULTIMATE", "PULLBACK", "TICK_SCALP")
CORE_AI_MODES = ("NORMAL", "AGGRESSIVE", "NEWS", "ULTIMATE", "PULLBACK", "TICK_SCALP")
SOLO_AI_MODE = "SNIPER"
MODE_MIN_POSITIONS = {
    "NORMAL": 1,
    "AGGRESSIVE": 1,
    "SNIPER": 1,
    "NEWS": 2,
    "ULTIMATE": 1,
    "PULLBACK": 1,
    "TICK_SCALP": 1,
    "OFF": 0,
}

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class TradeLog(Base):
    __tablename__ = "trade_logs"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, default=MT5_SYMBOL)
    action = Column(String)
    price = Column(Float)
    sl = Column(Float)
    tp = Column(Float)
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class TradeFeedback(Base):
    __tablename__ = "trade_feedback"
    ticket = Column(BigInteger, primary_key=True, index=True)
    symbol = Column(String, default=MT5_SYMBOL)
    mode = Column(String, index=True)
    direction = Column(String)
    entry_price = Column(Float)
    exit_price = Column(Float, nullable=True)
    profit = Column(Float, nullable=True)
    outcome = Column(Integer, nullable=True)  # 1 = win, 0 = loss, NULL = open
    spread = Column(Float, nullable=True)
    m15_rsi = Column(Float, nullable=True)
    m15_atr = Column(Float, nullable=True)
    m5_atr = Column(Float, nullable=True)
    buy_pressure_ratio = Column(Float, nullable=True)
    sell_pressure_ratio = Column(Float, nullable=True)
    tick_velocity = Column(Float, nullable=True)
    xgb_prob = Column(Float, nullable=True)
    hour_of_day = Column(Integer, nullable=True)
    opened_at = Column(DateTime, default=datetime.utcnow)
    closed_at = Column(DateTime, nullable=True)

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
rf_model: Optional[RandomForestClassifier] = None
et_model: Optional[ExtraTreesClassifier] = None
pending_manual_orders: List[dict] = []
last_active_ai_mode: str = "SNIPER"
last_active_modes: List[str] = ["SNIPER"]
last_signal_by_mode: Dict[str, str] = {m: "HOLD" for m in ACTIVE_AI_MODES}
feedback_feature_cache: Dict[str, dict] = {}
latest_live_features: dict = {}

# Volatility baselines for NEWS mode breakout detection
recent_atr_window = deque(maxlen=60)
recent_macd_abs_window = deque(maxlen=60)
hist_atr_baseline: Optional[float] = None
hist_macd_baseline: Optional[float] = None

bot_state = {
    "symbol": MT5_SYMBOL,
    "kill_switch": False,
    "ai_mode": "SNIPER",
    "active_modes": ["SNIPER"],
    "core_count": 0,
    "sniper_active": True,
    "multi_ai_unlocked": False,
    "max_models": 1,
    "max_core_models": MAX_CORE_AI_MODELS,
    "min_positions_target": MODE_MIN_POSITIONS["SNIPER"],
    "sniper_max_positions": 10,
    "open_positions_count": 0,
    "open_positions": [],
    "orders_to_open": 0,
    "mode_cooldowns": {},
    "tick_telemetry": {
        "tick_velocity": 0.0,
        "buy_pressure_ratio": 0.0,
        "sell_pressure_ratio": 0.0,
        "tick_net_move": 0.0,
    },
    "custom_risk_configured": False,
    "use_custom_sltp": False,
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

def _build_historical_training_data(bars: Optional[List[dict]] = None):
    global hist_atr_baseline, hist_macd_baseline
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
    # Update NEWS volatility baselines from historical candles
    valid_atr = feat_df["atr"].dropna()
    valid_macd = feat_df["macd_hist"].abs().dropna()
    if len(valid_atr) > 20:
        hist_atr_baseline = float(valid_atr.median())
    if len(valid_macd) > 20:
        hist_macd_baseline = float(valid_macd.quantile(0.75))

    # Target: 3-bar forward return direction (0 = SELL/DOWN, 1 = HOLD/FLAT, 2 = BUY/UP)
    fwd_ret = (feat_df["close"].shift(-3) - feat_df["close"]) / feat_df["atr"].replace(0, 1.0)
    target = np.where(fwd_ret > 0.35, 2, np.where(fwd_ret < -0.35, 0, 1))

    valid = feat_df.iloc[50:-3].copy()
    X_train = valid[FEATURE_COLS].reset_index(drop=True)
    y_train = target[50:-3]
    return X_train, y_train

def _fit_and_save_models(X_train: pd.DataFrame, y_train: np.ndarray, sample_weight: Optional[np.ndarray] = None):
    xgb = XGBClassifier(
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
    xgb.fit(X_train, y_train, sample_weight=sample_weight)

    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train, sample_weight=sample_weight)

    et = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    et.fit(X_train, y_train, sample_weight=sample_weight)

    joblib.dump(xgb, MODEL_PATH)
    joblib.dump({"rf": rf, "et": et}, ENSEMBLE_PATH)
    return xgb, rf, et

def train_all_models(bars: Optional[List[dict]] = None):
    X_train, y_train = _build_historical_training_data(bars)
    xgb, rf, et = _fit_and_save_models(X_train, y_train)
    bot_state["model_status"] = f"Ensemble (XGB+RF+ET) Trained ({len(X_train)} bars)"
    return xgb, rf, et

def _load_feedback_cache():
    global feedback_feature_cache
    if os.path.exists(FEEDBACK_CACHE_PATH):
        try:
            with open(FEEDBACK_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    feedback_feature_cache = data
        except Exception as e:
            print(f"[FEEDBACK] Cache load warning: {e}")

def _save_feedback_cache():
    try:
        with open(FEEDBACK_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(feedback_feature_cache, f)
    except Exception as e:
        print(f"[FEEDBACK] Cache save warning: {e}")

@app.on_event("startup")
def startup_event():
    global ml_model, rf_model, et_model
    _load_feedback_cache()
    if os.path.exists(MODEL_PATH) and os.path.exists(ENSEMBLE_PATH):
        ml_model = joblib.load(MODEL_PATH)
        ens = joblib.load(ENSEMBLE_PATH)
        rf_model = ens.get("rf")
        et_model = ens.get("et")
        bot_state["model_status"] = "Ensemble (XGB+RF+ET) Loaded"
    else:
        ml_model, rf_model, et_model = train_all_models()
    try:
        _refresh_mode_cooldowns()
    except Exception as e:
        print(f"[COOLDOWN] Startup refresh warning: {e}")

# --- Schemas ---
class CandlePayload(BaseModel):
    symbol: Optional[str] = None
    bid: float
    ask: float
    ema20: Optional[float] = None
    ema50: float
    atr: float
    m5_atr: Optional[float] = None
    rsi: Optional[float] = 50.0
    macd_hist: Optional[float] = 0.0
    momentum: Optional[float] = 0.0
    tick_velocity: Optional[float] = 0.0
    buy_pressure_ratio: Optional[float] = 0.0
    sell_pressure_ratio: Optional[float] = 0.0
    tick_net_move: Optional[float] = 0.0
    balance: Optional[float] = None
    equity: Optional[float] = None
    margin: Optional[float] = None
    free_margin: Optional[float] = None
    profit: Optional[float] = None
    open_positions: Optional[Union[List[dict], int]] = None
    open_positions_count: Optional[int] = None
    open_positions_by_mode: Optional[Dict[str, int]] = None
    latest_bars: Optional[List[dict]] = None
    login: Optional[int] = None
    currency: Optional[str] = "USD"

class MultiAiUnlockRequest(BaseModel):
    password: str

class AiModesRequest(BaseModel):
    modes: List[str]

class HistorySyncPayload(BaseModel):
    bars: List[dict]

class RiskConfig(BaseModel):
    risk_mode: str
    custom_sl_value: float
    custom_tp_value: float
    lot_size: float
    use_custom_sltp: Optional[bool] = None

MODE_DEFAULT_SLTP = {
    "NORMAL":     ("ATR", 1.2, 2.2),
    "AGGRESSIVE": ("ATR", 0.9, 1.6),
    "SNIPER":     ("FIXED_USD", 4.00, 6.00),
    "NEWS":       ("ATR", 1.5, 3.2),
    "ULTIMATE":   ("ATR", 1.3, 2.6),
    "PULLBACK":   ("ATR", 1.2, 2.4),
    "TICK_SCALP": ("FIXED_USD", 2.80, 2.00),
}

class ManualOrderRequest(BaseModel):
    action: str
    lot_size: Optional[float] = None
    sl_value: Optional[float] = None
    tp_value: Optional[float] = None

class BacktestRequest(BaseModel):
    initial_balance: float = 10000.0
    lot_size: float = 0.01
    sl_points: float = 10.0
    tp_points: float = 20.0
    bars: int = 300
    ema_period: int = 50

class FeedbackOpenRequest(BaseModel):
    ticket: int
    symbol: Optional[str] = None
    mode: str
    direction: str
    entry_price: float
    spread: Optional[float] = None
    m15_rsi: Optional[float] = None
    m15_atr: Optional[float] = None
    m5_atr: Optional[float] = None
    buy_pressure_ratio: Optional[float] = None
    sell_pressure_ratio: Optional[float] = None
    tick_velocity: Optional[float] = None
    xgb_prob: Optional[float] = None
    hour_of_day: Optional[int] = None
    opened_at: Optional[str] = None
    # Optional extra snapshot fields for exact XGBoost feature alignment
    ema20: Optional[float] = None
    ema50: Optional[float] = None
    macd_hist: Optional[float] = None
    momentum: Optional[float] = None

class FeedbackCloseRequest(BaseModel):
    ticket: int
    exit_price: float
    profit: float
    closed_at: Optional[str] = None

def compute_sl_tp(
    action: str,
    entry: float,
    atr: float,
    sl_val: Optional[float] = None,
    tp_val: Optional[float] = None,
    risk_mode: Optional[str] = None,
):
    mode = risk_mode or bot_state["risk_mode"]
    use_sl = bot_state["custom_sl_value"] if sl_val is None else sl_val
    use_tp = bot_state["custom_tp_value"] if tp_val is None else tp_val
    sl_dist = (use_sl * atr) if mode == "ATR" else use_sl
    tp_dist = (use_tp * atr) if mode == "ATR" else use_tp

    if action == "BUY":
        return round(entry - sl_dist, 2), round(entry + tp_dist, 2)
    elif action == "SELL":
        return round(entry + sl_dist, 2), round(entry - tp_dist, 2)
    return 0.0, 0.0

def mode_activation_reason(mode: str) -> str:
    if mode == "NORMAL":
        return "[NORMAL] Conservative XGBoost AI Active"
    if mode == "AGGRESSIVE":
        return "[AGGRESSIVE] Scalping Momentum AI Active"
    if mode == "SNIPER":
        return "[SNIPER] Precision Reversal AI Active (1 pos | SL $4.00 / TP $6.00 | BE @ +$2.00)"
    if mode == "NEWS":
        return "[NEWS] Volatility Breakout AI Active (min 2 pos per setup)"
    if mode == "ULTIMATE":
        return "[ULTIMATE] Multi-Model Ensemble Active (XGB + RF + ET + Trend)"
    if mode == "PULLBACK":
        return "[PULLBACK] EMA20/EMA50 Trend Pullback AI Active"
    if mode == "TICK_SCALP":
        return "[TICK_SCALP] Breathing-Room Tick-Footprint & Fast-Cut AI Active (SL $2.80 / Fast-Cut $2.00)"
    return "All AI Strategies Kill-Switched (OFF)"

def _max_models_limit() -> int:
    return MAX_CORE_AI_MODELS if bot_state["multi_ai_unlocked"] else 1

def _count_core_modes(modes: List[str]) -> int:
    return sum(1 for m in modes if m in CORE_AI_MODES)

def _is_sniper_active(modes: List[str]) -> bool:
    return SOLO_AI_MODE in modes

def _apply_active_modes(modes: List[str], reason_override: Optional[str] = None):
    global last_active_ai_mode, last_active_modes
    bot_state["max_models"] = _max_models_limit()
    bot_state["max_core_models"] = MAX_CORE_AI_MODELS
    bot_state["core_count"] = _count_core_modes(modes)
    bot_state["sniper_active"] = _is_sniper_active(modes)
    if not modes:
        bot_state["active_modes"] = []
        bot_state["ai_mode"] = "OFF"
        bot_state["min_positions_target"] = 0
        bot_state["kill_switch"] = True
        bot_state["last_signal"] = "HOLD"
        bot_state["orders_to_open"] = 0
        bot_state["signal_reason"] = reason_override or mode_activation_reason("OFF")
    else:
        bot_state["active_modes"] = list(modes)
        last_active_modes = list(modes)
        last_active_ai_mode = modes[0]
        bot_state["ai_mode"] = modes[0] if len(modes) == 1 else " + ".join(modes)
        bot_state["min_positions_target"] = sum(MODE_MIN_POSITIONS.get(m, 1) for m in modes)
        bot_state["kill_switch"] = False
        if reason_override:
            bot_state["signal_reason"] = reason_override
        elif len(modes) == 1:
            bot_state["signal_reason"] = mode_activation_reason(modes[0])
        else:
            bot_state["signal_reason"] = f"[MULTI-AI] Active: {' + '.join(modes)}"

def _normalize_open_positions(raw_positions: List[dict]) -> List[dict]:
    normalized: List[dict] = []
    for p in raw_positions:
        if not isinstance(p, dict):
            continue
        p_type = str(p.get("type", "")).strip().upper()
        if p_type not in ("BUY", "SELL"):
            p_type = "BUY" if str(p.get("type", "0")) == "0" else "SELL"
        normalized.append({
            "ticket": int(p.get("ticket", 0) or 0),
            "type": p_type,
            "volume": round(float(p.get("volume", 0.0) or 0.0), 2),
            "price_open": round(float(p.get("price_open", 0.0) or 0.0), 2),
            "sl": round(float(p.get("sl", 0.0) or 0.0), 2),
            "tp": round(float(p.get("tp", 0.0) or 0.0), 2),
            "profit": round(float(p.get("profit", 0.0) or 0.0), 2),
            "comment": str(p.get("comment", "") or ""),
        })
    return normalized

def _derive_positions_by_mode(positions: List[dict]) -> Dict[str, int]:
    counts = {m: 0 for m in ACTIVE_AI_MODES}
    for p in positions:
        comment_upper = str(p.get("comment", "") or "").upper()
        for mode in ACTIVE_AI_MODES:
            if mode in comment_upper or comment_upper.startswith(mode[:6]):
                counts[mode] += 1
                break
    return counts

def _merge_latest_bars(latest_bars: Optional[List[dict]], live_bid: float):
    global historical_bars
    if latest_bars:
        for bar in latest_bars:
            if not isinstance(bar, dict) or "close" not in bar:
                continue
            ts = bar.get("timestamp")
            if historical_bars and ts is not None and historical_bars[-1].get("timestamp") == ts:
                historical_bars[-1] = bar
            elif historical_bars and ts is not None and historical_bars[-1].get("timestamp") is not None and ts < historical_bars[-1].get("timestamp"):
                continue
            else:
                historical_bars.append(bar)
        if len(historical_bars) > 600:
            historical_bars = historical_bars[-600:]
    elif historical_bars and live_bid > 0:
        last_bar = historical_bars[-1]
        last_bar["close"] = float(live_bid)
        if float(live_bid) > float(last_bar.get("high", live_bid)):
            last_bar["high"] = float(live_bid)
        if float(live_bid) < float(last_bar.get("low", live_bid)):
            last_bar["low"] = float(live_bid)

def _format_history_candles(limit: int = 500):
    now_ts = int(datetime.utcnow().timestamp())
    aligned_now = now_ts - (now_ts % 900)
    if historical_bars:
        slice_bars = historical_bars[-limit:]
        candles_by_ts: Dict[int, dict] = {}
        total = len(slice_bars)
        for idx, b in enumerate(slice_bars):
            raw_ts = b.get("timestamp")
            if raw_ts is not None:
                ts = int(raw_ts)
            else:
                ts = aligned_now - (total - 1 - idx) * 900
            o = round(float(b.get("open", b.get("close", 0.0))), 2)
            h = round(float(b.get("high", max(o, float(b.get("close", o))))), 2)
            l = round(float(b.get("low", min(o, float(b.get("close", o))))), 2)
            c = round(float(b.get("close", o)), 2)
            candles_by_ts[ts] = {"time": ts, "open": o, "high": h, "low": l, "close": c}
        candles = [candles_by_ts[k] for k in sorted(candles_by_ts.keys())]
        return candles, "MT5_LIVE"

    # Calibrated fallback series until MT5 Bridge syncs live M15 candles
    base_price = bot_state["latest_price"] if bot_state["latest_price"] > 100 else 3680.0
    n = min(limit, 180)
    rng = random.Random(42)
    candles = []
    cur = base_price - 12.0
    for i in range(n):
        ts = aligned_now - (n - 1 - i) * 900
        delta = rng.gauss(0.08, 1.8)
        o = round(cur, 2)
        c = round(cur + delta, 2)
        h = round(max(o, c) + rng.uniform(0.3, 2.2), 2)
        l = round(min(o, c) - rng.uniform(0.3, 2.2), 2)
        candles.append({"time": ts, "open": o, "high": h, "low": l, "close": c})
        cur = c
    if bot_state["latest_price"] > 100 and candles:
        candles[-1]["close"] = round(bot_state["latest_price"], 2)
        candles[-1]["high"] = max(candles[-1]["high"], candles[-1]["close"])
        candles[-1]["low"] = min(candles[-1]["low"], candles[-1]["close"])
    return candles, "SIMULATED"

def _parse_iso_date(date_str: Optional[str], field_name: str) -> Optional[datetime]:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name} '{date_str}'. Expected YYYY-MM-DD.",
        )

def _apply_log_date_filters(query, start_date: Optional[str], end_date: Optional[str]):
    start_dt = _parse_iso_date(start_date, "start_date")
    end_dt = _parse_iso_date(end_date, "end_date")
    if start_dt is not None:
        query = query.filter(TradeLog.created_at >= start_dt)
    if end_dt is not None:
        query = query.filter(TradeLog.created_at < (end_dt + timedelta(days=1)))
    return query

def _parse_iso_datetime(ts_str: Optional[str]) -> datetime:
    if not ts_str:
        return datetime.utcnow()
    raw = str(ts_str).strip()
    if raw.endswith("Z"):
        raw = raw[:-1]
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt
    except ValueError:
        return datetime.utcnow()

def _refresh_mode_cooldowns(db=None) -> Dict[str, dict]:
    """Check trade_feedback for any AI mode with >=3 consecutive losses in the last hour.
    Pauses only that specific mode for 15 minutes from its latest loss."""
    owns_session = db is None
    session = db or SessionLocal()
    now = datetime.utcnow()
    window_start = now - timedelta(minutes=LOSS_COOLDOWN_WINDOW_MINUTES)
    active_cooldowns: Dict[str, dict] = {}
    try:
        recent_closed = (
            session.query(TradeFeedback)
            .filter(TradeFeedback.outcome.isnot(None))
            .filter(TradeFeedback.closed_at.isnot(None))
            .filter(TradeFeedback.closed_at >= window_start)
            .order_by(TradeFeedback.closed_at.desc(), TradeFeedback.ticket.desc())
            .all()
        )
        by_mode: Dict[str, List[TradeFeedback]] = {}
        for row in recent_closed:
            m = str(row.mode or "").strip().upper()
            if m in ACTIVE_AI_MODES:
                by_mode.setdefault(m, []).append(row)

        for mode_name, rows in by_mode.items():
            streak = 0
            for r in rows:
                if r.outcome == 0:
                    streak += 1
                else:
                    break
            if streak >= LOSS_COOLDOWN_STREAK:
                latest_loss_at = rows[0].closed_at
                cooldown_until = latest_loss_at + timedelta(minutes=LOSS_COOLDOWN_PAUSE_MINUTES)
                if now < cooldown_until:
                    rem_sec = max(1, int((cooldown_until - now).total_seconds()))
                    mins, secs = divmod(rem_sec, 60)
                    rem_text = f"{mins}m {secs:02d}s"
                    active_cooldowns[mode_name] = {
                        "mode": mode_name,
                        "until": cooldown_until.isoformat() + "Z",
                        "remaining_seconds": rem_sec,
                        "remaining_text": rem_text,
                        "consecutive_losses": streak,
                        "reason": f"{mode_name} paused {rem_text} ({streak} consecutive losses in 1h)",
                    }
    finally:
        if owns_session:
            session.close()

    bot_state["mode_cooldowns"] = active_cooldowns
    return active_cooldowns

def _extract_feedback_features(row: TradeFeedback) -> dict:
    """Build FEATURE_COLS vector for a closed TradeFeedback row.
    Uses cached exact entry features when present, with deterministic fallback from DB columns."""
    cached = feedback_feature_cache.get(str(row.ticket))
    if isinstance(cached, dict) and all(k in cached for k in FEATURE_COLS):
        return {k: float(cached[k]) for k in FEATURE_COLS}

    rsi_norm = float(row.m15_rsi if row.m15_rsi is not None else 50.0) / 100.0
    m15_atr = float(row.m15_atr) if (row.m15_atr and row.m15_atr > 0) else 1.0
    m5_atr = float(row.m5_atr) if (row.m5_atr and row.m5_atr > 0) else (m15_atr * 0.5)
    buy_p = float(row.buy_pressure_ratio or 0.0)
    sell_p = float(row.sell_pressure_ratio or 0.0)
    pressure_imbalance = buy_p - sell_p
    dir_sign = 1.0 if str(row.direction or "").upper() == "BUY" else -1.0
    prob_edge = (float(row.xgb_prob if row.xgb_prob is not None else 0.5) - 0.5) * 2.0 * dir_sign
    vol_ratio = min(max(m5_atr / m15_atr, 0.1), 3.0)

    return {
        "feat_ema_spread": round(prob_edge * 0.8, 4),
        "feat_price_ema50": round((rsi_norm - 0.5) * 2.0 * vol_ratio, 4),
        "feat_rsi": round(rsi_norm, 4),
        "feat_macd": round(pressure_imbalance * 0.6 + prob_edge * 0.2, 4),
        "feat_momentum": round(pressure_imbalance * vol_ratio, 4),
    }

# --- Endpoints ---
@app.get("/health")
def health():
    return {
        "status": "ok",
        "symbol": bot_state["symbol"],
        "kill_switch": bot_state["kill_switch"],
        "ai_mode": bot_state["ai_mode"],
        "active_modes": bot_state["active_modes"],
        "core_count": _count_core_modes(bot_state["active_modes"]),
        "sniper_active": _is_sniper_active(bot_state["active_modes"]),
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "target_entry_count": bot_state["min_positions_target"],
        "open_positions_count": len(bot_state["open_positions"]),
        "mode_cooldowns": bot_state["mode_cooldowns"],
        "model": bot_state["model_status"],
    }

@app.post("/kill-switch")
def toggle_kill_switch(active: bool):
    global last_active_modes
    if active:
        if bot_state["active_modes"]:
            last_active_modes = list(bot_state["active_modes"])
        _apply_active_modes([], reason_override="Emergency Kill-Switch Active")
    else:
        restored = list(last_active_modes) if last_active_modes else [last_active_ai_mode or "SNIPER"]
        if not bot_state["multi_ai_unlocked"]:
            restored = restored[:1]
        else:
            core_only = [m for m in restored if m in CORE_AI_MODES][:MAX_CORE_AI_MODELS]
            has_sniper = SOLO_AI_MODE in restored
            restored = ([SOLO_AI_MODE] if has_sniper else []) + core_only
        _apply_active_modes(restored)
    return {
        "kill_switch": bot_state["kill_switch"],
        "ai_mode": bot_state["ai_mode"],
        "active_modes": bot_state["active_modes"],
        "core_count": bot_state["core_count"],
        "sniper_active": bot_state["sniper_active"],
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "target_entry_count": bot_state["min_positions_target"],
    }

@app.post("/multi-ai/unlock")
def unlock_multi_ai(req: MultiAiUnlockRequest):
    if req.password == MULTI_AI_PASSWORD:
        bot_state["multi_ai_unlocked"] = True
        bot_state["max_models"] = MAX_CORE_AI_MODELS
        return {
            "unlocked": True,
            "max_models": MAX_CORE_AI_MODELS,
            "max_core_models": MAX_CORE_AI_MODELS,
            "active_modes": bot_state["active_modes"],
            "core_count": _count_core_modes(bot_state["active_modes"]),
            "sniper_active": _is_sniper_active(bot_state["active_modes"]),
        }
    return JSONResponse(
        status_code=401,
        content={"unlocked": False, "error": "Invalid password"},
    )

@app.post("/multi-ai/lock")
def lock_multi_ai():
    bot_state["multi_ai_unlocked"] = False
    bot_state["max_models"] = 1
    trimmed = [bot_state["active_modes"][0]] if bot_state["active_modes"] else ["NORMAL"]
    _apply_active_modes(trimmed)
    return {
        "unlocked": False,
        "max_models": 1,
        "max_core_models": MAX_CORE_AI_MODELS,
        "active_modes": bot_state["active_modes"],
        "core_count": bot_state["core_count"],
        "sniper_active": bot_state["sniper_active"],
        "ai_mode": bot_state["ai_mode"],
    }

@app.post("/ai-modes")
def set_ai_modes(req: AiModesRequest):
    cleaned: List[str] = []
    for raw in req.modes:
        m = str(raw).strip().upper()
        if not m or m == "OFF":
            continue
        if m not in ACTIVE_AI_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mode '{raw}'. Allowed modes: {', '.join(ACTIVE_AI_MODES)}",
            )
        if m not in cleaned:
            cleaned.append(m)

    if bot_state["multi_ai_unlocked"]:
        core_modes = [m for m in cleaned if m in CORE_AI_MODES]
        if len(core_modes) > MAX_CORE_AI_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {MAX_CORE_AI_MODELS} core AI models can run at the same time (SNIPER is independent)",
            )
    else:
        if len(cleaned) > 1:
            cleaned = [cleaned[-1]]

    _apply_active_modes(cleaned)
    return {
        "ai_mode": bot_state["ai_mode"],
        "active_modes": bot_state["active_modes"],
        "core_count": bot_state["core_count"],
        "sniper_active": bot_state["sniper_active"],
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "kill_switch": bot_state["kill_switch"],
        "target_entry_count": bot_state["min_positions_target"],
    }

@app.post("/ai-mode")
def set_ai_mode(mode: str):
    normalized = mode.strip().upper()
    if normalized not in VALID_AI_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"mode must be one of {', '.join(VALID_AI_MODES)}",
        )

    if normalized == "OFF":
        _apply_active_modes([])
    else:
        _apply_active_modes([normalized])

    return {
        "ai_mode": bot_state["ai_mode"],
        "active_modes": bot_state["active_modes"],
        "core_count": bot_state["core_count"],
        "sniper_active": bot_state["sniper_active"],
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "kill_switch": bot_state["kill_switch"],
        "target_entry_count": bot_state["min_positions_target"],
    }

@app.post("/manual-order")
def create_manual_order(req: ManualOrderRequest):
    action = req.action.strip().upper()
    if action not in ("BUY", "SELL"):
        raise HTTPException(status_code=400, detail="action must be BUY or SELL")

    lot_size = round(req.lot_size if req.lot_size is not None else bot_state["lot_size"], 2)
    sl_value = round(req.sl_value if req.sl_value is not None else bot_state["custom_sl_value"], 2)
    tp_value = round(req.tp_value if req.tp_value is not None else bot_state["custom_tp_value"], 2)

    if lot_size <= 0 or sl_value <= 0 or tp_value <= 0:
        raise HTTPException(status_code=400, detail="lot_size, sl_value, and tp_value must be positive")

    order = {
        "action": action,
        "lot_size": lot_size,
        "sl_value": sl_value,
        "tp_value": tp_value,
        "risk_mode": bot_state["risk_mode"],
        "queued_at": datetime.utcnow().isoformat() + "Z",
    }
    pending_manual_orders.append(order)

    ref_price = (
        bot_state["latest_price"]
        if action == "BUY"
        else (bot_state["latest_bid"] or bot_state["latest_price"])
    )
    atr_val = bot_state["atr"] if bot_state["atr"] > 0 else 1.0
    est_sl, est_tp = compute_sl_tp(action, ref_price, atr_val, sl_val=sl_value, tp_val=tp_value) if ref_price > 0 else (0.0, 0.0)

    db = SessionLocal()
    db.add(TradeLog(action=action, price=round(ref_price, 2), sl=est_sl, tp=est_tp, confidence=1.0))
    db.commit()
    db.close()

    return {
        "status": "queued",
        "message": f"Manual {action} queued @ live price",
        "order": order,
        "estimated_price": round(ref_price, 2),
        "estimated_sl": est_sl,
        "estimated_tp": est_tp,
        "queue_length": len(pending_manual_orders),
    }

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
    use_custom = True if cfg.use_custom_sltp is None else bool(cfg.use_custom_sltp)
    bot_state["use_custom_sltp"] = use_custom
    bot_state["custom_risk_configured"] = use_custom
    return {"status": "updated", "use_custom_sltp": use_custom, "config": cfg}

@app.post("/sync-history")
def sync_history(payload: HistorySyncPayload, x_api_key: str = Header(None)):
    global historical_bars, ml_model, rf_model, et_model
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    if len(payload.bars) >= 150:
        historical_bars = payload.bars
        ml_model, rf_model, et_model = train_all_models(historical_bars)
    return {"synced_bars": len(historical_bars), "model_status": bot_state["model_status"]}

def _predict_class_probs(model, X_live: pd.DataFrame):
    """Map predict_proba columns safely onto [P(SELL=0), P(HOLD=1), P(BUY=2)]."""
    probs = model.predict_proba(X_live)[0]
    classes = list(getattr(model, "classes_", [0, 1, 2]))
    out = {0: 0.0, 1: 0.0, 2: 0.0}
    for cls, p in zip(classes, probs):
        out[int(cls)] = float(p)
    return out[0], out[1], out[2]

def _evaluate_single_mode(
    mode: str,
    payload: CandlePayload,
    spread: float,
    safe_atr: float,
    ema20: float,
    rsi_val: float,
    macd_hist: float,
    X_live: pd.DataFrame,
    prob_sell: float,
    prob_hold: float,
    prob_buy: float,
    mode_open_count: int,
    prev_signal: str,
) -> dict:
    action = "HOLD"
    confidence = 0.50
    orders_to_open = 0
    sl_override = None
    tp_override = None
    risk_mode_override = None
    reason = f"[{mode}] Scanning market..."

    if mode == "AGGRESSIVE":
        reason = "[AGGRESSIVE] Scanning short-term momentum..."
        if spread >= 0.65:
            reason = f"[AGGRESSIVE] Spread guard active ({spread} >= 0.65)"
        else:
            bull_momo = (payload.ask > ema20) and (macd_hist > 0)
            bear_momo = (payload.bid < ema20) and (macd_hist < 0)

            buy_ml = ml_model is not None and prob_buy >= 0.42 and prob_buy >= prob_sell and rsi_val < 78
            sell_ml = ml_model is not None and prob_sell >= 0.42 and prob_sell > prob_buy and rsi_val > 22
            buy_momo = bull_momo and prob_buy >= prob_sell and rsi_val < 76
            sell_momo = bear_momo and prob_sell >= prob_buy and rsi_val > 24

            if buy_ml or buy_momo:
                action = "BUY"
                confidence = round(max(prob_buy, 0.60 if buy_momo else prob_buy), 2)
                tag = "ML+Momo" if (buy_ml and buy_momo) else ("XGB" if buy_ml else "EMA20+MACD")
                reason = f"[AGGRESSIVE] Bullish {tag} ({int(prob_buy*100)}%) | RSI {bot_state['rsi']} | MACD {macd_hist:+.2f}"
            elif sell_ml or sell_momo:
                action = "SELL"
                confidence = round(max(prob_sell, 0.60 if sell_momo else prob_sell), 2)
                tag = "ML+Momo" if (sell_ml and sell_momo) else ("XGB" if sell_ml else "EMA20+MACD")
                reason = f"[AGGRESSIVE] Bearish {tag} ({int(prob_sell*100)}%) | RSI {bot_state['rsi']} | MACD {macd_hist:+.2f}"
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                reason = f"[AGGRESSIVE] Hold (Buy:{int(prob_buy*100)}% Sell:{int(prob_sell*100)}% RSI:{bot_state['rsi']} MACD:{macd_hist:+.2f})"

        if action in ("BUY", "SELL") and mode_open_count == 0:
            orders_to_open = 1

    elif mode == "SNIPER":
        reason = "[SNIPER] Stalking stretched mean-reversion spike..."
        lower_band = round(payload.ema50 - (1.2 * safe_atr), 2)
        upper_band = round(payload.ema50 + (1.2 * safe_atr), 2)
        if spread >= 0.50:
            reason = f"[SNIPER] Spread guard active ({spread} >= 0.50)"
        else:
            extreme_oversold = rsi_val <= 26.0
            extreme_overbought = rsi_val >= 74.0
            buy_ml_ok = (ml_model is not None and prob_buy >= 0.30) or extreme_oversold
            sell_ml_ok = (ml_model is not None and prob_sell >= 0.30) or extreme_overbought

            if rsi_val <= 32.0 and payload.ask < lower_band and buy_ml_ok:
                action = "BUY"
                confidence = round(max(prob_buy, 0.72 if extreme_oversold else 0.55), 2)
                orders_to_open = max(0, 1 - mode_open_count)
                trigger_tag = "RSI<=26 Override" if (extreme_oversold and prob_buy < 0.30) else f"ML {int(prob_buy*100)}%"
                reason = (
                    f"[SNIPER] Solo Oversold BUY ({trigger_tag}) | "
                    f"RSI {bot_state['rsi']} <= 32 | Ask < {lower_band} | +{orders_to_open} pos"
                )
            elif rsi_val >= 68.0 and payload.bid > upper_band and sell_ml_ok:
                action = "SELL"
                confidence = round(max(prob_sell, 0.72 if extreme_overbought else 0.55), 2)
                orders_to_open = max(0, 1 - mode_open_count)
                trigger_tag = "RSI>=74 Override" if (extreme_overbought and prob_sell < 0.30) else f"ML {int(prob_sell*100)}%"
                reason = (
                    f"[SNIPER] Solo Overbought SELL ({trigger_tag}) | "
                    f"RSI {bot_state['rsi']} >= 68 | Bid > {upper_band} | +{orders_to_open} pos"
                )
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                reason = (
                    f"[SNIPER] Waiting (RSI:{bot_state['rsi']} | Bands:{lower_band}-{upper_band} | "
                    f"B:{int(prob_buy*100)}% S:{int(prob_sell*100)}%)"
                )

    elif mode == "NEWS":
        reason = "[NEWS] Monitoring volatility & breakout surge..."
        atr_base = hist_atr_baseline or (
            float(np.median(recent_atr_window)) if len(recent_atr_window) >= 5 else safe_atr
        )
        macd_base = hist_macd_baseline or (
            float(np.percentile(recent_macd_abs_window, 75)) if len(recent_macd_abs_window) >= 5 else 0.25
        )
        atr_spike = safe_atr >= (atr_base * 1.12)
        macd_spike = abs(macd_hist) >= max(macd_base * 1.15, 0.12 * safe_atr)
        vol_elevated = atr_spike or macd_spike

        break_dist = 0.25 * safe_atr
        strong_break_up = payload.ask > (ema20 + break_dist)
        strong_break_down = payload.bid < (ema20 - break_dist)

        if spread >= 0.85:
            reason = f"[NEWS] Spread guard active ({spread} >= 0.85)"
        elif ml_model is not None:
            if vol_elevated and strong_break_up and macd_hist > 0 and prob_buy >= 0.45:
                action = "BUY"
                confidence = round(prob_buy, 2)
                orders_to_open = max(0, 2 - mode_open_count)
                spike_tag = "ATR+MACD" if (atr_spike and macd_spike) else ("ATR" if atr_spike else "MACD")
                reason = (
                    f"[NEWS] Bullish Breakout ({int(prob_buy*100)}%) | {spike_tag} Spike | "
                    f"MACD {macd_hist:+.2f} | +{orders_to_open} pos"
                )
            elif vol_elevated and strong_break_down and macd_hist < 0 and prob_sell >= 0.45:
                action = "SELL"
                confidence = round(prob_sell, 2)
                orders_to_open = max(0, 2 - mode_open_count)
                spike_tag = "ATR+MACD" if (atr_spike and macd_spike) else ("ATR" if atr_spike else "MACD")
                reason = (
                    f"[NEWS] Bearish Breakout ({int(prob_sell*100)}%) | {spike_tag} Spike | "
                    f"MACD {macd_hist:+.2f} | +{orders_to_open} pos"
                )
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                reason = (
                    f"[NEWS] Standby (Vol:{'HIGH' if vol_elevated else 'NORMAL'} | "
                    f"MACD:{macd_hist:+.2f} | B:{int(prob_buy*100)}% S:{int(prob_sell*100)}%)"
                )

    elif mode == "ULTIMATE":
        reason = "[ULTIMATE] Evaluating multi-model ensemble votes..."
        if spread >= 0.50:
            reason = f"[ULTIMATE] Spread guard active ({spread} >= 0.50)"
        elif ml_model is not None:
            # Vote 1: XGBoost
            xgb_vote = (
                "BUY" if (prob_buy >= 0.45 and prob_buy > prob_sell)
                else ("SELL" if (prob_sell >= 0.45 and prob_sell > prob_buy) else "HOLD")
            )

            # Vote 2: Scikit-Learn Tree Ensemble (RandomForest + ExtraTrees)
            sk_buy_list = []
            sk_sell_list = []
            sk_hold_list = []
            if rf_model is not None:
                rs, rh, rb = _predict_class_probs(rf_model, X_live)
                sk_sell_list.append(rs)
                sk_hold_list.append(rh)
                sk_buy_list.append(rb)
            if et_model is not None:
                es, eh, eb = _predict_class_probs(et_model, X_live)
                sk_sell_list.append(es)
                sk_hold_list.append(eh)
                sk_buy_list.append(eb)

            if sk_buy_list:
                sk_buy = float(np.mean(sk_buy_list))
                sk_sell = float(np.mean(sk_sell_list))
                sk_hold = float(np.mean(sk_hold_list))
            else:
                sk_buy, sk_sell, sk_hold = prob_buy, prob_sell, prob_hold

            rf_vote = (
                "BUY" if (sk_buy >= 0.45 and sk_buy > sk_sell)
                else ("SELL" if (sk_sell >= 0.45 and sk_sell > sk_buy) else "HOLD")
            )

            # Vote 3: Rule-based EMA50 + MACD trend alignment
            rule_buy = payload.ask > payload.ema50 and macd_hist > 0 and rsi_val < 74
            rule_sell = payload.bid < payload.ema50 and macd_hist < 0 and rsi_val > 26
            rule_vote = "BUY" if rule_buy else ("SELL" if rule_sell else "HOLD")

            votes = (xgb_vote, rf_vote, rule_vote)
            buy_votes = sum(1 for v in votes if v == "BUY")
            sell_votes = sum(1 for v in votes if v == "SELL")

            all_buy_probs = [prob_buy] + sk_buy_list
            all_sell_probs = [prob_sell] + sk_sell_list
            all_hold_probs = [prob_hold] + sk_hold_list
            avg_buy = float(np.mean(all_buy_probs))
            avg_sell = float(np.mean(all_sell_probs))
            avg_hold = float(np.mean(all_hold_probs))

            if buy_votes >= 2 and avg_buy >= 0.52 and buy_votes > sell_votes:
                action = "BUY"
                confidence = round(avg_buy, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[ULTIMATE] Votes: {buy_votes}/3 BUY "
                    f"(XGB:{xgb_vote} RF:{rf_vote} Trend:{rule_vote}) | Avg {int(avg_buy*100)}%"
                )
            elif sell_votes >= 2 and avg_sell >= 0.52 and sell_votes > buy_votes:
                action = "SELL"
                confidence = round(avg_sell, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[ULTIMATE] Votes: {sell_votes}/3 SELL "
                    f"(XGB:{xgb_vote} RF:{rf_vote} Trend:{rule_vote}) | Avg {int(avg_sell*100)}%"
                )
            else:
                confidence = round(max(avg_buy, avg_sell, avg_hold), 2)
                reason = (
                    f"[ULTIMATE] Hold | Votes: B {buy_votes}/3 S {sell_votes}/3 "
                    f"(XGB:{xgb_vote} RF:{rf_vote} Trend:{rule_vote}) | Avg B:{int(avg_buy*100)}% S:{int(avg_sell*100)}%"
                )

    elif mode == "PULLBACK":
        reason = "[PULLBACK] Scanning EMA20/EMA50 trend pullback..."
        if spread >= 0.55:
            reason = f"[PULLBACK] Spread guard active ({spread} >= 0.55)"
        elif ml_model is not None:
            near_ema20_buy = abs(payload.ask - ema20) <= (0.45 * safe_atr)
            near_ema20_sell = abs(payload.bid - ema20) <= (0.45 * safe_atr)
            uptrend = ema20 > payload.ema50
            downtrend = ema20 < payload.ema50

            if uptrend and near_ema20_buy and 38.0 <= rsi_val <= 58.0 and prob_buy >= 0.46:
                action = "BUY"
                confidence = round(prob_buy, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[PULLBACK] Uptrend EMA20 Dip BUY ({int(prob_buy*100)}%) | "
                    f"RSI {bot_state['rsi']} | EMA20 {ema20:.2f} > EMA50 {payload.ema50:.2f}"
                )
            elif downtrend and near_ema20_sell and 42.0 <= rsi_val <= 62.0 and prob_sell >= 0.46:
                action = "SELL"
                confidence = round(prob_sell, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[PULLBACK] Downtrend EMA20 Bounce SELL ({int(prob_sell*100)}%) | "
                    f"RSI {bot_state['rsi']} | EMA20 {ema20:.2f} < EMA50 {payload.ema50:.2f}"
                )
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                trend_lbl = "UP" if uptrend else ("DOWN" if downtrend else "FLAT")
                reason = (
                    f"[PULLBACK] Waiting (Trend:{trend_lbl} | RSI:{bot_state['rsi']} | "
                    f"B:{int(prob_buy*100)}% S:{int(prob_sell*100)}%)"
                )

    elif mode == "TICK_SCALP":
        tick_vel = float(payload.tick_velocity or 0.0)
        buy_p = float(payload.buy_pressure_ratio or 0.0)
        sell_p = float(payload.sell_pressure_ratio or 0.0)
        tick_net = float(payload.tick_net_move or 0.0)

        if spread > 0.55:
            reason = (
                f"[TICK_SCALP] Spread guard active ({spread:.2f} > 0.55) | "
                f"BuyP:{int(buy_p*100)}% Vel:{tick_vel:.1f}/s Net:{tick_net:+.2f}"
            )
        else:
            vel_active = tick_vel >= 0.20
            buy_ml_ok = (ml_model is None) or (prob_buy >= 0.40)
            sell_ml_ok = (ml_model is None) or (prob_sell >= 0.40)

            if buy_p >= 0.65 and tick_net >= 0.60 and vel_active and buy_ml_ok:
                action = "BUY"
                confidence = round(max(prob_buy, buy_p), 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[TICK_SCALP] Bullish Footprint BUY | "
                    f"BuyP:{int(buy_p*100)}% Vel:{tick_vel:.1f}/s Net:{tick_net:+.2f} | ML:{int(prob_buy*100)}%"
                )
            elif sell_p >= 0.65 and tick_net <= -0.60 and vel_active and sell_ml_ok:
                action = "SELL"
                confidence = round(max(prob_sell, sell_p), 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = (
                    f"[TICK_SCALP] Bearish Footprint SELL | "
                    f"SellP:{int(sell_p*100)}% Vel:{tick_vel:.1f}/s Net:{tick_net:+.2f} | ML:{int(prob_sell*100)}%"
                )
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                reason = (
                    f"[TICK_SCALP] Standby | BuyP:{int(buy_p*100)}% SellP:{int(sell_p*100)}% "
                    f"Vel:{tick_vel:.1f}/s Net:{tick_net:+.2f}"
                )

    else:
        # NORMAL conservative XGBoost + EMA50 + RSI strategy
        reason = "[NORMAL] Market ranging — XGBoost waiting for breakout"
        if spread >= 0.45:
            reason = f"[NORMAL] Spread guard active ({spread} >= 0.45)"
        elif ml_model is not None:
            if prob_buy >= 0.55 and payload.ask > payload.ema50 and rsi_val < 72:
                action = "BUY"
                confidence = round(prob_buy, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = f"[NORMAL] XGBoost Bullish ({int(prob_buy*100)}%) | RSI {bot_state['rsi']} | Above EMA50"
            elif prob_sell >= 0.55 and payload.bid < payload.ema50 and rsi_val > 28:
                action = "SELL"
                confidence = round(prob_sell, 2)
                if mode_open_count == 0:
                    orders_to_open = 1
                reason = f"[NORMAL] XGBoost Bearish ({int(prob_sell*100)}%) | RSI {bot_state['rsi']} | Below EMA50"
            else:
                confidence = round(max(prob_buy, prob_sell, prob_hold), 2)
                reason = f"[NORMAL] Hold (Buy:{int(prob_buy*100)}% Sell:{int(prob_sell*100)}% RSI:{bot_state['rsi']})"

    entry_price = payload.ask if action == "BUY" else (payload.bid if action == "SELL" else 0.0)
    if bot_state.get("use_custom_sltp", False):
        # User explicitly enabled custom SL/TP override
        sl, tp = compute_sl_tp(action, entry_price, safe_atr)
    else:
        # Use each AI mode's own dynamic SL/TP profile (never forced to fixed 10/20)
        def_risk_mode, def_sl, def_tp = MODE_DEFAULT_SLTP.get(mode, ("ATR", 1.2, 2.2))
        sl, tp = compute_sl_tp(
            action,
            entry_price,
            safe_atr,
            sl_val=def_sl if sl_override is None else sl_override,
            tp_val=def_tp if tp_override is None else tp_override,
            risk_mode=def_risk_mode if risk_mode_override is None else risk_mode_override,
        )

    exact_comment_modes = {"SNIPER", "TICK_SCALP", "PULLBACK"}
    order_comment = mode if mode in exact_comment_modes else f"[{mode}]"
    action_xgb_prob = prob_buy if action == "BUY" else (prob_sell if action == "SELL" else prob_hold)

    return {
        "mode": mode,
        "action": action,
        "orders_to_open": orders_to_open,
        "entry_price": entry_price,
        "sl": sl,
        "tp": tp,
        "confidence": confidence,
        "xgb_prob": round(float(action_xgb_prob), 4),
        "lot_size": bot_state["lot_size"],
        "comment": order_comment,
        "signal_reason": reason,
    }

@app.post("/evaluate")
def evaluate_market(payload: CandlePayload, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    # Drain queued manual orders so the bridge executes them immediately (even if kill_switch is active)
    queued_manual = pending_manual_orders.copy()
    pending_manual_orders.clear()

    # Handle open_positions as either a detailed list of MT5 positions or legacy int count
    derived_by_mode: Optional[Dict[str, int]] = None
    if isinstance(payload.open_positions, list):
        norm_positions = _normalize_open_positions(payload.open_positions)
        bot_state["open_positions"] = norm_positions
        open_pos_count = (
            payload.open_positions_count
            if payload.open_positions_count is not None
            else len(norm_positions)
        )
        derived_by_mode = _derive_positions_by_mode(norm_positions)
    else:
        open_pos_count = (
            payload.open_positions_count
            if payload.open_positions_count is not None
            else (payload.open_positions or 0)
        )
        if open_pos_count == 0:
            bot_state["open_positions"] = []

    positions_by_mode = payload.open_positions_by_mode if payload.open_positions_by_mode is not None else derived_by_mode

    bot_state["symbol"] = payload.symbol or bot_state.get("symbol") or MT5_SYMBOL
    bot_state["open_positions_count"] = open_pos_count
    bot_state["latest_bid"] = payload.bid
    bot_state["latest_price"] = payload.ask
    bot_state["ema50"] = round(payload.ema50, 2)
    bot_state["atr"] = round(payload.atr, 2)
    bot_state["rsi"] = round(payload.rsi or 50.0, 1)
    bot_state["tick_telemetry"] = {
        "tick_velocity": round(float(payload.tick_velocity or 0.0), 2),
        "buy_pressure_ratio": round(float(payload.buy_pressure_ratio or 0.0), 3),
        "sell_pressure_ratio": round(float(payload.sell_pressure_ratio or 0.0), 3),
        "tick_net_move": round(float(payload.tick_net_move or 0.0), 2),
    }

    # Keep live broker candlestick history fresh for Live Lines View
    _merge_latest_bars(payload.latest_bars, payload.bid)

    if payload.atr > 0:
        recent_atr_window.append(payload.atr)
    if payload.macd_hist is not None:
        recent_macd_abs_window.append(abs(payload.macd_hist))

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
            "open_positions": open_pos_count,
            "currency": payload.currency or "USD",
        }
        # Daily Max Drawdown Protection ("While You Sleep" Guard)
        start_bal = bot_state["daily_start_balance"]
        if start_bal > 0:
            dd_pct = ((start_bal - equity) / start_bal) * 100.0
            if dd_pct >= bot_state["max_daily_dd_pct"]:
                dd_reason = f"Auto-Frozen: Daily Drawdown {dd_pct:.2f}% >= {bot_state['max_daily_dd_pct']}%"
                _apply_active_modes([], reason_override=dd_reason)
                return {
                    "action": "HOLD",
                    "orders_to_open": 0,
                    "orders_to_execute": [],
                    "open_positions_count": open_pos_count,
                    "target_entry_count": 0,
                    "reason": bot_state["signal_reason"],
                    "lot_size": bot_state["lot_size"],
                    "ai_mode": bot_state["ai_mode"],
                    "active_modes": bot_state["active_modes"],
                    "core_count": 0,
                    "sniper_active": False,
                    "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
                    "max_core_models": MAX_CORE_AI_MODELS,
                    "max_models": _max_models_limit(),
                    "manual_orders": queued_manual,
                }

    active_modes = list(bot_state["active_modes"])
    core_count = _count_core_modes(active_modes)
    sniper_active = _is_sniper_active(active_modes)
    target_min = sum(MODE_MIN_POSITIONS.get(m, 1) for m in active_modes)
    bot_state["min_positions_target"] = target_min

    if bot_state["kill_switch"] or not active_modes:
        bot_state["orders_to_open"] = 0
        return {
            "action": "HOLD",
            "orders_to_open": 0,
            "orders_to_execute": [],
            "open_positions_count": open_pos_count,
            "target_entry_count": 0,
            "reason": "Kill-switch active",
            "lot_size": bot_state["lot_size"],
            "ai_mode": bot_state["ai_mode"],
            "active_modes": active_modes,
            "core_count": core_count,
            "sniper_active": sniper_active,
            "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
            "max_core_models": MAX_CORE_AI_MODELS,
            "max_models": _max_models_limit(),
            "manual_orders": queued_manual,
        }

    spread = round(payload.ask - payload.bid, 3)
    safe_atr = payload.atr if payload.atr > 0 else 1.0
    ema20 = payload.ema20 if payload.ema20 is not None else payload.ask
    rsi_val = payload.rsi if payload.rsi is not None else 50.0
    macd_hist = payload.macd_hist if payload.macd_hist is not None else 0.0

    X_live = pd.DataFrame([{
        "feat_ema_spread": (ema20 - payload.ema50) / safe_atr,
        "feat_price_ema50": (payload.ask - payload.ema50) / safe_atr,
        "feat_rsi": rsi_val / 100.0,
        "feat_macd": macd_hist / safe_atr,
        "feat_momentum": (payload.momentum or 0.0) / safe_atr,
    }])

    prob_sell, prob_hold, prob_buy = 0.0, 1.0, 0.0
    if ml_model is not None:
        prob_sell, prob_hold, prob_buy = _predict_class_probs(ml_model, X_live)

    # Snapshot latest live feature vector for exact /feedback/open alignment
    latest_live_features.clear()
    latest_live_features.update({
        "feat_ema_spread": float(X_live["feat_ema_spread"].iloc[0]),
        "feat_price_ema50": float(X_live["feat_price_ema50"].iloc[0]),
        "feat_rsi": float(X_live["feat_rsi"].iloc[0]),
        "feat_macd": float(X_live["feat_macd"].iloc[0]),
        "feat_momentum": float(X_live["feat_momentum"].iloc[0]),
        "m5_atr": round(float(payload.m5_atr), 4) if payload.m5_atr is not None else None,
        "xgb_probs": {
            "buy": round(float(prob_buy), 4),
            "sell": round(float(prob_sell), 4),
            "hold": round(float(prob_hold), 4),
        },
    })

    active_cooldowns = _refresh_mode_cooldowns()
    mode_results: List[dict] = []
    orders_to_execute: List[dict] = []
    new_db_logs: List[TradeLog] = []

    def _run_mode_and_collect(mode_name: str):
        if mode_name in active_cooldowns:
            cd = active_cooldowns[mode_name]
            res_cd = {
                "mode": mode_name,
                "action": "HOLD",
                "orders_to_open": 0,
                "entry_price": 0.0,
                "sl": 0.0,
                "tp": 0.0,
                "confidence": 0.0,
                "xgb_prob": round(float(prob_hold), 4),
                "lot_size": bot_state["lot_size"],
                "comment": mode_name,
                "signal_reason": (
                    f"[{mode_name}] Loss Cooldown Active "
                    f"({cd['remaining_text']} left — {cd['consecutive_losses']} consecutive losses)"
                ),
            }
            mode_results.append(res_cd)
            last_signal_by_mode[mode_name] = "HOLD"
            return

        if positions_by_mode is not None:
            mode_open_count = int(positions_by_mode.get(mode_name, 0))
        else:
            mode_open_count = open_pos_count

        prev_mode_sig = last_signal_by_mode.get(mode_name, "HOLD")
        res_m = _evaluate_single_mode(
            mode=mode_name,
            payload=payload,
            spread=spread,
            safe_atr=safe_atr,
            ema20=ema20,
            rsi_val=rsi_val,
            macd_hist=macd_hist,
            X_live=X_live,
            prob_sell=prob_sell,
            prob_hold=prob_hold,
            prob_buy=prob_buy,
            mode_open_count=mode_open_count,
            prev_signal=prev_mode_sig,
        )
        mode_results.append(res_m)

        if res_m["action"] in ("BUY", "SELL") and res_m["orders_to_open"] >= 1:
            orders_to_execute.append({
                "mode": mode_name,
                "action": res_m["action"],
                "orders_to_open": res_m["orders_to_open"],
                "sl": res_m["sl"],
                "tp": res_m["tp"],
                "confidence": res_m["confidence"],
                "xgb_prob": res_m["xgb_prob"],
                "lot_size": res_m["lot_size"],
                "comment": res_m["comment"],
                "signal_reason": res_m["signal_reason"],
            })

        # Log to PostgreSQL when a new actionable signal triggers for this model (avoids 8s spam)
        if res_m["action"] in ("BUY", "SELL") and res_m["action"] != prev_mode_sig:
            new_db_logs.append(
                TradeLog(
                    symbol=bot_state.get("symbol") or MT5_SYMBOL,
                    action=res_m["action"],
                    price=res_m["entry_price"],
                    sl=res_m["sl"],
                    tp=res_m["tp"],
                    confidence=res_m["confidence"],
                )
            )
        last_signal_by_mode[mode_name] = res_m["action"]

    # Independent Solo Pass: SNIPER fires immediately on its own rules regardless of core AIs
    if sniper_active:
        _run_mode_and_collect(SOLO_AI_MODE)

    # Core AI Pass: evaluate each active core model independently
    for core_mode in [m for m in active_modes if m in CORE_AI_MODES]:
        _run_mode_and_collect(core_mode)

    if new_db_logs:
        db = SessionLocal()
        try:
            for item in new_db_logs:
                db.add(item)
            db.commit()
        finally:
            db.close()

    # Build primary summary across active models
    actionable = [r for r in mode_results if r["action"] in ("BUY", "SELL")]
    if actionable:
        primary = max(actionable, key=lambda r: (r["orders_to_open"] > 0, r["confidence"]))
    else:
        primary = max(mode_results, key=lambda r: r["confidence"])

    total_orders = sum(o["orders_to_open"] for o in orders_to_execute)
    if len(mode_results) == 1:
        summary_reason = mode_results[0]["signal_reason"]
    else:
        reasons_source = actionable if actionable else mode_results
        summary_reason = "  |  ".join(r["signal_reason"] for r in reasons_source)

    bot_state["last_signal"] = primary["action"]
    bot_state["confidence"] = primary["confidence"]
    bot_state["signal_reason"] = summary_reason
    bot_state["sl_price"] = primary["sl"]
    bot_state["tp_price"] = primary["tp"]
    bot_state["orders_to_open"] = total_orders

    return {
        "action": primary["action"],
        "orders_to_open": total_orders,
        "orders_to_execute": orders_to_execute,
        "open_positions_count": open_pos_count,
        "target_entry_count": target_min,
        "sl": primary["sl"],
        "tp": primary["tp"],
        "confidence": primary["confidence"],
        "lot_size": bot_state["lot_size"],
        "reason": summary_reason,
        "ai_mode": bot_state["ai_mode"],
        "active_modes": active_modes,
        "core_count": core_count,
        "sniper_active": sniper_active,
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "tick_telemetry": bot_state["tick_telemetry"],
        "mode_cooldowns": bot_state["mode_cooldowns"],
        "xgb_probs": latest_live_features.get("xgb_probs", {"buy": 0.0, "sell": 0.0, "hold": 1.0}),
        "manual_orders": queued_manual,
    }

# --- Trade Feedback & Learning Loop Endpoints ---
@app.post("/feedback/open")
def record_feedback_open(req: FeedbackOpenRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    opened_dt = _parse_iso_datetime(req.opened_at)
    hour_val = req.hour_of_day if req.hour_of_day is not None else opened_dt.hour
    mode_norm = str(req.mode or "UNKNOWN").strip().upper()
    dir_norm = str(req.direction or "BUY").strip().upper()
    symbol_val = req.symbol or bot_state.get("symbol") or MT5_SYMBOL

    db = SessionLocal()
    try:
        existing = db.query(TradeFeedback).filter(TradeFeedback.ticket == req.ticket).first()
        if existing is None:
            row = TradeFeedback(
                ticket=req.ticket,
                symbol=symbol_val,
                mode=mode_norm,
                direction=dir_norm,
                entry_price=round(float(req.entry_price), 2),
                exit_price=None,
                profit=None,
                outcome=None,
                spread=round(float(req.spread), 4) if req.spread is not None else None,
                m15_rsi=round(float(req.m15_rsi), 2) if req.m15_rsi is not None else None,
                m15_atr=round(float(req.m15_atr), 4) if req.m15_atr is not None else None,
                m5_atr=round(float(req.m5_atr), 4) if req.m5_atr is not None else None,
                buy_pressure_ratio=round(float(req.buy_pressure_ratio), 4) if req.buy_pressure_ratio is not None else None,
                sell_pressure_ratio=round(float(req.sell_pressure_ratio), 4) if req.sell_pressure_ratio is not None else None,
                tick_velocity=round(float(req.tick_velocity), 3) if req.tick_velocity is not None else None,
                xgb_prob=round(float(req.xgb_prob), 4) if req.xgb_prob is not None else None,
                hour_of_day=int(hour_val),
                opened_at=opened_dt,
                closed_at=None,
            )
            db.add(row)
        else:
            existing.symbol = symbol_val
            existing.mode = mode_norm
            existing.direction = dir_norm
            existing.entry_price = round(float(req.entry_price), 2)
            existing.spread = round(float(req.spread), 4) if req.spread is not None else existing.spread
            existing.m15_rsi = round(float(req.m15_rsi), 2) if req.m15_rsi is not None else existing.m15_rsi
            existing.m15_atr = round(float(req.m15_atr), 4) if req.m15_atr is not None else existing.m15_atr
            existing.m5_atr = round(float(req.m5_atr), 4) if req.m5_atr is not None else existing.m5_atr
            existing.buy_pressure_ratio = (
                round(float(req.buy_pressure_ratio), 4)
                if req.buy_pressure_ratio is not None
                else existing.buy_pressure_ratio
            )
            existing.sell_pressure_ratio = (
                round(float(req.sell_pressure_ratio), 4)
                if req.sell_pressure_ratio is not None
                else existing.sell_pressure_ratio
            )
            existing.tick_velocity = (
                round(float(req.tick_velocity), 3)
                if req.tick_velocity is not None
                else existing.tick_velocity
            )
            existing.xgb_prob = round(float(req.xgb_prob), 4) if req.xgb_prob is not None else existing.xgb_prob
            existing.hour_of_day = int(hour_val)
            existing.opened_at = opened_dt
        db.commit()
    finally:
        db.close()

    # Cache exact XGBoost feature vector for this ticket
    safe_atr = float(req.m15_atr) if (req.m15_atr and req.m15_atr > 0) else 1.0
    if req.ema20 is not None and req.ema50 is not None:
        feat_snap = {
            "feat_ema_spread": (float(req.ema20) - float(req.ema50)) / safe_atr,
            "feat_price_ema50": (float(req.entry_price) - float(req.ema50)) / safe_atr,
            "feat_rsi": float(req.m15_rsi if req.m15_rsi is not None else 50.0) / 100.0,
            "feat_macd": float(req.macd_hist or 0.0) / safe_atr,
            "feat_momentum": float(req.momentum or 0.0) / safe_atr,
        }
    elif all(k in latest_live_features for k in FEATURE_COLS):
        feat_snap = {k: float(latest_live_features[k]) for k in FEATURE_COLS}
    else:
        feat_snap = None

    if feat_snap is not None:
        feedback_feature_cache[str(req.ticket)] = feat_snap
        _save_feedback_cache()

    print(
        f"[FEEDBACK OPEN] ticket={req.ticket} mode={mode_norm} {dir_norm} @ {req.entry_price:.2f} "
        f"| spread={req.spread} rsi={req.m15_rsi} m15_atr={req.m15_atr} m5_atr={req.m5_atr} "
        f"xgb={req.xgb_prob} hr={hour_val}"
    )
    return {
        "status": "recorded",
        "ticket": req.ticket,
        "symbol": symbol_val,
        "mode": mode_norm,
        "direction": dir_norm,
        "hour_of_day": int(hour_val),
    }

@app.post("/feedback/close")
def record_feedback_close(req: FeedbackCloseRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    closed_dt = _parse_iso_datetime(req.closed_at)
    outcome_val = 1 if float(req.profit) > 0 else 0

    db = SessionLocal()
    try:
        row = db.query(TradeFeedback).filter(TradeFeedback.ticket == req.ticket).first()
        if row is None:
            return {"status": "not_found", "ticket": req.ticket}

        already_closed = row.outcome is not None
        row.exit_price = round(float(req.exit_price), 2)
        row.profit = round(float(req.profit), 2)
        row.outcome = outcome_val
        row.closed_at = closed_dt
        db.commit()

        mode_name = row.mode
        cooldowns = _refresh_mode_cooldowns(db)
    finally:
        db.close()

    outcome_lbl = "WIN" if outcome_val == 1 else "LOSS"
    if not already_closed:
        print(
            f"[FEEDBACK CLOSE] ticket={req.ticket} mode={mode_name} exit={req.exit_price:.2f} "
            f"profit={req.profit:+.2f} -> {outcome_lbl}"
        )
        if mode_name in cooldowns:
            print(f"[LOSS COOLDOWN TRIGGERED] {cooldowns[mode_name]['reason']}")

    return {
        "status": "already_closed" if already_closed else "closed",
        "ticket": req.ticket,
        "mode": mode_name,
        "exit_price": round(float(req.exit_price), 2),
        "profit": round(float(req.profit), 2),
        "outcome": outcome_val,
        "mode_cooldowns": cooldowns,
    }

@app.post("/model/retrain-from-feedback")
def retrain_from_feedback():
    global ml_model, rf_model, et_model

    db = SessionLocal()
    try:
        closed_rows = (
            db.query(TradeFeedback)
            .filter(TradeFeedback.outcome.isnot(None))
            .order_by(TradeFeedback.closed_at.asc(), TradeFeedback.opened_at.asc())
            .all()
        )
        open_count = db.query(TradeFeedback).filter(TradeFeedback.outcome.is_(None)).count()
    finally:
        db.close()

    total_closed = len(closed_rows)
    total_wins = sum(1 for r in closed_rows if r.outcome == 1)
    total_losses = total_closed - total_wins
    overall_wr = round((total_wins / total_closed) * 100.0, 2) if total_closed > 0 else 0.0

    # 1) Per-mode win rate & PnL breakdown
    mode_buckets: Dict[str, dict] = {}
    for r in closed_rows:
        m = str(r.mode or "UNKNOWN").upper()
        b = mode_buckets.setdefault(m, {"total": 0, "wins": 0, "losses": 0, "total_profit": 0.0})
        b["total"] += 1
        if r.outcome == 1:
            b["wins"] += 1
        else:
            b["losses"] += 1
        b["total_profit"] += float(r.profit or 0.0)

    per_mode: Dict[str, dict] = {}
    for m, b in sorted(mode_buckets.items()):
        wr = round((b["wins"] / b["total"]) * 100.0, 2) if b["total"] > 0 else 0.0
        per_mode[m] = {
            "total": b["total"],
            "wins": b["wins"],
            "losses": b["losses"],
            "win_rate_pct": wr,
            "total_profit": round(b["total_profit"], 2),
            "avg_profit": round(b["total_profit"] / b["total"], 2) if b["total"] > 0 else 0.0,
        }

    # 2) Average spread on losses vs wins
    loss_spreads = [float(r.spread) for r in closed_rows if r.outcome == 0 and r.spread is not None]
    win_spreads = [float(r.spread) for r in closed_rows if r.outcome == 1 and r.spread is not None]
    avg_spread_losses = round(float(np.mean(loss_spreads)), 4) if loss_spreads else None
    avg_spread_wins = round(float(np.mean(win_spreads)), 4) if win_spreads else None

    # 3) Worst trading hours (UTC)
    hour_buckets: Dict[int, dict] = {}
    for r in closed_rows:
        hr = r.hour_of_day if r.hour_of_day is not None else (r.opened_at.hour if r.opened_at else 0)
        hb = hour_buckets.setdefault(int(hr), {"hour_of_day": int(hr), "total": 0, "wins": 0, "losses": 0, "total_profit": 0.0})
        hb["total"] += 1
        if r.outcome == 1:
            hb["wins"] += 1
        else:
            hb["losses"] += 1
        hb["total_profit"] += float(r.profit or 0.0)

    worst_hours = []
    for hr, hb in hour_buckets.items():
        wr = round((hb["wins"] / hb["total"]) * 100.0, 2) if hb["total"] > 0 else 0.0
        worst_hours.append({
            "hour_of_day": hr,
            "hour_label": f"{hr:02d}:00 UTC",
            "total": hb["total"],
            "wins": hb["wins"],
            "losses": hb["losses"],
            "win_rate_pct": wr,
            "total_profit": round(hb["total_profit"], 2),
        })
    worst_hours.sort(key=lambda x: (x["win_rate_pct"], x["total_profit"], -x["losses"]))

    # Print diagnostic report to backend stdout logs
    print("=" * 68)
    print(f"[FEEDBACK ANALYTICS] Closed Trades: {total_closed} (Open: {open_count}) | Overall WR: {overall_wr}% ({total_wins}W / {total_losses}L)")
    print("[FEEDBACK ANALYTICS] Per-Mode Win Rate:")
    if per_mode:
        for m, stats in per_mode.items():
            print(
                f"  - {m:<12} | {stats['total']:>3} trades ({stats['wins']}W/{stats['losses']}L) "
                f"| WR: {stats['win_rate_pct']:>5.1f}% | PnL: {stats['total_profit']:+.2f}"
            )
    else:
        print("  - (no closed trades recorded yet)")
    print(
        f"[FEEDBACK ANALYTICS] Avg Spread on Losses: {avg_spread_losses if avg_spread_losses is not None else 'N/A'} "
        f"| Avg Spread on Wins: {avg_spread_wins if avg_spread_wins is not None else 'N/A'}"
    )
    print("[FEEDBACK ANALYTICS] Worst Trading Hours (UTC):")
    if worst_hours:
        for h in worst_hours[:5]:
            print(
                f"  - {h['hour_label']} | {h['total']} trades ({h['wins']}W/{h['losses']}L) "
                f"| WR: {h['win_rate_pct']:>5.1f}% | PnL: {h['total_profit']:+.2f}"
            )
    else:
        print("  - (no hourly data yet)")

    retrained = False
    if total_closed >= MIN_RETRAIN_CLOSED_TRADES:
        X_hist, y_hist = _build_historical_training_data(historical_bars)
        w_hist = np.ones(len(X_hist), dtype=float)

        fb_rows_feat = []
        fb_targets = []
        fb_weights = []
        denom = max(total_closed - 1, 1)
        for idx, r in enumerate(closed_rows):
            fb_rows_feat.append(_extract_feedback_features(r))
            direction = str(r.direction or "").upper()
            if r.outcome == 1:
                y_cls = 2 if direction == "BUY" else 0
            else:
                # Failed entry -> teach XGBoost to HOLD/abstain under these market conditions
                y_cls = 1
            fb_targets.append(y_cls)
            # Sample weight ramps up smoothly to favor more recent live outcomes (2.5 -> 6.0)
            recency_frac = idx / denom
            fb_weights.append(2.5 + 3.5 * (recency_frac ** 1.5))

        X_fb = pd.DataFrame(fb_rows_feat)[FEATURE_COLS]
        y_fb = np.array(fb_targets, dtype=int)
        w_fb = np.array(fb_weights, dtype=float)

        X_combined = pd.concat([X_hist, X_fb], ignore_index=True)
        y_combined = np.concatenate([y_hist, y_fb])
        w_combined = np.concatenate([w_hist, w_fb])

        ml_model, rf_model, et_model = _fit_and_save_models(X_combined, y_combined, sample_weight=w_combined)
        retrained = True
        bot_state["model_status"] = f"XGBoost Retrained ({total_closed} live trades + {len(X_hist)} bars)"
        message = (
            f"Retrained XGBoost & Ensemble using {total_closed} closed live trades "
            f"(recency weights 2.5x–6.0x) + {len(X_hist)} historical bars."
        )
        print(f"[FEEDBACK RETRAIN] SUCCESS: {message}")
    else:
        message = (
            f"Analytics computed from {total_closed} closed trade(s). "
            f"Need at least {MIN_RETRAIN_CLOSED_TRADES} closed trades to retrain XGBoost "
            f"({MIN_RETRAIN_CLOSED_TRADES - total_closed} more needed)."
        )
        print(f"[FEEDBACK RETRAIN] SKIPPED: {message}")
    print("=" * 68)

    return {
        "retrained": retrained,
        "min_required": MIN_RETRAIN_CLOSED_TRADES,
        "closed_trades": total_closed,
        "open_trades": open_count,
        "wins": total_wins,
        "losses": total_losses,
        "overall_win_rate_pct": overall_wr,
        "per_mode": per_mode,
        "avg_spread_on_losses": avg_spread_losses,
        "avg_spread_on_wins": avg_spread_wins,
        "worst_trading_hours": worst_hours[:8],
        "model_status": bot_state["model_status"],
        "message": message,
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

@app.get("/open-positions")
def get_open_positions():
    return {
        "open_positions": bot_state["open_positions"],
        "count": len(bot_state["open_positions"]),
        "latest_price": bot_state["latest_price"],
        "latest_bid": bot_state["latest_bid"],
    }

@app.get("/history")
def get_history_candles(limit: int = Query(500, ge=20, le=600)):
    candles, source = _format_history_candles(limit=limit)
    return {
        "candles": candles,
        "source": source,
        "count": len(candles),
        "latest_price": bot_state["latest_price"],
        "latest_bid": bot_state["latest_bid"],
        "last_signal": bot_state["last_signal"],
        "ema50": bot_state["ema50"],
        "sl_price": bot_state["sl_price"],
        "tp_price": bot_state["tp_price"],
    }

@app.get("/logs")
def get_logs(
    start_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
    limit: int = Query(100, ge=1, le=1000),
):
    db = SessionLocal()
    try:
        query = db.query(TradeLog)
        query = _apply_log_date_filters(query, start_date, end_date)
        logs = query.order_by(TradeLog.id.desc()).limit(limit).all()
        cooldowns = _refresh_mode_cooldowns(db)
    finally:
        db.close()
    return {
        "ai_mode": bot_state["ai_mode"],
        "active_modes": bot_state["active_modes"],
        "core_count": _count_core_modes(bot_state["active_modes"]),
        "sniper_active": _is_sniper_active(bot_state["active_modes"]),
        "multi_ai_unlocked": bot_state["multi_ai_unlocked"],
        "max_core_models": MAX_CORE_AI_MODELS,
        "max_models": _max_models_limit(),
        "open_positions": bot_state["open_positions"],
        "tick_telemetry": bot_state["tick_telemetry"],
        "mode_cooldowns": cooldowns,
        "state": bot_state,
        "logs": logs,
    }

@app.get("/logs/export")
def export_logs_csv(
    start_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
):
    db = SessionLocal()
    try:
        query = db.query(TradeLog)
        query = _apply_log_date_filters(query, start_date, end_date)
        rows = query.order_by(TradeLog.id.desc()).all()
    finally:
        db.close()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ID", "Symbol", "Action", "Entry Price", "SL", "TP", "Confidence", "Created At"])
    for row in rows:
        created_str = row.created_at.strftime("%Y-%m-%d %H:%M:%S") if row.created_at else ""
        writer.writerow([
            row.id,
            row.symbol or "XAUUSD",
            row.action,
            f"{float(row.price):.2f}",
            f"{float(row.sl):.2f}",
            f"{float(row.tp):.2f}",
            f"{float(row.confidence):.2f}",
            created_str,
        ])

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="xauusd_trade_history.csv"'},
    )

@app.delete("/logs")
def clear_logs(
    mode: Optional[str] = Query(None, description="Use 'all' to delete all trade history rows"),
    start_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="ISO date YYYY-MM-DD"),
    confirm: bool = Query(False, description="Set true to confirm deletion"),
    x_api_key: Optional[str] = Header(None),
):
    if x_api_key != API_KEY and not confirm:
        raise HTTPException(
            status_code=401,
            detail="Confirmation (confirm=true) or valid x-api-key header required to clear logs",
        )

    db = SessionLocal()
    try:
        query = db.query(TradeLog)
        clear_mode = (mode or "").strip().lower()
        if clear_mode != "all" and (start_date or end_date):
            query = _apply_log_date_filters(query, start_date, end_date)
        deleted_count = query.delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()

    return {
        "status": "cleared",
        "deleted": int(deleted_count),
        "mode": clear_mode or ("range" if (start_date or end_date) else "all"),
    }
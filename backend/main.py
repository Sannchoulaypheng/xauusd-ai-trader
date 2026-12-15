import os
from datetime import datetime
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

app = FastAPI(title="XAUUSD AI Trading Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bot_state = {"kill_switch": False, "latest_price": 0.0, "last_signal": "HOLD"}

class CandlePayload(BaseModel):
    bid: float
    ask: float
    ema50: float
    atr: float

@app.get("/health")
def health():
    return {"status": "ok", "kill_switch": bot_state["kill_switch"]}

@app.post("/kill-switch")
def toggle_kill_switch(active: bool):
    bot_state["kill_switch"] = active
    return {"kill_switch": bot_state["kill_switch"]}

@app.post("/evaluate")
def evaluate_market(payload: CandlePayload, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    bot_state["latest_price"] = payload.ask

    if bot_state["kill_switch"]:
        return {"action": "HOLD", "reason": "Kill-switch active"}

    action = "HOLD"
    sl = 0.0
    tp = 0.0
    confidence = 0.50

    if payload.ask > payload.ema50 and (payload.ask - payload.bid) < 0.35:
        action = "BUY"
        sl = round(payload.ask - (1.5 * payload.atr), 2)
        tp = round(payload.ask + (3.0 * payload.atr), 2)
        confidence = 0.72

    bot_state["last_signal"] = action

    if action != "HOLD":
        db = SessionLocal()
        db.add(TradeLog(action=action, price=payload.ask, sl=sl, tp=tp, confidence=confidence))
        db.commit()
        db.close()

    return {"action": action, "sl": sl, "tp": tp, "confidence": confidence}

@app.get("/logs")
def get_logs():
    db = SessionLocal()
    logs = db.query(TradeLog).order_by(TradeLog.id.desc()).limit(20).all()
    db.close()
    return {"state": bot_state, "logs": logs}
import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("XAUUSD-Quant-Engine")
API_BASE = "http://127.0.0.1:8150"
HEADERS = {"x-api-key": "my-secret-bridge-key"}

@mcp.tool()
def get_live_bot_status() -> dict:
    """Fetch live Gold price, XGBoost signal, MT5 account balance, and recent PostgreSQL logs."""
    return requests.get(f"{API_BASE}/logs", timeout=5).json()

@mcp.tool()
def update_auto_sl_tp(risk_mode: str, sl_value: float, tp_value: float, lot_size: float) -> dict:
    """Update live Auto Stop Loss, Take Profit, and Lot Size. risk_mode must be 'FIXED_USD' or 'ATR'."""
    payload = {
        "risk_mode": risk_mode,
        "custom_sl_value": sl_value,
        "custom_tp_value": tp_value,
        "lot_size": lot_size,
    }
    return requests.post(f"{API_BASE}/risk-config", json=payload, timeout=5).json()

@mcp.tool()
def run_gold_backtest(initial_balance: float = 10000.0, lot_size: float = 0.01, sl_points: float = 10.0, tp_points: float = 20.0, bars: int = 500) -> dict:
    """Run an M15 historical backtest on synced MT5 XAUUSD candles and return win rate, net profit, and drawdown."""
    payload = {
        "initial_balance": initial_balance,
        "lot_size": lot_size,
        "sl_points": sl_points,
        "tp_points": tp_points,
        "bars": bars,
    }
    return requests.post(f"{API_BASE}/backtest", json=payload, timeout=10).json()

@mcp.tool()
def set_emergency_kill_switch(active: bool) -> dict:
    """Enable (True) or disable (False) the emergency trading kill-switch."""
    return requests.post(f"{API_BASE}/kill-switch?active={str(active).lower()}", timeout=5).json()

if __name__ == "__main__":
    mcp.run()
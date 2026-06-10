from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/forecast/{sym}")
def forecast(sym: str, model: str = "arima", horizon: int = 30):
    sym = sym.upper()
    if not services.known_ticker(sym):
        raise HTTPException(404, f"unknown ticker: {sym}")
    out = services.forecast(sym, model=model, horizon=horizon)
    if out is None:
        raise HTTPException(400, "unknown model")
    return out

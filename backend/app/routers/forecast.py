from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/forecast/{sym}")
def forecast(sym: str, model: str = "arima", horizon: int = 30):
    out = services.forecast(sym.upper(), model=model, horizon=horizon)
    if out is None:
        raise HTTPException(400, "unknown model")
    return out

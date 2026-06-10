from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/predict/{sym}")
def predict(sym: str):
    sym = sym.upper()
    if not services.known_ticker(sym):
        raise HTTPException(404, f"unknown ticker: {sym}")
    out = services.predict_return(sym)
    if out is None:
        raise HTTPException(503, "regressor unavailable")
    return out

@router.get("/predict/{sym}/history")
def predict_history(sym: str, n: int = 120):
    sym = sym.upper()
    if not services.known_ticker(sym):
        raise HTTPException(404, f"unknown ticker: {sym}")
    out = services.predict_history(sym, n)
    if out is None:
        raise HTTPException(503, "regressor unavailable")
    return out

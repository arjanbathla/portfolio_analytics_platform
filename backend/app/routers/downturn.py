from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/downturn/{sym}")
def downturn(sym: str):
    sym = sym.upper()
    if not services.known_ticker(sym):
        raise HTTPException(404, f"unknown ticker: {sym}")
    out = services.predict_downturn(sym)
    if out is None:
        raise HTTPException(503, "classifier unavailable")
    return out

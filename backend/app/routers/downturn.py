from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/downturn/{sym}")
def downturn(sym: str):
    out = services.predict_downturn(sym.upper())
    if out is None:
        raise HTTPException(503, "classifier unavailable or no data")
    return out

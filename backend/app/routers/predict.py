from fastapi import APIRouter, HTTPException
from backend.app import services
router = APIRouter()

@router.get("/predict/{sym}")
def predict(sym: str):
    out = services.predict_return(sym.upper())
    if out is None:
        raise HTTPException(503, "regressor unavailable or no data")
    return out

@router.get("/predict/{sym}/history")
def predict_history(sym: str, n: int = 120):
    out = services.predict_history(sym.upper(), n)
    if out is None:
        raise HTTPException(503, "regressor unavailable or no data")
    return out

from fastapi import APIRouter
from backend.app import services
router = APIRouter()

@router.get("/tickers")
def tickers():
    return services.list_tickers()

@router.get("/tickers/{sym}/info")
def info(sym: str):
    return services.ticker_info(sym.upper())

from fastapi import APIRouter, HTTPException
from backend.app import services
from backend.app.schemas import PortfolioRequest
router = APIRouter()

@router.post("/portfolio")
def portfolio(req: PortfolioRequest):
    if not services.regressor_available():
        raise HTTPException(503, "regressor unavailable")
    return services.portfolio([t.upper() for t in req.tickers])

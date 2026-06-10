from fastapi import APIRouter
from backend.app import services
from backend.app.schemas import PortfolioRequest
router = APIRouter()

@router.post("/portfolio")
def portfolio(req: PortfolioRequest):
    return services.portfolio([t.upper() for t in req.tickers])

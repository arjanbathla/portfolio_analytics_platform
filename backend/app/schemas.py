from pydantic import BaseModel

class PortfolioRequest(BaseModel):
    tickers: list[str]

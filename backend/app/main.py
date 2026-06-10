import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from backend.app.routers import (health, tickers, predict, forecast,
                                 downturn, portfolio, metrics)

app = FastAPI(title="Portfolio Analytics API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response

for r in (health, tickers, predict, forecast, downturn, portfolio, metrics):
    app.include_router(r.router)

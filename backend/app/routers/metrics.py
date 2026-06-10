from fastapi import APIRouter
from backend.app import services
router = APIRouter()

@router.get("/metrics")
def metrics():
    return services.get_metrics()

from fastapi import APIRouter

router = APIRouter(prefix="/utils", tags=["utils"])


@router.get("/health")
async def health():
    """
        Service health check
    """
    return {"status": "ok", "service": "forecasting-api"}


@router.get("/models")
async def models():
    return {"models":["ARMA","ARIMA","ARMAX","ARIMAX"]}

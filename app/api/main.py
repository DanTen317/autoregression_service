from fastapi import APIRouter, FastAPI
from app.api.routes import forecast, utils

api_router = APIRouter()
api_router.include_router(forecast.router)
api_router.include_router(utils.router)

app = FastAPI(
    title="Forecasting API",
    description="Сервис автоматического анализа временных рядов с поддержкой экзогенных факторов",
    version="1.0.0"
)
app.include_router(api_router)

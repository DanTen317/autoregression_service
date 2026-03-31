import pandas as pd
from fastapi import APIRouter, HTTPException

from app.analysis import generate_report
from app.analysis.time_series_forecasting import TimeSeriesForecast
from app.schemas.request import ForecastRequest
from app.schemas.response import ForecastResponse, ForecastPointResponse

router = APIRouter(prefix="/forecast", tags=["forecast"])

@router.post("/",response_model=ForecastResponse)
async def predict(request: ForecastRequest):
    """
    Принимает временной ряд и (опционально) экзогенные факторы.
    Возвращает:
    - Оптимальные параметры модели (p, d, q)
    - Тип определенного тренда
    - Детальный статистический отчет
    - Прогноз с доверительными интервалами
    """
    try:
        # 1. Преобразование основного ряда в Pandas Series
        history_df = pd.DataFrame([p.dict() for p in request.data])
        history_df['date'] = pd.to_datetime(history_df['date'])
        history_df.set_index('date', inplace=True)
        y = history_df['value']

        # 2. Обработка исторических экзогенных факторов (если есть)
        exog_df = None
        if request.exog:
            exog_data = []
            for p in request.exog:
                item = p.features.copy()
                item['date'] = p.date
                exog_data.append(item)
            exog_df = pd.DataFrame(exog_data)
            exog_df['date'] = pd.to_datetime(exog_df['date'])
            exog_df.set_index('date', inplace=True)

        # 3. Обработка будущих экзогенных факторов (обязательно для ARIMAX)
        exog_future_df = None
        if request.exog_future:
            future_data = []
            for p in request.exog_future:
                item = p.features.copy()
                item['date'] = p.date
                future_data.append(item)
            exog_future_df = pd.DataFrame(future_data)
            exog_future_df['date'] = pd.to_datetime(exog_future_df['date'])
            exog_future_df.set_index('date', inplace=True)

        # Валидация наличия exog_future
        if exog_df is not None and (exog_future_df is None or len(exog_future_df) != request.steps):
            raise HTTPException(
                status_code=400,
                detail=f"Для модели с внешними факторами необходимо передать exog_future длиной {request.steps}"
            )

        # 4. Запуск аналитического пайплайна
        service = TimeSeriesForecast(data=y, exog=exog_df)

        best_model = service.run_full_analysis(p_max=request.p_max, q_max=request.q_max)

        if best_model is None:
            raise HTTPException(status_code=500, detail="Не удалось подобрать стабильную модель для данных")

        # 5. Расчет прогноза
        forecast_df = service.forecast(steps=request.steps, exog_future=exog_future_df)

        # Превращаем результат прогноза в список объектов для ответа
        forecast_points = []
        for idx, row in forecast_df.iterrows():
            forecast_points.append(ForecastPointResponse(
                date=str(idx.date()),
                mean=round(row['mean'], 4),
                mean_ci_lower=round(row['mean_ci_lower'], 4),
                mean_ci_upper=round(row['mean_ci_upper'], 4)
            ))

        # 6. Формирование финального ответа
        return ForecastResponse(
            best_order=service.best_order,
            detected_trend=service.trend,
            report=generate_report(best_model, y),
            forecast=forecast_points
        )

    except Exception as e:
        # Логируем ошибку и возвращаем 500
        print(f"Error during forecasting: {e}")
        raise HTTPException(status_code=500, detail=str(e))
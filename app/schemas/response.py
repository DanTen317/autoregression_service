from typing import Tuple, List

from pydantic import BaseModel, Field

from app.schemas.report import ModelReport


class ForecastPointResponse(BaseModel):
    """Точка рассчитанного прогноза."""
    date: str = Field(..., description="Дата прогноза")
    mean: float = Field(..., description="Точечное прогнозное значение")
    mean_ci_lower: float = Field(..., description="Нижняя граница 95% доверительного интервала")
    mean_ci_upper: float = Field(..., description="Верхняя граница 95% доверительного интервала")

class ForecastResponse(BaseModel):
    """Итоговый ответ сервиса прогнозирования."""
    best_order: Tuple[int, int, int] = Field(
        ...,
        examples=[(1, 1, 0)],
        description="Оптимальные параметры (p, d, q), найденные алгоритмом"
    )
    detected_trend: str = Field(
        ...,
        examples=["ct"],
        description="Выявленный тип тренда: n (нет), c (константа), ct (линейный), ctt (квадратичный)"
    )
    report: ModelReport = Field(..., description="Статистические показатели обученной модели")
    forecast: List[ForecastPointResponse] = Field(..., description="Результаты прогнозирования")

    class Config:
        """Пример ответа для документации."""
        schema_extra = {
            "example": {
                "best_order": [1, 1, 2],
                "detected_trend": "c",
                "report": {
                    "summary": {
                        "dependent_variable": "Sales",
                        "observations": 48,
                        "aic": 156.4,
                        "log_likelihood": -75.2
                    },
                    "coefficients": [
                        {"variable": "const", "coefficient": 10.5, "std_err": 2.1, "t_stat": 5.0, "p_value": 0.0001},
                        {"variable": "AR(1)", "coefficient": 0.85, "std_err": 0.05, "t_stat": 17.0, "p_value": 0.0}
                    ],
                    "statistics": {
                        "r_squared": 0.89,
                        "sum_squared_resid": 1240.5,
                        "durbin_watson": 2.05,
                        "mean_dependent_var": 450.2
                    }
                },
                "forecast": [
                    {"date": "2024-05-01", "mean": 460.5, "mean_ci_lower": 445.0, "mean_ci_upper": 476.0}
                ]
            }
        }
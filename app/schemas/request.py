from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Tuple
from app.schemas.base import DataPoint, ExogPoint


class ForecastRequest(BaseModel):
    """Запрос на обучение модели и расчет прогноза."""
    data: List[DataPoint] = Field(..., description="Исторические данные целевого ряда")
    exog: Optional[List[ExogPoint]] = Field(None,
                                            description="Исторические значения внешних факторов (необязательно, если их нет)")

    steps: int = Field(5, ge=1, le=100, description="Количество шагов прогноза вперед")
    exog_future: Optional[List[ExogPoint]] = Field(
        None,
        description="Значения внешних факторов на период прогноза (обязательно, если используется exog)"
    )

    p_max: int = Field(3, ge=0, le=10, description="Максимальный порядок авторегрессии (p) для Grid Search")
    q_max: int = Field(3, ge=0, le=10, description="Максимальный порядок скользящего среднего (q) для Grid Search")

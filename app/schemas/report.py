from typing import List

from pydantic import BaseModel, Field


class CoefficientDetail(BaseModel):
    """Детальная информация о коэффициенте модели."""
    variable: str = Field(..., description="Имя переменной (константа, тренд, лаги или внешние факторы)")
    coefficient: float = Field(..., description="Оценка коэффициента (Coefficient)")
    std_err: float = Field(..., description="Стандартная ошибка (Std. Error)")
    t_stat: float = Field(..., description="t-статистика Стьюдента (t-Statistic)")
    p_value: float = Field(..., description="Уровень значимости (Prob.)")

class ReportSummary(BaseModel):
    """Общие метаданные обученной модели."""
    dependent_variable: str = Field(..., description="Имя зависимой переменной")
    observations: int = Field(..., description="Количество использованных наблюдений")
    aic: float = Field(..., description="Информационный критерий Акаике (AIC)")
    log_likelihood: float = Field(..., description="Логарифмическая функция правдоподобия")

class ReportStatistics(BaseModel):
    """Статистики качества подгонки модели."""
    r_squared: float = Field(..., description="Коэффициент детерминации (R-squared)")
    sum_squared_resid: float = Field(..., description="Сумма квадратов остатков (Sum squared resid)")
    durbin_watson: float = Field(..., description="Статистика Дарбина-Уотсона (тест на автокорреляцию)")
    mean_dependent_var: float = Field(..., description="Среднее значение зависимой переменной")

class ModelReport(BaseModel):
    """Полный статистический отчет по модели."""
    summary: ReportSummary
    coefficients: List[CoefficientDetail]
    statistics: ReportStatistics

import numpy as np
import pandas as pd
from statsmodels.stats.stattools import durbin_watson

from app.schemas import ModelReport, CoefficientDetail, ReportSummary, ReportStatistics


def generate_report(results, data_series: pd.Series) -> ModelReport:
    """Генерирует статистический отчет на основе результатов statsmodels."""

    # 1. Список коэффициентов
    coef_details = []
    for name in results.params.index:
        coef_details.append(CoefficientDetail(
            variable=name,
            coefficient=round(float(results.params[name]), 6),
            std_err=round(float(results.bse[name]), 6),
            t_stat=round(float(results.tvalues[name]), 4),
            p_value=round(float(results.pvalues[name]), 4)
        ))

    # 2. Расчет R-squared (через остатки)
    residuals = results.resid
    ssr = np.sum(residuals ** 2)
    # Берем данные после "прогрева" модели (учет лагов)
    y_true = data_series.iloc[results.loglikelihood_burn:]
    sst = np.sum((y_true - y_true.mean()) ** 2)
    r_squared = 1 - (ssr / sst) if sst != 0 else 0

    # 3. Сборка объекта отчета
    return ModelReport(
        summary=ReportSummary(
            dependent_variable=data_series.name or "D(y)",
            observations=int(results.nobs),
            aic=round(float(results.aic), 4),
            log_likelihood=round(float(results.llf), 4)
        ),
        coefficients=coef_details,
        statistics=ReportStatistics(
            r_squared=round(float(r_squared), 4),
            sum_squared_resid=round(float(ssr), 2),
            durbin_watson=round(float(durbin_watson(residuals)), 4),
            mean_dependent_var=round(float(y_true.mean()), 4)
        )
    )
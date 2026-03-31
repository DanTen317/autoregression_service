import itertools
import warnings
import logging
from typing import Optional, Tuple

import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelOptimizer:
    """
    Класс для автоматического подбора параметров модели ARIMA.

    Использует метод исчерпывающего поиска (Grid Search) по информационной
    метрике AIC для нахождения оптимальных порядков p и q.
    """

    def __init__(self, data: pd.Series, exog: Optional[pd.DataFrame] = None):
        """

        :param data: Временной ряд.
        :param exog: Внешние факторы.
        """

        self.data = data
        self.exog = exog
        self.best_aic = float("inf")
        self.best_order = None
        self.best_model = None

    def _evaluate_one_model(self, order: Tuple[int, int, int], trend: str) -> Tuple[
        Tuple, float, Optional[ARIMAResults]]:
        """Вспомогательный метод для оценки одной модели (для параллельности вычислений)."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(self.data,
                              exog=self.exog,
                              order=order,
                              trend=trend
                              )
                results = model.fit()
                return order, results.aic, results
        except Exception:
            return order, float("inf"), None

    def _get_arima_trend(self, trend_spec: str, d: int):
        """
        Корректирует спецификацию тренда в зависимости от d.
        statsmodels требует:
        d=0: 'n', 'c', 't', 'ct'
        d>0: константа 'c' превращается в тренд для исходного ряда.
        """
        if d == 0:
            # Для ARMA (d=0) используем как есть
            if trend_spec == 'ctt': return 'ct'  # ARIMA не очень любит квадратичные тренды напрямую
            return 'n' if trend_spec == 'n' else trend_spec

        if d >= 1:
            # Если ряд дифференцирован:
            # 'c' в разностях = 't' (линейный тренд) в исходных данных
            # 'n' в разностях = 'c' (константа) в исходных данных
            if trend_spec == 'ct' or trend_spec == 'ctt':
                return 't'  # Оставляем линейный тренд
            elif trend_spec == 'c':
                return 'c'  # Это даст линейный дрейф в исходных данных
            else:
                return 'n'
        return 'n'

    def find_best_params(self, p_range: range, q_range: range, d: int, trend_spec: str, n_jobs: int = -1):
        """
        Ручной Grid Search по AIC.
        :param p_range: Диапазон значений p. Например, range(0, 4)
        :param q_range: Диапазон значений q.
        :param d: Порядок интегрирования.
        :param trend_spec: Спецификация тренда ('n', 'c', 'ct', 'ctt')
        :param n_jobs: Количество ядер для расчетов (-1 - все свободные).

        :return: (best_order, best_model)
        """
        # Преобразуем спецификацию тренда для совместимости с ARIMA statsmodels
        # ARIMA принимает: 'n', 'c', 'ct'
        corrected_trend = self._get_arima_trend(trend_spec, d)

        # Создаем сетку параметров (p, d, q)
        pdq_combinations = list(itertools.product(p_range, [d], q_range))

        logger.info(f"Stating Grid Search: {len(pdq_combinations)} combinations...")

        # Параллельное выполнение
        results_list = Parallel(n_jobs=n_jobs)(
            delayed(self._evaluate_one_model)(order, corrected_trend)
            for order in pdq_combinations
        )

        for order, aic, model in results_list:
            if aic < self.best_aic:
                self.best_aic = aic
                self.best_order = order
                self.best_model = model

        if self.best_order:
            logger.info(f"Best model: {self.best_order}, AIC: {self.best_aic:.2f}")
        return self.best_order, self.best_model

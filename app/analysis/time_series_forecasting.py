import logging

import pandas as pd
from matplotlib import pyplot as plt

from .trend_detector import TrendDetector
from .model_optimizer import ModelOptimizer
from .stationarity_checker import StationarityChecker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesForecast:
    def __init__(self, data: pd.Series, exog: pd.DataFrame = None):
        if exog is not None:
            if not data.index.equals(exog.index):
                logger.warning("Data and exogenic indices do not match. Trying to match...")
                common_index = data.index.intersection(exog.index)
                data = data.loc[common_index]
                exog = exog.loc[common_index]
                logger.info(f"Matched {len(common_index)} common indices.")

        self.data = data
        self.exog = exog

        # Компоненты
        self.trend_detector = TrendDetector(self.data)
        self.stationarity_checker = None
        self.optimizer = ModelOptimizer(self.data, self.exog)

        # Результаты
        self.trend = None
        self.d_order = 0
        self.best_order = None
        self.best_model = None

    def run_full_analysis(self, p_max=3, q_max=3):
        # print("\n--- ЭТАП 1: АНАЛИЗ ТРЕНДА ---")
        self.trend = self.trend_detector.detect()
        self.trend_detector.plot()  # Визуализация

        # print("\n--- ЭТАП 2: ТЕСТЫ СТАЦИОНАРНОСТИ ---")
        self.stationarity_checker = StationarityChecker(self.data, self.trend)
        self.stationarity_checker.print_full_report()

        # Определяем d
        self.d_order = self.stationarity_checker.find_integration_order(max_d=2)
        # print(f"Рекомендуемый порядок дифференцирования d = {self.d_order}")

        # print("\n--- ЭТАП 3: ПОДБОР ПАРАМЕТРОВ (GRID SEARCH) ---")
        self.best_order, self.best_model = self.optimizer.find_best_params(
            p_range=range(p_max + 1),
            q_range=range(q_max + 1),
            d=self.d_order,
            trend_spec=self.trend
        )

        return self.best_model

    def forecast(self, steps=5, exog_future=None):
        """Прогноз."""
        if self.best_model is None:
            raise ValueError("Сначала запустите run_full_analysis()")

        if self.exog is not None and exog_future is None:
            raise ValueError(f"Модель обучена с экзогенными переменными: {self.exog.columns.tolist()}. "
                             f"Для прогноза на {steps} шагов нужно передать exog_future.")
        if exog_future is not None and len(exog_future) != steps:
            raise ValueError(f"Длина exog_future ({len(exog_future)}) не совпадает с шагами прогноза ({steps})")

        forecast_res = self.best_model.get_forecast(steps=steps, exog=exog_future)
        return forecast_res.summary_frame()

    def plot_forecast(self, steps=12, exog_future=None):
        """
        Визуализирует историю, подогнанные значения и прогноз с доверительным интервалом.
        """
        if self.best_model is None:
            print("Ошибка: Модель не обучена.")
            return

        # 1. Получаем прогноз и доверительные интервалы
        forecast_obj = self.best_model.get_forecast(steps=steps, exog=exog_future)
        forecast_df = forecast_obj.summary_frame()  # Содержит mean, lower, upper

        # 2. Получаем подогнанные значения (fitted values) для истории
        fitted_values = self.best_model.fittedvalues

        # Настройка графиков
        plt.figure(figsize=(15, 7))

        # Отрисовка истории
        plt.plot(self.data.index, self.data, label='История (Actual)', color='black', linewidth=1.5)

        # Отрисовка подогнанных значений (как модель поняла историю)
        plt.plot(self.data.index, fitted_values, label='Модель (Fitted)', color='blue', linestyle='--', alpha=0.6)

        # Отрисовка прогноза
        plt.plot(forecast_df.index, forecast_df['mean'], label='Прогноз (Forecast)', color='red', linewidth=2)

        # Отрисовка доверительного интервала (95%)
        plt.fill_between(forecast_df.index,
                         forecast_df['mean_ci_lower'],
                         forecast_df['mean_ci_upper'],
                         color='pink', alpha=0.3, label='Доверительный интервал 95%')

        # Оформление
        plt.title(f"Прогноз ARIMA {self.best_order} (Trend: {self.trend})", fontsize=14)
        plt.xlabel("Дата")
        plt.ylabel("Значение")
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.show()


# if __name__ == "__main__":
#     import numpy as np
#     import matplotlib.pyplot as plt
#
#     # 1. Генерируем тестовые данные (Линейный тренд + Шум)
#     np.random.seed(42)
#     n = 120
#     idx = pd.date_range("2020-01-01", periods=n, freq="M")
#     # Ряд: Тренд 0.5 * t + синусоида (сезонность) + шум
#     y = pd.Series(0.5 * np.arange(n) + 2 * np.sin(np.arange(n) * 2 * np.pi / 12) + np.random.normal(0, 1, n), index=idx)
#
#     # Можно добавить фиктивную внешнюю переменную (например, рекламный бюджет)
#     exog_data = pd.DataFrame({'promo': np.random.randint(0, 2, n)}, index=idx)
#
#     # 2. Создаем сервис
#     service = TimeSeriesForecast(data=y, exog=exog_data)
#
#     # 3. Запускаем полный цикл: Тренд -> Стационарность -> Сетка p,q
#     best_model = service.run_full_analysis(p_max=3, q_max=3)
#
#     # 4. Выводим диагностику остатков
#     if best_model:
#         print("\n--- ДИАГНОСТИКА МОДЕЛИ ---")
#         print(best_model.summary())
#
#     # 5. Прогноз
#     # Для ARIMAX нужны будущие значения exog
#     future_exog = pd.DataFrame({'promo': [1, 0, 0, 1, 0]},
#                                index=pd.date_range("2030-01-01", periods=5, freq="ME"))
#     # future_exog = None
#     prediction = service.forecast(steps=5, exog_future=future_exog)
#     print("\n--- ПРОГНОЗ НА 5 ПЕРИОДОВ ---")
#     print(prediction)
#     service.plot_forecast(steps=5, exog_future=future_exog)

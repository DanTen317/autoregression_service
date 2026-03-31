import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Dict, Any
import matplotlib.pyplot as plt


class TrendDetector:
    """
    Класс для автоматического определения типа тренда во временном ряду
    и его визуализации.
    """

    def __init__(self, data: pd.Series):
        if not isinstance(data.index, (pd.DatetimeIndex, pd.RangeIndex)):
            print("Warning: Рекомендуется использовать DatetimeIndex.")

        self.data = data.dropna()
        self.n_obs = len(self.data)
        self.time_axis = np.arange(self.n_obs)
        self.results = {}
        self._fit_models()

    def _fit_models(self):
        """Обучает МНК(OLS) модели для разных спецификаций тренда."""
        y = self.data.values
        t = self.time_axis
        t2 = t ** 2

        # Модель ctt (Constant + Trend + Trend^2)
        X_ctt = sm.add_constant(np.column_stack((t, t2)))
        self.results['ctt'] = sm.OLS(y, X_ctt).fit()

        # Модель ct (Constant + Trend)
        X_ct = sm.add_constant(t)
        self.results['ct'] = sm.OLS(y, X_ct).fit()

        # Модель c (Constant only)
        X_c = sm.add_constant(np.ones(self.n_obs))
        self.results['c'] = sm.OLS(y, X_c).fit()

        # Модель n (No constant, no trend) - просто сумма квадратов значений
        self.results['n'] = sm.OLS(y, np.ones(self.n_obs)).fit()  # для статистики

    def detect(self, alpha: float = 0.05) -> str:
        r"""
        Логика определения лучшей спецификации:
            - если значим :math:`t^2` -> ``ctt``;
            - если значим :math:`t` -> ``ct``;
            - если значима константа (и среднее не 0) -> ``c``;
            - иначе -> ``n``.
        """
        # Проверка на ctt
        res_ctt = self.results['ctt']
        # p-value для t^2 находится в индексе 2
        if res_ctt.pvalues[2] < alpha:
            return 'ctt'

        # Проверка на ct
        res_ct = self.results['ct']
        # p-value для t находится в индексе 1
        if res_ct.pvalues[1] < alpha:
            return 'ct'

        # Проверка на c (константа)
        res_c = self.results['c']
        if res_c.pvalues[0] < alpha:
            # Дополнительная проверка: если среднее ряда очень близко к 0, 
            # возможно это спецификация 'n'
            if np.abs(self.data.mean()) < self.data.std() * 0.1:
                return 'n'
            return 'c'

        return 'n'

    def plot(self):
        """Визуализация ряда и наложенных трендов."""
        plt.figure(figsize=(12, 6))
        plt.plot(self.data.index, self.data.values, label='Original Data', color='black', alpha=0.3)

        t = self.time_axis

        # Отрисовка линий тренда
        plt.plot(self.data.index, self.results['ctt'].predict(),
                 label='Quadratic (ctt)', linestyle='--', color='red')
        plt.plot(self.data.index, self.results['ct'].predict(),
                 label='Linear (ct)', linestyle=':', color='green')
        plt.axhline(y=self.data.mean(),
                    label='Mean (c)', linestyle='-.', color='blue')

        detected = self.detect()
        plt.title(f"Trend Analysis (Detected: {detected.upper()})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    def get_summary_table(self) -> pd.DataFrame:
        """Возвращает таблицу с p-values для всех коэффициентов."""
        summary = {
            'Specification': ['c', 'ct', 'ctt'],
            'Intercept_p': [self.results['c'].pvalues[0], self.results['ct'].pvalues[0],
                            self.results['ctt'].pvalues[0]],
            'Trend_p': [np.nan, self.results['ct'].pvalues[1], self.results['ctt'].pvalues[1]],
            'Trend2_p': [np.nan, np.nan, self.results['ctt'].pvalues[2]],
            'R-squared': [self.results['c'].rsquared, self.results['ct'].rsquared, self.results['ctt'].rsquared]
        }
        return pd.DataFrame(summary)


if __name__ == "__main__":


    # Настройки генерации данных
    n_points = 200
    np.random.seed(42)
    time = np.arange(n_points)
    noise = np.random.normal(0, 1, n_points)
    date_rng = pd.date_range(start='2020-01-01', periods=n_points, freq='D')

    # 1. Сценарий "n" (No constant, no trend) - Белый шум вокруг 0
    data_n = pd.Series(noise, index=date_rng)

    # 2. Сценарий "c" (Constant only) - Ряд со смещением (среднее = 20)
    data_c = pd.Series(20 + noise, index=date_rng)

    # 3. Сценарий "ct" (Constant + Trend) - Линейный рост
    data_ct = pd.Series(10 + 0.5 * time + noise * 5, index=date_rng)

    # 4. Сценарий "ctt" (Constant + Trend + Quadratic) - Параболический рост
    data_ctt = pd.Series(5 + 0.1 * time + 0.01 * (time ** 2) + noise * 10, index=date_rng)

    scenarios = [
        ("No constant, No trend (N)", data_n),
        ("Constant only (C)", data_c),
        ("Linear Trend (CT)", data_ct),
        ("Quadratic Trend (CTT)", data_ctt)
    ]

    print("=== ТЕСТИРОВАНИЕ TREND DETECTOR ===\n")

    for name, data in scenarios:
        print(f"--- Тест сценария: {name} ---")

        # Инициализация детектора
        detector = TrendDetector(data)

        # 1. Определение типа
        detected_type = detector.detect(alpha=0.05)
        print(f"Результат детекции: {detected_type.upper()}")

        # 2. Вывод сводной таблицы p-values
        summary = detector.get_summary_table()
        print("Таблица значимости коэффициентов:")
        print(summary.to_string(index=False))

        # 3. Визуализация (откроется 4 последовательных окна)
        detector.plot()
        print("\n" + "=" * 40 + "\n")

    print("Тестирование завершено.")

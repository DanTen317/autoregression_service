import pandas as pd
from arch.unitroot import PhillipsPerron
from statsmodels.tsa.stattools import adfuller, kpss


class StationarityChecker:
    """
    Класс для проверки временного ряда на стационарность.

    Проводит тесты ADF, PP и KPSS для формирования комплексного вердикта
    о наличии единичных корней и детерминированных трендов.
    """

    def __init__(self, data: pd.Series, trend_spec: str = "c"):
        self.data = data
        self.trend_spec = trend_spec
        self.results = {}

    def test_stationarity(self, alpha=0.05) -> dict:
        """
        Запускает ADF, Phillips-Perron и KPSS тесты.

        :param alpha: Уровень значимости. По умолчанию 0.05.

        :return dict: Результаты тестов со статистиками и p-values.
        """

        # 1. ADF
        adf_res = adfuller(self.data, regression=self.trend_spec)
        self.results["ADF"] = {
            "name": "Augmented Dickey-Fuller",
            "h0": "Is not stationary",
            "stat": adf_res[0],
            "p_value": adf_res[1],
            "usedlag": adf_res[2],
            "autolag": "AIC",
            "critical_values": adf_res[4],
            "is_stationary": adf_res[1] < alpha
        }
        # 2. Phillips-Perron
        pp_reg = "ct" if self.trend_spec == "ctt" else self.trend_spec
        pp = PhillipsPerron(self.data, trend=pp_reg)
        self.results["PP"] = {
            "name": "Phillips-Perron",
            "h0": "Is not stationary",
            "stat": pp.stat,
            "p_value": pp.pvalue,
            "usedlag": pp.lags or None,
            "autolag": pp.test_type or None,
            "critical_values": pp.critical_values,
            "is_stationary": pp.pvalue < alpha
        }

        # 3. KPSS
        kpss_reg = 'ct' if 't' in self.trend_spec else 'c'
        kpss_res = kpss(self.data, regression=kpss_reg, nlags="auto")
        self.results['KPSS'] = {
            'name': 'KPSS',
            'h0': 'Ряд СТАЦИОНАРЕН (нет единичного корня)',
            'stat': kpss_res[0],
            'p_value': kpss_res[1],
            "usedlag": kpss_res[2],
            "autolag": "method of Hobijn",
            'critical_values': kpss_res[3],
            'is_stationary': kpss_res[1] > 0.05  # Здесь стационарность при p > 0.05
        }
        return self.results

    def get_verdict(self) -> str:
        """
        Интерпретирует результаты тестов для определения типа стационарности.
        ADF/PP (H0: нестационарен) vs KPSS (H0: стационарен)

        return str: "Stationary", "Non-Stationary", "Difference Stationary", "Weakly Non-Stationary"
        """
        if not self.results:
            self.test_stationarity()

        adf_stat = self.results['ADF']['is_stationary']
        kpss_stat = self.results['KPSS']['is_stationary']

        if adf_stat and kpss_stat:
            return "Stationary"
        elif not adf_stat and not kpss_stat:
            return "Non-Stationary"
        elif adf_stat and not kpss_stat:
            return "Difference Stationary (Trend Stationary)"
        else:
            return "Weakly Non-Stationary (Needs investigation)"

    def find_integration_order(self, max_d: int = 2) -> int:
        """
        Автоматически находит минимальный порядок дифференцирования d,
        при котором ряд становится стационарным по тесту ADF.
        """
        working_data = self.data.copy()
        for d in range(max_d + 1):
            if d > 0:
                working_data = working_data.diff().dropna()

            # Для дифференцированного ряда чаще всего спецификация 'c' или 'n'
            # так как тренд обычно "вымывается" дифференцированием
            adf_res = adfuller(working_data, regression='c')
            if adf_res[1] < 0.05:
                return d
        return max_d

    def print_full_report(self):
        """Печатает детализированный отчет в консоль."""
        if not self.results:
            self.test_stationarity()

        print("=" * 60)
        print(f"{'ПОЛНЫЙ ОТЧЕТ О СТАЦИОНАРНОСТИ':^60}")
        print("=" * 60)
        print(f"Выбранная спецификация тренда: {self.trend_spec.upper()}")
        print("-" * 60)

        for key, res in self.results.items():
            print(f"ТЕСТ: {res['name']} ({key})")
            print(f"Нулевая гипотеза (H0): {res['h0']}")
            print(f"Статистика теста: {res['stat']:.4f}")
            print(f"p-value: {res['p_value']:.4f}")

            # Вывод критических значений
            crit_str = " | ".join([f"{k}: {v:.3f}" for k, v in res['critical_values'].items()])
            print(f"Крит. значения: {crit_str}")

            verdict = "ОТВЕРГАЕМ H0" if (res['p_value'] < 0.05) else "НЕ ОТВЕРГАЕМ H0"
            status = "СТАЦИОНАРЕН" if res['is_stationary'] else "НЕСТАЦИОНАРЕН"

            print(f"Результат: {verdict} -> Ряд {status}")
            print("-" * 60)


# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     import numpy as np
#     from trend_detector import TrendDetector
#
#     # Настройки генерации данных
#     n_points = 200
#     np.random.seed(42)
#     time = np.arange(n_points)
#     noise = np.random.normal(0, 1, n_points)
#     date_rng = pd.date_range(start='2020-01-01', periods=n_points, freq='D')
#
#     # 1. Сценарий "n" (No constant, no trend) - Белый шум вокруг 0
#     data_n = pd.Series(noise, index=date_rng)
#
#     # 2. Сценарий "c" (Constant only) - Ряд со смещением (среднее = 20)
#     data_c = pd.Series(20 + noise, index=date_rng)
#
#     # 3. Сценарий "ct" (Constant + Trend) - Линейный рост
#     data_ct = pd.Series(10 + 0.5 * time + noise * 5, index=date_rng)
#
#     # 4. Сценарий "ctt" (Constant + Trend + Quadratic) - Параболический рост
#     data_ctt = pd.Series(5 + 0.1 * time + 0.01 * (time ** 2) + noise * 10, index=date_rng)
#
#     scenarios = [
#         ("No constant, No trend (N)", data_n),
#         ("Constant only (C)", data_c),
#         ("Linear Trend (CT)", data_ct),
#         ("Quadratic Trend (CTT)", data_ctt)
#     ]
#
#     print("=== ТЕСТИРОВАНИЕ TREND DETECTOR ===\n")
#
#     for name, data in scenarios:
#         print(f"--- Тест сценария: {name} ---")
#
#         # Инициализация детектора
#         detector = TrendDetector(data)
#
#         # 1. Определение типа
#         detected_type = detector.detect(alpha=0.05)
#         print(f"Результат детекции: {detected_type.upper()}")
#
#         # 2. Вывод сводной таблицы p-values
#         summary = detector.get_summary_table()
#         print("Таблица значимости коэффициентов:")
#         print(summary.to_string(index=False))
#
#         checker = StationarityChecker(data, trend_spec=detected_type)
#         checker.print_full_report()
#
#         print("\n" + "=" * 40 + "\n")
#
#     print("Тестирование завершено.")

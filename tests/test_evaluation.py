"""Проверки расчётов задания 6 на двух рядах с известными ошибками."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.data import COUNTRY_NAMES, FORECAST_DATES, PROJECT_ROOT


class TestEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        """Выполняем ячейки с расчётами без вывода таблиц и графиков."""
        days = np.arange(1, 14)
        actual = pd.DataFrame(100, index=FORECAST_DATES, columns=["Россия", "Италия"])
        forecast = actual + np.column_stack((days + 0.5, -2 * days))
        self.code = {
            "np": np,
            "pd": pd,
            "visualization": Mock(),
            "display": Mock(),
            "COUNTRY_NAMES": COUNTRY_NAMES,
            "FORECAST_DATES": FORECAST_DATES,
            "training_series": {
                "RUS": SimpleNamespace(cases=np.arange(100, 108)),
                "ITA": SimpleNamespace(cases=np.full(8, 95)),
            },
            "actual_cases": actual,
            "forecast_cases": forecast,
        }
        cells = json.loads((PROJECT_ROOT / "main.ipynb").read_text())["cells"]
        for cell in cells:
            if cell["id"] in {"evaluation-errors", "evaluation-windows"}:
                source = "".join(cell["source"])
                exec(compile(source, f"main.ipynb:{cell['id']}", "exec"), self.code)

    def test_repeat_last_week(self) -> None:
        """На восьмой день повтор начинается с первого дня последней недели."""
        weekly = self.code["weekly_forecast"]
        self.assertTrue(weekly.index.equals(FORECAST_DATES))
        expected = [101, 102, 103, 104, 105, 106, 107, 101, 102, 103, 104, 105, 106]
        np.testing.assert_array_equal(weekly["Россия"], expected)
        np.testing.assert_array_equal(weekly["Италия"], 95)
        np.testing.assert_array_equal(
            self.code["by_horizon"]["weekly_mae"], (np.array(expected) - 100 + 5) / 2
        )

    def test_daily_and_overall_mae(self) -> None:
        """Ошибки разных знаков не компенсируются, половины случаев сохраняются."""
        daily = self.code["by_horizon"]
        np.testing.assert_array_equal(daily.index, np.arange(1, 14))
        np.testing.assert_array_equal(daily["mae"], 1.5 * np.arange(1, 14) + 0.25)
        overall = self.code["overall_mae"]
        self.assertEqual(overall["rt-live"], 10.75)
        self.assertAlmostEqual(overall["Повтор недели"], (28 + 21 + 13 * 5) / 26)

    def test_window_boundaries(self) -> None:
        """Каждый день входит ровно в один период, включая крайние даты."""
        windows = self.code["window_mae"]
        self.assertEqual(list(windows), ["Дни 1–4", "Дни 5–9", "Дни 10–13"])
        np.testing.assert_array_equal(windows.loc["Россия"], [3, 7.5, 12])
        np.testing.assert_array_equal(windows.loc["Италия"], [5, 14, 23])
        np.testing.assert_array_equal(windows.loc["Все страны"], [4, 10.75, 17.5])

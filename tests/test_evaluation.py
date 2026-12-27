import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FORECAST_DATES, PredictiveTrajectories
from src.evaluation import evaluate_forecast
from src.export import export_results
from src.tables import country_accuracy_table, window_accuracy_table


class TestEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        horizon = np.arange(1, len(FORECAST_DATES) + 1)
        errors = np.r_[horizon, -2 * horizon]
        self.scored = pd.DataFrame(
            {
                "code": np.repeat(["RUS", "ITA"], len(horizon)),
                "h": np.tile(horizon, 2),
                "actual": 100,
                "error": errors,
                "absolute_error": np.abs(errors),
                "weekly_absolute_error": 5,
                "interval_width": 20,
                "covered": np.abs(errors) <= 10,
                "log_mass": -4.5,
            }
        )
        self.scores = evaluate_forecast(self.scored, (3, 7, 13))

    def test_windows_and_pooled_accuracy(self) -> None:
        overall = country_accuracy_table(self.scores.overall)
        self.assertEqual(list(overall.index), ["Россия", "Италия", "Все страны"])
        self.assertEqual(overall.loc["Все страны", "В интервале"], 15)
        self.assertEqual(overall.loc["Все страны", "MAE rt-live"], 10.5)
        windows = window_accuracy_table(self.scores.windows)
        self.assertEqual(list(windows.index), ["1–3", "4–7", "8–13"])
        np.testing.assert_array_equal(windows["MAE rt-live"], [3.0, 8.2, 15.8])
        np.testing.assert_array_equal(windows["MAE повтор недели"], [5, 5, 5])
        np.testing.assert_array_equal(
            self.scores.by_horizon["mae"], 1.5 * np.arange(1, 14)
        )

    def test_incomplete_or_repeated_window(self) -> None:
        for ends in ((), (3, 7, 12), (3, 3, 13)):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                evaluate_forecast(self.scored, ends)

    def test_export_preserves_precision_and_forecast_boundary(self) -> None:
        cases = np.arange(32).reshape(2, 16)
        draws: PredictiveTrajectories = {
            "r": np.asarray(cases / 10, dtype=np.float64),
            "mu": np.asarray(cases + 0.5, dtype=np.float64),
            "cases": cases,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export_results(
                root, {"RUS": draws}, pd.DataFrame(), self.scored, self.scores
            )
            with np.load(root / "predictions" / "RUS_draws.npz") as saved:
                np.testing.assert_array_equal(saved["future_r"], draws["r"][:, 3:])
                np.testing.assert_array_equal(saved["future_mu"], draws["mu"][:, 3:])
                np.testing.assert_array_equal(saved["cases"], cases)
            scores = pd.read_csv(root / "metrics" / "scores.csv")
            self.assertEqual(len(scores), 3 * 4)
            pooled = scores[(scores.code == "ALL") & (scores.window == "4–7")]
            self.assertEqual(pooled.mae.item(), 8.25)

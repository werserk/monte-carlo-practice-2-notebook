import unittest
from unittest.mock import patch

import numpy as np
from test_model import notebook_code

from src.cache import PosteriorParameters
from src.data import FORECAST_DATES, RANDOM_SEED, load_training_series


class TestPrediction(unittest.TestCase):
    def test_mass(self) -> None:
        log_predictive_mass = notebook_code()["log_predictive_mass"]
        means = np.array([[1.0], [3.0]])
        alpha = np.ones(2)
        self.assertAlmostEqual(
            np.exp(log_predictive_mass(0, means, alpha)).item(), 3 / 8
        )
        support = np.arange(300)
        probability = np.exp(log_predictive_mass(support, means, alpha))
        self.assertAlmostEqual(probability.sum(), 1.0)
        self.assertAlmostEqual(probability @ support, 2.0)

    def test_forecast_is_reproducible_without_held_out_data(self) -> None:
        code = notebook_code()
        data = load_training_series("RUS")
        days = len(data.cases) + code["HIDDEN_HISTORY_DAYS"]
        fit: PosteriorParameters = {
            "log_r": np.zeros((4, 3, days)),
            "seed": np.full((4, 3), 0.02),
            "alpha": np.full((4, 3), 6.0),
        }
        with patch(
            "pandas.read_csv", side_effect=AssertionError("Прогноз прочитал CSV")
        ):
            first = code["simulate_posterior_predictive"](
                data, fit, np.random.default_rng(RANDOM_SEED)
            )
            replay = code["simulate_posterior_predictive"](
                data, fit, np.random.default_rng(RANDOM_SEED)
            )
        expected_shape = (12, len(data.dates) + len(FORECAST_DATES))
        for field in ("r", "mu", "cases"):
            self.assertEqual(first[field].shape, expected_shape)
            self.assertTrue(np.isfinite(first[field]).all())
            np.testing.assert_array_equal(first[field], replay[field])
        self.assertTrue((first["cases"] >= 0).all())
        np.testing.assert_array_equal(first["r"][:, : len(data.dates)], 1.0)

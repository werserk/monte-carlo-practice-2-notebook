"""Проверки настроек обучения и диагностик задания 3."""

import unittest
from unittest.mock import patch

import numpy as np
from test_model import notebook_code

from src.data import RANDOM_SEED, load_training_series


class TestTraining(unittest.TestCase):
    def test_standard_initialization(self) -> None:
        """PyMC выбирает стартовые точки и адаптацию самостоятельно."""
        code = notebook_code()
        data = load_training_series("RUS")
        with (
            patch("pymc.sample") as sample,
            patch("src.cache.posterior_from_trace", return_value={}) as extract,
        ):
            fit = code["fit_country"](data, RANDOM_SEED)
        sample.assert_called_once()
        options = sample.call_args.kwargs
        self.assertEqual(options["nuts_sampler"], "pymc")
        self.assertEqual(options["init"], "auto")
        self.assertEqual(fit["nuts_init"], options["init"])
        self.assertFalse({"initvals", "step", "scaling"}.intersection(options))
        self.assertEqual(options["chains"], 4)
        self.assertEqual(options["draws"], 1200)
        self.assertEqual(options["tune"], 1000)
        self.assertEqual(options["target_accept"], 0.9)
        extract.assert_called_once_with(
            sample.return_value, options["tune"], RANDOM_SEED
        )

    def test_diagnostics_keep_chain_and_day_axes(self) -> None:
        """Сдвиг одной цепи в первый скрытый день виден в максимальном R-hat."""
        code = notebook_code()
        rng = np.random.default_rng(42)
        shape = (4, 500)
        fit = {
            "log_r": rng.normal(size=(*shape, 12)),
            "seed": rng.exponential(size=shape),
            "alpha": rng.gamma(6, size=shape),
            "diverging": np.zeros(shape, dtype=bool),
        }
        fit["log_r"][0, :, 0] += 10
        fit["diverging"][0, 1] = True
        stats = code["summarize_diagnostics"](fit)
        self.assertGreater(stats["rhat_max"], 1.1)
        self.assertLess(stats["bulk_min"], 100)
        self.assertEqual(stats["divergences"], 1)
        self.assertEqual(
            set(stats), {"rhat_max", "bulk_min", "tail_min", "divergences"}
        )

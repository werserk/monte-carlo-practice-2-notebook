import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cache import PosteriorFit, load_posterior, save_posterior
from src.data import (
    COUNTRY_NAMES,
    DATA_DIR,
    FORECAST_DATES,
    TRAIN_END,
    load_held_out_cases,
    load_training_series,
)


class TestData(unittest.TestCase):
    def test_calendar(self) -> None:
        starts = {
            "RUS": ("03-26", 163, 251),
            "ITA": ("02-28", 250, 278),
            "DEU": ("03-06", 138, 271),
            "FRA": ("03-06", 138, 271),
        }
        for country, expected in starts.items():
            with self.subTest(country=country):
                data = load_training_series(country)
                actual = (
                    data.dates[0].strftime("%m-%d"),
                    data.cases[0],
                    len(data.dates),
                )
                self.assertEqual(actual, expected)
                self.assertEqual(data.dates[-1], TRAIN_END)
                self.assertTrue(np.all(data.exposure > 0))
                self.assertEqual(
                    (~data.valid_case_mask).sum(), int(country in ("ITA", "FRA"))
                )
                self.assertEqual(len(load_held_out_cases(country)), 13)
        self.assertEqual(FORECAST_DATES[0], pd.Timestamp("2020-12-02"))
        self.assertEqual(FORECAST_DATES[-1], pd.Timestamp("2020-12-14"))

    def test_threshold_once(self) -> None:
        frame = pd.read_csv(DATA_DIR / "train.csv")
        frame = frame[frame.code == "RUS"].copy()
        frame.iloc[:3, frame.columns.get_loc("cases")] = [100, 101, 0]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.csv"
            frame.to_csv(path, index=False)
            data = load_training_series("RUS", path)
            self.assertEqual(data.dates[0].day, 2)
            self.assertEqual(data.cases[1], 0)
            self.assertTrue(data.valid_case_mask[1])

            frame.loc[len(frame) + 10_000] = ["2020-12-02", 1000, "RUS", 1e9]
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_training_series("RUS", path)

    def test_posterior_cache(self) -> None:
        draw_shape = (4, 2)
        fits: dict[str, PosteriorFit] = {
            country: {
                "log_r": np.zeros((*draw_shape, 3)),
                "seed": np.full(draw_shape, 0.02),
                "alpha": np.full(draw_shape, index, dtype=float),
                "diverging": np.zeros(draw_shape, dtype=bool),
                "tree_depth": np.ones(draw_shape, dtype=int),
                "energy": np.ones(draw_shape),
                "acceptance_rate": np.ones(draw_shape),
                "n_steps": np.ones(draw_shape),
                "tune": 0,
                "rng_seed": index,
            }
            for index, country in enumerate(COUNTRY_NAMES)
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "posterior" / "fit.npz"
            with self.assertRaisesRegex(FileNotFoundError, "USE_CACHE = False"):
                load_posterior(path, COUNTRY_NAMES)
            save_posterior(path, fits)
            loaded = load_posterior(path, COUNTRY_NAMES)
            for country in COUNTRY_NAMES:
                np.testing.assert_array_equal(
                    loaded[country]["alpha"], fits[country]["alpha"]
                )

            self.assertNotIn("nuts_init", loaded["RUS"])
            fits["RUS"]["alpha"] += 3
            fits["RUS"]["nuts_init"] = "auto"
            save_posterior(path, fits)
            loaded = load_posterior(path, COUNTRY_NAMES)
            np.testing.assert_array_equal(
                loaded["RUS"]["alpha"],
                fits["RUS"]["alpha"],
            )
            self.assertEqual(loaded["RUS"].get("nuts_init"), "auto")
            self.assertEqual(list(path.parent.iterdir()), [path])

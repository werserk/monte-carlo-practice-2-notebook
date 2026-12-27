import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cache import load_posterior, save_posterior
from src.data import DATA, END, FUTURE, NAMES, facts, training


class TestData(unittest.TestCase):
    def test_calendar(self):
        starts = {
            "RUS": ("03-26", 163, 251),
            "ITA": ("02-28", 250, 278),
            "DEU": ("03-06", 138, 271),
            "FRA": ("03-06", 138, 271),
        }
        for country, expected in starts.items():
            with self.subTest(country=country):
                data = training(country)
                actual = (
                    data.dates[0].strftime("%m-%d"),
                    data.cases[0],
                    len(data.dates),
                )
                self.assertEqual(actual, expected)
                self.assertEqual(data.dates[-1], END)
                self.assertTrue(np.all(data.exposure > 0))
                self.assertEqual((~data.valid).sum(), int(country in ("ITA", "FRA")))
                self.assertEqual(len(facts(country)), 13)
        self.assertEqual(FUTURE[0], pd.Timestamp("2020-12-02"))
        self.assertEqual(FUTURE[-1], pd.Timestamp("2020-12-14"))

    def test_threshold_once(self):
        frame = pd.read_csv(DATA / "train.csv")
        frame = frame[frame.code == "RUS"].copy()
        frame.iloc[:3, frame.columns.get_loc("cases")] = [100, 101, 0]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.csv"
            frame.to_csv(path, index=False)
            data = training("RUS", path)
            self.assertEqual(data.dates[0].day, 2)
            self.assertEqual(data.cases[1], 0)
            self.assertTrue(data.valid[1])

            frame.loc[len(frame) + 10_000] = ["2020-12-02", 1000, "RUS", 1e9]
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                training("RUS", path)

    def test_posterior_cache(self):
        fits = {
            country: {"alpha": np.full((4, 2), index)}
            for index, country in enumerate(NAMES)
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "posterior" / "fit.npz"
            with self.assertRaisesRegex(FileNotFoundError, "USE_CACHE = False"):
                load_posterior(path, NAMES)
            save_posterior(path, fits)
            loaded = load_posterior(path, NAMES)
            for country in NAMES:
                np.testing.assert_array_equal(
                    loaded[country]["alpha"], fits[country]["alpha"]
                )

            fits["RUS"]["alpha"] += 3
            save_posterior(path, fits)
            np.testing.assert_array_equal(
                load_posterior(path, NAMES)["RUS"]["alpha"],
                fits["RUS"]["alpha"],
            )
            self.assertEqual(list(path.parent.iterdir()), [path])

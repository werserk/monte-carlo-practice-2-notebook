import json
import unittest
from functools import lru_cache
from typing import Any

import numpy as np
import pytensor.tensor as pt
from scipy.stats import expon, gamma, nbinom, norm

from src.data import PROJECT_ROOT, load_training_series


@lru_cache(maxsize=1)
def notebook_code() -> dict[str, Any]:
    """Загрузить исполняемые определения из выбранных ячеек ноутбука.

    Returns
    -------
    dict of str to object
        Пространство имён, из которого тесты получают функции и константы.
    """
    cells = json.loads((PROJECT_ROOT / "main.ipynb").read_text())["cells"]
    definitions = {
        "setup",
        "rt-live-priors-code",
        "rt-live-generation-code",
        "rt-live-matrix-code",
        "rt-live-observation-code",
        "pymc-model",
        "inference-code",
        "predict-code",
        "simulate-code",
        "mass-code",
        "fit-country",
    }
    namespace = {}
    for cell in cells:
        if cell["id"] in definitions:
            source = "".join(cell["source"])
            exec(compile(source, f"main.ipynb:{cell['id']}", "exec"), namespace)
    return namespace


class TestModel(unittest.TestCase):
    def test_lags(self) -> None:
        code = notebook_code()
        generation, delay = code["lag_weights"]()
        for weights in (generation, delay):
            self.assertTrue(np.all(weights >= 0))
            self.assertAlmostEqual(weights.sum(), 1)
        self.assertEqual(np.flatnonzero(delay)[0], 6)

        r = np.ones((2, 43))
        r[1, 30] = 1.8
        intensity, reported = code["propagate_infections"](r, [1.0, 1.0])
        self.assertAlmostEqual(intensity[0, 1], generation[0])
        self.assertAlmostEqual(intensity[0, 2], generation[1] + generation[0] ** 2)
        self.assertEqual(np.flatnonzero(intensity[1] != intensity[0])[0], 31)
        self.assertEqual(
            np.flatnonzero(reported[1] != reported[0])[0] + code["HIDDEN_HISTORY_DAYS"],
            37,
        )

    def test_pytensor_against_loop(self) -> None:
        code = notebook_code()
        log_r = np.random.default_rng(9).normal(0, 0.1, 96)
        generation, delay = code["lag_weights"]()
        intensity = code["solve_intensity"](
            pt.as_tensor_variable(log_r), 0.03, generation, len(log_r)
        )
        reported = (
            code["lag_matrix"](delay, len(log_r))[code["HIDDEN_HISTORY_DAYS"] :]
            @ intensity
        )
        expected_intensity, expected_reported = code["propagate_infections"](
            np.exp(log_r)[None, :], [0.03]
        )
        np.testing.assert_allclose(intensity.eval(), expected_intensity[0], rtol=1e-12)
        np.testing.assert_allclose(reported.eval(), expected_reported[0], rtol=1e-12)

    def test_joint_log_density(self) -> None:
        code = notebook_code()
        data = load_training_series("ITA")
        model = code["build_rt_live_model"](data)
        start, _ = code["initialize_nuts"](data)
        log_r, alpha, seed = (start[key] for key in ("log_r", "alpha", "seed"))
        _, reported = code["propagate_infections"](np.exp(log_r)[None, :], [seed])
        mu = (reported[0] * data.exposure)[data.valid_case_mask]
        expected = (
            norm.logpdf(log_r[0])
            + norm.logpdf(np.diff(log_r), scale=code["LOG_R_DAILY_SD"]).sum()
            + gamma.logpdf(alpha, 36, scale=1 / 6)
            + expon.logpdf(seed, scale=0.02)
            + np.log(alpha * seed)
            + nbinom.logpmf(
                data.cases[data.valid_case_mask], alpha, alpha / (alpha + mu)
            ).sum()
        )

        point = {
            "log_r": log_r,
            "seed_log__": np.log(seed),
            "alpha_log__": np.log(alpha),
        }
        logp = model.compile_logp()
        self.assertAlmostEqual(logp(point), expected, places=5)
        gradient = model.compile_dlogp()(point)
        direction = np.random.default_rng(8).standard_normal(len(gradient))

        def value(step: float) -> float:
            return logp(
                {
                    "log_r": log_r + step * direction[:-2],
                    "seed_log__": np.log(seed) + step * direction[-2],
                    "alpha_log__": np.log(alpha) + step * direction[-1],
                }
            )

        self.assertAlmostEqual(
            (value(1e-6) - value(-1e-6)) / 2e-6, gradient @ direction, delta=0.001
        )

"""Запуск из папки проекта: python -m unittest -v. Повторное обучение не требуется."""
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytensor.tensor as pt
from scipy.stats import norm, gamma, expon, nbinom

from common import NAMES, PAD, END, SEED, STEP, FUTURE, RESULTS, DATA, kernels, training
from model import build, path, operators
from predict import forward, simulate, log_mass
from evaluate import facts, diagnostics, metrics, summary


class TestModel(unittest.TestCase):
    def test_calendar(self):
        starts = {"RUS": ("03-26", 163, 251), "ITA": ("02-28", 250, 278),
                  "DEU": ("03-06", 138, 271), "FRA": ("03-06", 138, 271)}
        for c, (day, y, n) in starts.items():
            d = training(c)
            self.assertEqual((d.dates[0].strftime("%m-%d"), d.cases[0], len(d.dates)), (day, y, n))
            self.assertEqual(d.dates[-1], END)
            self.assertTrue(np.all(d.exposure > 0))
            self.assertEqual((~d.valid).sum(), int(c in ["ITA", "FRA"]))
            self.assertEqual(len(facts(c)), 13)
        self.assertEqual(FUTURE[0], pd.Timestamp("2020-12-02"))
        self.assertEqual(FUTURE[-1], pd.Timestamp("2020-12-14"))

    def test_threshold_once(self):
        # Ровно 100 не начинает ряд. Ноль после превышения остаётся в правдоподобии.
        x = pd.read_csv(DATA/"train.csv")
        x = x[x.code == "RUS"].copy()
        x.iloc[:3, x.columns.get_loc("cases")] = [100, 101, 0]
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"train.csv"
            x.to_csv(p, index=False)
            d = training("RUS", p)
            self.assertEqual(d.dates[0].day, 2)
            self.assertEqual(d.cases[1], 0)
            self.assertTrue(d.valid[1])
            x.loc[len(x)+10000] = ["2020-12-02", 1000, "RUS", 1e9]
            x.to_csv(p, index=False)
            with self.assertRaises(ValueError):
                training("RUS", p)

    def test_lags(self):
        g, delay = kernels()
        for a in (g, delay):
            self.assertTrue(np.all(a >= 0))
            self.assertAlmostEqual(a.sum(), 1.)
        self.assertEqual(np.flatnonzero(delay)[0], 6)
        # Меняем только R в первый день прогноза. Эффект на I возможен через
        # сутки, на ожидаемые регистрации ещё через шесть дней, то есть с h=8.
        r = np.ones((2, 43))
        r[1, 30] = 1.8
        I, reported = forward(r, [1., 1.])
        self.assertAlmostEqual(I[0, 1], g[0])
        self.assertAlmostEqual(I[0, 2], g[1]+g[0]**2)
        self.assertEqual(np.flatnonzero(I[1] != I[0])[0], 31)
        self.assertEqual(np.flatnonzero(reported[1] != reported[0])[0]+PAD, 37)

    def test_pytensor_against_loop(self):
        rng = np.random.default_rng(9)
        x = rng.normal(0, .1, 96)
        I, B = path(pt.as_tensor_variable(x), .03, *operators(len(x)))
        ii, bb = forward(np.exp(x)[None, :], [.03])
        np.testing.assert_allclose(I.eval(), ii[0], rtol=1e-12)
        np.testing.assert_allclose(B.eval(), bb[0], rtol=1e-12)

    def test_joint_log_density(self):
        # Независимо складываем все слагаемые плотности и две поправки Якоби.
        d = training("ITA")
        model = build(d)
        with np.load(RESULTS/"ITA_fit.npz") as f:
            x, a, s = (f[k][0, 0] for k in ["log_r", "alpha", "seed"])
        _, reported = forward(np.exp(x)[None, :], [s])
        mu = (reported[0] * d.exposure)[d.valid]
        expected = (norm.logpdf(x[0]) + norm.logpdf(np.diff(x), scale=STEP).sum()
                    + gamma.logpdf(a, 36, scale=1/6) + expon.logpdf(s, scale=.02)
                    + np.log(a*s) + nbinom.logpmf(d.cases[d.valid], a, a/(a+mu)).sum())
        point = dict(log_r=x, seed_log__=np.log(s), alpha_log__=np.log(a))
        self.assertAlmostEqual(model.compile_logp()(point), expected, places=5)
        # Проверяем градиент NUTS вдоль направления с компонентами во всех параметрах.
        grad = model.compile_dlogp()(point)
        logp = model.compile_logp()
        direction = np.random.default_rng(8).standard_normal(len(grad))
        def value(h):
            return logp(dict(log_r=x+h*direction[:-2], seed_log__=np.log(s)+h*direction[-2],
                             alpha_log__=np.log(a)+h*direction[-1]))
        self.assertAlmostEqual((value(1e-6)-value(-1e-6))/2e-6, grad @ direction, delta=.001)

    def test_mass(self):
        # Простейшая смесь двух геометрических законов со средними 1 и 3.
        p0 = np.exp(log_mass(0, np.array([[1.], [3.]]), np.ones(2)))
        self.assertAlmostEqual(p0.item(), (.5+.25)/2)
        support = np.arange(300)
        p = np.exp(log_mass(support, np.array([[1.], [3.]]), np.ones(2)))
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertAlmostEqual(p @ support, 2.)

    def test_all_results(self):
        saved = pd.read_csv(RESULTS/"daily.csv", parse_dates=["date"])
        for i, c in enumerate(NAMES):
            with np.load(RESULTS/f"{c}_fit.npz") as fit, np.load(RESULTS/f"{c}_draws.npz") as draws:
                self.assertEqual(fit["alpha"].shape, (4, 1200))
                diag = diagnostics(fit)
                self.assertEqual(diag["divergences"], 0)
                self.assertLess(diag["rhat_max"], 1.01)
                self.assertGreater(min(diag["bulk_min"], diag["tail_min"]), 400)
                self.assertGreater(diag["bfmi_min"], .3)
                self.assertLess(diag["depth_max"], 10)
                # Запрещаем чтение любого CSV, кроме обучения. Ядро задержки
                # загружается функцией np.loadtxt и не зависит от отложенных фактов.
                reader = pd.read_csv
                def guard(p, *args, **kwargs):
                    self.assertEqual(p, DATA/"train.csv")
                    return reader(p, *args, **kwargs)
                with patch("pandas.read_csv", side_effect=guard):
                    data = training(c)
                    build(data)
                    sim = simulate(data, fit, np.random.default_rng(SEED+100+i))
                np.testing.assert_array_equal(draws["cases"], sim["cases"])
                np.testing.assert_allclose(draws["future_mu"], sim["mu"][:, -13:], rtol=1e-11)
                np.testing.assert_allclose(draws["future_r"], sim["r"][:, -13:], rtol=1e-11)
                self.assertTrue((draws["cases"] >= 0).all())
                z = summary(c, fit, draws)
                pd.testing.assert_frame_equal(saved[saved.code == c].reset_index(drop=True), z)
                for field in ["r", "y"]:
                    self.assertTrue(z[field+"50"].between(z[field+"05"], z[field+"95"]).all())
        test = saved[saved.h > 0]
        stats = pd.read_csv(RESULTS/"scores.csv")
        self.assertEqual(len(test), 52)
        self.assertAlmostEqual(metrics(test).mae, stats.loc[stats.code == "ALL", "mae"].iloc[0])


if __name__ == "__main__":
    unittest.main()

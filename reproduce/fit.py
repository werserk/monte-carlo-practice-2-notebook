"""Только обучение. Для показа достаточно demo.py."""
import argparse
import time

import numpy as np
import pymc as pm

from common import NAMES, RESULTS, SEED, training
from model import build, geometry


def fit(code, draws, tune, folder=RESULTS, cores=4):
    begin = time.monotonic()
    data = training(code)
    start, scale = geometry(data)
    rng_seed = SEED + list(NAMES).index(code)
    rng = np.random.default_rng(rng_seed)
    # Цепи начинают с разных соседних точек, все внутри носителя априорного закона.
    starts = [dict(log_r=start["log_r"] + rng.normal(0, 0.01, len(start["log_r"])),
                   seed=start["seed"] * rng.lognormal(0, .1),
                   alpha=rng.lognormal(np.log(6), .2)) for _ in range(4)]
    with build(data) as model:
        assert list(model.initial_point()) == ["log_r", "seed_log__", "alpha_log__"]
        step = pm.NUTS(scaling=scale, is_cov=True, target_accept=.9)
        print(code, "Граф готов", round(time.monotonic()-begin, 2), flush=True)
        trace = pm.sample(draws=draws, tune=tune, chains=4, cores=cores,
                          step=step, initvals=starts, random_seed=rng_seed,
                          progressbar=False, blas_cores=cores)
    # Оси цепь × итерация × (при наличии) день сохраняются до диагностики.
    post = {v: trace.posterior[v].values for v in ("log_r", "seed", "alpha")}
    stats = {v: trace.sample_stats[v].values for v in
             ("diverging", "tree_depth", "energy", "acceptance_rate", "n_steps")}
    np.savez_compressed(folder / f"{code}_fit.npz", **post, **stats, tune=tune, rng_seed=rng_seed)
    print(code, "секунд", round(time.monotonic()-begin, 2), "расходимостей",
          stats["diverging"].sum(), "шагов", stats["n_steps"].mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("code", choices=[*NAMES, "all"], nargs="?", default="all")
    args = parser.parse_args()
    for c in (NAMES if args.code == "all" else [args.code]):
        fit(c, draws=1200, tune=1000)

"""Собственный апостериорный прогноз. Для этого шага PyMC не нужна."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import nbinom

from common import NAMES, PAD, RESULTS, SEED, STEP, FUTURE, kernels, training


def forward(r, seed):
    """Строка — одна совместная траектория. Столбец — день с начала буфера."""
    g, delay = kernels()
    intensity = np.zeros_like(r, dtype=float)
    intensity[:, 0] = seed
    for t in range(1, r.shape[1]):
        # Берём прошлые когорты от ближайшей к самой давней (до 19 суток).
        lags = min(t, len(g))
        past = slice(t - lags, t)
        intensity[:, t] = (intensity[:, past] * r[:, past]) @ g[:lags][::-1]
    # Каждая когорта попадает в сводки с распределённой задержкой.
    # Оставляем только календарные дни, для которых строим прогноз или реплики.
    stop = r.shape[1]
    reports = np.stack([np.convolve(row, delay)[:stop] for row in intensity])
    return intensity, reports[:, PAD:]


def log_mass(k, mu, alpha):
    """log P(Y_t=k | обучение) в приближении смесью по строкам, для каждой даты."""
    # Вычисление в логарифмах защищает от потери точности в хвостах.
    a = alpha[:, None]
    log_p = nbinom.logpmf(k, a, a / (a + mu))
    return logsumexp(log_p, axis=0) - np.log(len(a))


def simulate(data, fit, rng):
    # Не перемешиваем параметры независимо: номер строки у R, seed и alpha общий.
    history = fit["log_r"].reshape(-1, len(data.cases) + PAD)
    alpha, seed = fit["alpha"].ravel(), fit["seed"].ravel()
    # 13 новых независимых приращений у каждой траектории. Внутри траектории
    # дни связаны накопленной суммой, поэтому нельзя разыграть их по отдельности.
    delta = rng.normal(0., STEP, (len(history), len(FUTURE)))
    future = history[:, -1:] + delta.cumsum(axis=1)
    r = np.exp(np.column_stack([history, future]))
    _, reports = forward(r, seed)
    # Единственный сценарий тестирования: на всём горизонте уровень 1 декабря.
    exposure = np.r_[data.exposure, np.repeat(data.exposure[-1], len(FUTURE))]
    mu = reports * exposure
    # Наконец добавляем шум регистрации и на обучении, и на горизонте.
    # NumPy задаёт закон через число успехов n=α и вероятность p=α/(α+μ).
    a = alpha[:, None]
    cases = rng.negative_binomial(n=a, p=a / (a + mu))
    return {"r": r[:, PAD:], "mu": mu, "cases": cases}


def predict(code, folder=RESULTS):
    # Отдельный поток случайных чисел, воспроизводимый и при запуске одной страны.
    rng = np.random.default_rng(SEED + 100 + list(NAMES).index(code))
    with np.load(folder / f"{code}_fit.npz") as fit:
        draws = simulate(training(code), fit, rng)
    # R в обучении уже хранится как log_r. Для экономии места пишем лишь продолжение.
    np.savez_compressed(folder / f"{code}_draws.npz", future_r=draws["r"][:, -len(FUTURE):],
                        cases=draws["cases"], future_mu=draws["mu"][:, -len(FUTURE):])


if __name__ == "__main__":
    for country in NAMES:
        predict(country)

"""Байесовская генеративная модель rt-live, адаптация setuppy на PyMC 6."""
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy.linalg import toeplitz, solve_triangular

from common import PAD, STEP, kernels


def lag_matrix(weights, n):
    # Строка t, столбец j: вес задержки t−j. Будущие значения не участвуют.
    column = np.zeros(n)
    column[:min(n, len(weights))] = weights[:n]
    return toeplitz(column, np.zeros(n))


def operators(n):
    g, delay = kernels()
    # Нулевой вес на главной диагонали исключает передачу в тот же день.
    return lag_matrix(np.r_[0., g], n), lag_matrix(delay, n)[PAD:]


def path(log_r, seed, G, B):
    """Скрытая интенсивность I и её свёртка с задержкой до регистрации."""
    # I[t] = sum_{j<t} G[t,j] * R[j] * I[j]. Важно: R относится к дню j!
    # Переносим сумму влево. Получается нижняя треугольная матрица с
    # единицами по диагонали. Прямая подстановка точно повторяет цикл scan.
    n = len(G)
    system = np.eye(n) - G * pt.exp(log_r)[None, :]
    rhs = pt.set_subtensor(pt.zeros(n)[0], seed)  # до стартовой когорты вклад равен 0
    intensity = pt.linalg.solve_triangular(system, rhs, lower=True, unit_diagonal=True)
    return intensity, B @ intensity  # первые PAD строк B уже отброшены


def build(data):
    n = PAD + len(data.dates)
    G, B = operators(n)
    with pm.Model() as model:
        # Для первого дня явно задаём умеренно широкий собственный prior.
        # Затем log R[t] = log R[t−1] + ε[t], ε независимы, σ = 0.035.
        log_r = pm.GaussianRandomWalk("log_r", sigma=STEP, shape=n,
                                      init_dist=pm.Normal.dist(mu=0., sigma=1.))
        # seed — интенсивность в первый скрытый день на единицу экспозиции.
        seed = pm.Exponential("seed", lam=1 / 0.02)
        # Чем меньше alpha, тем больше разброс при том же среднем.
        alpha = pm.Gamma("alpha", mu=6., sigma=1.)
        _, reported = path(log_r, seed, G, B)
        mu = data.exposure * reported  # ожидаемое число зарегистрированных случаев
        keep = np.flatnonzero(data.valid)
        # Условно на параметрах дни независимы. D(Y) = μ + μ²/α.
        pm.NegativeBinomial("cases", mu=mu[keep], alpha=alpha, observed=data.cases[keep])
    return model


def geometry(data):
    """Начальная точка и масштаб шагов NUTS. На саму плотность они не влияют."""
    n = PAD + len(data.dates)
    G, B = operators(n)
    # Около R=1, seed=1 находим чувствительность log μ к каждому log R.
    # Из (Id−G diag(R)) I = seed·e₀ следует dI = (Id−G)⁻¹ G diag(I) d log R.
    unit = np.eye(n)
    I = solve_triangular(unit - G, unit[:, 0], lower=True)
    dI = solve_triangular(unit - G, G * I, lower=True)
    J = (B @ dI) / (B @ I)[:, None]
    J = np.column_stack([J[data.valid], np.ones(data.valid.sum())])  # ещё log seed
    # Квадратичный штраф для первого значения, приращений и log seed.
    diff = np.diff(unit, axis=0) / STEP
    penalty = np.eye(n+1)
    penalty[:n, :n] = diff.T @ diff + np.outer(unit[0], unit[0])
    # При больших μ информация об одном log μ близка к alpha. Берём 6.
    precision = penalty + 6 * J.T @ J
    # Решение регуляризованной линейной задачи служит только стартом цепей.
    base = (B @ I) * 0.02 * data.exposure
    z = np.log((data.cases[data.valid] + 0.5) / base[data.valid])
    offset = np.linalg.solve(precision, 6 * J.T @ z)
    start = dict(log_r=offset[:n], seed=0.02 * np.exp(offset[n]), alpha=6.)
    # Внутренний порядок PyMC: log_r, log(seed), log(alpha).
    scale = np.eye(n+2)
    scale[:-1, :-1] = np.linalg.inv(precision)
    scale[-1, -1] = 1 / (36 + data.valid.sum() / 2)
    return start, scale

"""Локальный кеш параметров и статистик цепей MCMC."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict, cast

import numpy as np

from src.data import BoolArray, FloatArray, IntArray

type PosteriorValue = BoolArray | FloatArray | IntArray | int


class PosteriorParameters(TypedDict):
    """Совместные выборки параметров по цепям и итерациям.

    Attributes
    ----------
    log_r : ndarray of float, shape (n_chains, n_draws, n_days)
        Логарифм R. Ось дат начинается со скрытой истории.
    seed : ndarray of float, shape (n_chains, n_draws)
        Начальная интенсивность заражений. Ключ seed используется в PyMC и NPZ.
    alpha : ndarray of float, shape (n_chains, n_draws)
        Параметр разброса отрицательного биномиального закона.
    """

    log_r: FloatArray
    seed: FloatArray
    alpha: FloatArray


class PosteriorFit(PosteriorParameters):
    """Параметры и статистики NUTS одной страны.

    Статистики NUTS имеют оси (n_chains, n_draws). Поля tune и rng_seed
    содержат скалярные значения, которые NPZ возвращает как массивы формы ().
    """

    diverging: BoolArray
    tree_depth: IntArray
    energy: FloatArray
    acceptance_rate: FloatArray
    n_steps: FloatArray
    tune: int | IntArray
    rng_seed: int | IntArray


def load_posterior(path: Path, countries: Iterable[str]) -> dict[str, PosteriorFit]:
    """Загрузить параметры и статистики цепей из локального NPZ.

    Parameters
    ----------
    path : pathlib.Path
        Путь к архиву с результатами обучения.
    countries : iterable of str
        Коды стран, которые нужно прочитать.

    Returns
    -------
    dict of str to PosteriorFit
        Массивы по странам с сохранёнными осями цепей и итераций.
    """
    try:
        archive = np.load(path, allow_pickle=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Кеш {path} отсутствует. Установите USE_CACHE = False в main.ipynb "
            "и выполните все ячейки, чтобы обучить модели."
        ) from error
    with archive:
        return {
            country: cast(
                PosteriorFit,
                {
                    name.removeprefix(f"{country}_"): archive[name]
                    for name in archive.files
                    if name.startswith(f"{country}_")
                },
            )
            for country in countries
        }


def save_posterior(path: Path, fits: Mapping[str, PosteriorFit]) -> None:
    """Атомарно заменить NPZ с результатами для всех стран.

    Parameters
    ----------
    path : pathlib.Path
        Путь к итоговому архиву.
    fits : mapping of str to PosteriorFit
        Параметры и статистики цепей, сгруппированные по коду страны.
    """
    arrays = {
        f"{country}_{name}": array
        for country, fit in fits.items()
        for name, array in cast(Mapping[str, PosteriorValue], fit).items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, allow_pickle=False, **arrays)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

"""Локальный кеш параметров и статистик цепей MCMC."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

if TYPE_CHECKING:
    from xarray import DataTree

import numpy as np

from src.data import BoolArray, FloatArray, IntArray

type PosteriorValue = BoolArray | FloatArray | IntArray | int | str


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
    nuts_init: NotRequired[str]  # Отсутствует у старых архивов со своей инициализацией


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
                    name.removeprefix(f"{country}_"): (
                        str(archive[name])
                        if name == f"{country}_nuts_init"
                        else archive[name]
                    )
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


def posterior_from_trace(
    trace: "DataTree", tune: int, random_seed: int
) -> PosteriorFit:
    """Извлечь параметры и диагностики PyMC с раздельными осями цепей и итераций.

    Parameters
    ----------
    trace : xarray.DataTree
        Результат pm.sample.
    tune : int
        Число итераций разогрева одной цепи.
    random_seed : int
        Начальное состояние генератора при обучении.

    Returns
    -------
    PosteriorFit
        Выборки и параметры запуска в формате локального кеша.
    """
    return {
        "log_r": trace.posterior["log_r"].values,
        "seed": trace.posterior["seed"].values,
        "alpha": trace.posterior["alpha"].values,
        "diverging": trace.sample_stats["diverging"].values,
        "tree_depth": trace.sample_stats["tree_depth"].values,
        "energy": trace.sample_stats["energy"].values,
        "acceptance_rate": trace.sample_stats["acceptance_rate"].values,
        "n_steps": trace.sample_stats["n_steps"].values,
        "tune": tune,
        "rng_seed": random_seed,
    }

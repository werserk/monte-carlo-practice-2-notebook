"""Чтение и атомарная запись локального кеша четырёх цепей по странам."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def load_posterior(path, countries):
    """Вернуть параметры и статистики цепей, сгруппированные по странам."""
    try:
        archive = np.load(path, allow_pickle=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Кеш {path} отсутствует. Установите USE_CACHE = False в main.ipynb "
            "и выполните все ячейки, чтобы обучить модели."
        ) from error
    with archive:
        return {
            country: {
                name.removeprefix(f"{country}_"): archive[name]
                for name in archive.files
                if name.startswith(f"{country}_")
            }
            for country in countries
        }


def save_posterior(path, fits):
    """Заменить кеш после успешной записи всех стран в один архив."""
    arrays = {
        f"{country}_{name}": array
        for country, fit in fits.items()
        for name, array in fit.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

"""Локальные ряды регистраций и подготовка экспозиции."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NAMES = {"RUS": "Россия", "ITA": "Италия", "DEU": "Германия", "FRA": "Франция"}
END = pd.Timestamp("2020-12-01")
FUTURE = pd.date_range(END + pd.Timedelta(days=1), "2020-12-14")
SEED = 28122026     # генератор случайных чисел, не параметр seed в модели


@dataclass
class Series:
    dates: pd.DatetimeIndex
    cases: np.ndarray
    exposure: np.ndarray

    @property
    def valid(self):
        # Отрицательная ревизия не имеет вероятности в модели счётных данных.
        # Сохраняем дату для динамики и просто пропускаем слагаемое правдоподобия.
        return self.cases >= 0


def training(code, path=DATA / "train.csv"):
    frame = pd.read_csv(path, parse_dates=["date"])
    df = frame[frame.code == code].set_index("date").sort_index()
    if not df.index.equals(pd.date_range("2020-01-01", END)) or df.cases.isna().any():
        raise ValueError(f"{code}: нарушены границы или полнота обучающего ряда")
    # Отсекаем только начальный фрагмент. Повторные спады, в т. ч. нули, остаются.
    start = df.index[df.cases > 100][0]
    df = df.loc[start:]
    # Между известными накопленными числами распределяем прирост равномерно.
    # Вне их диапазона продолжаем ближайший доступный суточный темп.
    daily = df.total.interpolate(limit_area="inside").diff().bfill().ffill()
    if daily.isna().any() or (daily < 0).any():
        raise ValueError("Недостаточно сводок о тестах или отрицательная разность")
    # Среднее за последние 7 дней уменьшает влияние несовпадения дат сводок.
    volume = daily.rolling(7, min_periods=1).mean().to_numpy()
    exposure = np.clip(volume, 0.1 * volume.max(), 1e9)
    return Series(df.index, df.cases.to_numpy(dtype=int), exposure)


def facts(code, path=DATA / "test.csv"):
    """Прочитать отложенные регистрации одной страны для оценки прогноза."""
    frame = pd.read_csv(path, parse_dates=["date"])
    cases = frame[frame.code == code].set_index("date").cases.sort_index()
    if not cases.index.equals(FUTURE) or cases.isna().any() or (cases < 0).any():
        raise ValueError("Ошибка дат или значений отложенной выборки")
    return cases.to_numpy()

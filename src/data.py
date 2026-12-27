"""Локальные ряды регистраций и подготовка экспозиции."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type BoolArray = NDArray[np.bool_]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
COUNTRY_NAMES = {"RUS": "Россия", "ITA": "Италия", "DEU": "Германия", "FRA": "Франция"}
TRAIN_START = pd.Timestamp("2020-01-01")
TRAIN_END = cast(pd.Timestamp, pd.Timestamp("2020-12-01"))
FORECAST_END = pd.Timestamp("2020-12-14")
FORECAST_DATES = pd.date_range(TRAIN_END + pd.Timedelta(days=1), FORECAST_END)
RANDOM_SEED = 28122026

CASE_THRESHOLD = 100
TEST_SMOOTHING_DAYS = 7
MIN_EXPOSURE_FRACTION = 0.1
MAX_EXPOSURE = 1e9


class PredictiveTrajectories(TypedDict):
    """Предсказанные массивы с осями (траектория, календарный день).

    r хранит репродуктивное число, mu — ожидаемые регистрации,
    а cases — разыгранные регистрации в случаях за сутки.
    """

    r: FloatArray
    mu: FloatArray
    cases: IntArray


@dataclass
class TrainingSeries:
    """Дневной обучающий ряд после отсечения начального периода.

    Attributes
    ----------
    dates : pandas.DatetimeIndex
        Непрерывный календарь от первого превышения порога до отсечки.
    cases : ndarray of int, shape (n_days,)
        Регистрации по датам, включая отрицательные ревизии.
    exposure : ndarray of float, shape (n_days,)
        Сглаженный и ограниченный объём тестирования в сутки.
    """

    dates: pd.DatetimeIndex
    cases: IntArray
    exposure: FloatArray

    @property
    def valid_case_mask(self) -> BoolArray:
        """Вернуть маску неотрицательных счётчиков для правдоподобия."""
        return self.cases >= 0


def load_training_series(
    country_code: str, path: str | Path = DATA_DIR / "train.csv"
) -> TrainingSeries:
    """Подготовить дневные регистрации и экспозицию одной страны.

    Parameters
    ----------
    country_code : str
        Трёхбуквенный код страны.
    path : str or pathlib.Path, optional
        CSV с обучающим календарём, регистрациями и накопленным тестированием.

    Returns
    -------
    TrainingSeries
        Три ряда с общей осью дат. Отрицательные ревизии остаются в календаре.
    """
    frame = pd.read_csv(path, parse_dates=["date"])
    country_rows = frame[frame.code == country_code].set_index("date").sort_index()
    calendar = pd.date_range(TRAIN_START, TRAIN_END)
    if not country_rows.index.equals(calendar) or country_rows.cases.isna().any():
        raise ValueError(
            f"{country_code}: нарушены границы или полнота обучающего ряда"
        )

    # Отсекаем начальный фрагмент. Повторные спады остаются в ряду.
    first_date = country_rows.index[country_rows.cases > CASE_THRESHOLD][0]
    country_rows = country_rows.loc[first_date:]
    # Интерполируем накопленный объём и продолжаем ближайший темп на краях.
    daily_tests = (
        country_rows.total.interpolate(limit_area="inside").diff().bfill().ffill()
    )
    if daily_tests.isna().any() or (daily_tests < 0).any():
        raise ValueError("Недостаточно сводок о тестах или отрицательная разность")

    smoothed_tests = (
        daily_tests.rolling(TEST_SMOOTHING_DAYS, min_periods=1).mean().to_numpy()
    )
    exposure = np.clip(
        smoothed_tests, MIN_EXPOSURE_FRACTION * smoothed_tests.max(), MAX_EXPOSURE
    )
    dates = country_rows.index
    if not isinstance(dates, pd.DatetimeIndex):
        raise ValueError(f"{country_code}: индекс регистраций должен содержать даты")
    return TrainingSeries(dates, country_rows.cases.to_numpy(dtype=int), exposure)


def load_held_out_cases(
    country_code: str, path: str | Path = DATA_DIR / "test.csv"
) -> IntArray:
    """Прочитать отложенные регистрации одной страны.

    Parameters
    ----------
    country_code : str
        Трёхбуквенный код страны.
    path : str or pathlib.Path, optional
        CSV с фактическими регистрациями на отложенных датах.

    Returns
    -------
    ndarray of int, shape (n_forecast_days,)
        Числа регистраций в порядке дат прогноза.
    """
    frame = pd.read_csv(path, parse_dates=["date"])
    cases = frame[frame.code == country_code].set_index("date").cases.sort_index()
    if (
        not cases.index.equals(FORECAST_DATES)
        or cases.isna().any()
        or (cases < 0).any()
    ):
        raise ValueError("Ошибка дат или значений отложенной выборки")
    return cases.to_numpy()


def load_reporting_delay() -> FloatArray:
    """Прочитать веса задержки регистрации, начиная с нулевого лага.

    Returns
    -------
    ndarray of float
        Вероятности задержки по дням из исходного файла rt-live.
    """
    return np.loadtxt(DATA_DIR / "p_delay.csv", skiprows=1)

"""Подготовка таблиц для отображения в ноутбуке."""

from collections.abc import Mapping
from typing import cast

import numpy as np
import pandas as pd

from src.data import COUNTRY_NAMES, FORECAST_DATES, FloatArray, IntArray, TrainingSeries

DATE_FORMAT = "%d.%m"
ERROR_LABELS = {"mae": "MAE rt-live", "weekly_mae": "MAE повтор недели"}


def training_table(training_series: Mapping[str, TrainingSeries]) -> pd.DataFrame:
    """Показать границы и объём данных после отсечения начального периода.

    Parameters
    ----------
    training_series : mapping
        Обучающие ряды по кодам стран.

    Returns
    -------
    pandas.DataFrame
        По одной строке на страну.
    """
    training_rows = []
    for country, data in training_series.items():
        training_rows.append(
            {
                "Страна": COUNTRY_NAMES[country],
                "Начало": data.dates[0].strftime(DATE_FORMAT),
                "Случаев в первый день": data.cases[0],
                "Дат": len(data.dates),
                "В правдоподобии": data.valid_case_mask.sum(),
                "Экспозиция 01.12": round(data.exposure[-1]),
            }
        )
    return pd.DataFrame(training_rows).set_index("Страна")


def diagnostics_table(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Оформить ключевые диагностики цепей.

    Parameters
    ----------
    diagnostics : pandas.DataFrame
        Сводки ArviZ с кодами стран в индексе.

    Returns
    -------
    pandas.DataFrame
        Шесть показателей в порядке отчёта.
    """
    labels = {
        "rhat_max": "R̂",
        "bulk_min": "ESS bulk",
        "tail_min": "ESS tail",
        "bfmi_min": "BFMI",
        "divergences": "Расходимости",
        "depth_max": "Глубина",
    }
    selected = cast(pd.DataFrame, diagnostics[list(labels)])
    return selected.rename(index=COUNTRY_NAMES, columns=labels).round(4)


def reproduction_table(
    history: pd.DataFrame, selected_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Сопоставить медианы R на выбранные даты.

    Parameters
    ----------
    history : pandas.DataFrame
        Квантили R на обучении.
    selected_dates : pandas.DatetimeIndex
        Даты сравнения.

    Returns
    -------
    pandas.DataFrame
        Медианы по странам и датам.
    """
    selected_r = history[history.date.isin(selected_dates)]
    return (
        selected_r.pivot(index="code", columns="date", values="r50")
        .reindex(index=list(COUNTRY_NAMES))
        .rename(index=COUNTRY_NAMES)
        .rename(columns=lambda date: date.strftime(DATE_FORMAT))
        .rename_axis(index="Страна", columns="Медиана R(t)")
        .round(2)
    )


def forecast_interval(frame: pd.DataFrame, field: str, decimals: int) -> list[str]:
    """Оформить медиану и границы центрального интервала для таблицы.

    Parameters
    ----------
    frame : pandas.DataFrame
        Дневные сводки прогноза с колонками квантилей 05, 50 и 95.
    field : str
        Префикс колонки. y обозначает регистрации, r обозначает R.
    decimals : int
        Число знаков после десятичной точки.

    Returns
    -------
    list of str
        По одной строке с медианой и интервалом на дату.
    """
    return [
        f"{mid:.{decimals}f} [{lo:.{decimals}f} – {hi:.{decimals}f}]"
        for lo, mid, hi in frame[[field + "05", field + "50", field + "95"]].to_numpy()
    ]


def forecast_table(daily: pd.DataFrame, country: str) -> pd.DataFrame:
    """Показать интервалы регистрации и R за весь горизонт.

    Parameters
    ----------
    daily : pandas.DataFrame
        Квантили по странам и датам.
    country : str
        Код страны.

    Returns
    -------
    pandas.DataFrame
        Прогноз с датами в индексе.
    """
    part = cast(pd.DataFrame, daily.loc[(daily["h"] > 0) & (daily["code"] == country)])
    if part.date.tolist() != list(FORECAST_DATES):
        raise ValueError(f"{country}: даты прогноза не совпадают с календарём")
    return (
        pd.DataFrame(
            {
                "Дата": part.date.dt.strftime(DATE_FORMAT),
                "Регистрации": forecast_interval(part, "y", 0),
                "R(t)": forecast_interval(part, "r", 2),
            }
        )
        .set_index("Дата")
        .rename_axis(COUNTRY_NAMES[country])
    )


def country_accuracy_table(overall: pd.DataFrame) -> pd.DataFrame:
    """Оформить итоговые ошибки и покрытие интервалов.

    Parameters
    ----------
    overall : pandas.DataFrame
        Метрики по странам и всей выборке за полный горизонт.

    Returns
    -------
    pandas.DataFrame
        MAE, число попаданий и средняя ширина интервала.
    """
    labels = {**ERROR_LABELS, "hits": "В интервале", "width": "Ширина 90%"}
    summary = cast(pd.DataFrame, overall.set_index("code")[list(labels)]).copy()
    summary["hits"] = summary["hits"].astype(int)
    return (
        summary.rename(index={**COUNTRY_NAMES, "ALL": "Все страны"}, columns=labels)
        .rename_axis("Страна")
        .round(1)
    )


def window_accuracy_table(windows: pd.DataFrame) -> pd.DataFrame:
    """Оформить сравнение ошибок по окнам прогноза.

    Parameters
    ----------
    windows : pandas.DataFrame
        Метрики для каждой страны и всех стран вместе.

    Returns
    -------
    pandas.DataFrame
        Две средние абсолютные ошибки по каждому окну.
    """
    pooled = cast(pd.DataFrame, windows.loc[windows["code"] == "ALL"])
    summary = cast(pd.DataFrame, pooled.set_index("window")[list(ERROR_LABELS)])
    return summary.rename(columns=ERROR_LABELS).rename_axis("Окно").round(1)


def daily_forecast(
    country: str,
    training_dates: pd.DatetimeIndex,
    case_quantiles: Mapping[str, FloatArray | IntArray],
    r_quantiles: Mapping[str, FloatArray | IntArray],
) -> pd.DataFrame:
    """Совместить квантили с календарём обучения и прогноза.

    Parameters
    ----------
    country : str
        Код страны.
    training_dates : pandas.DatetimeIndex
        Даты обучающего периода.
    case_quantiles, r_quantiles : mapping
        Квантили регистраций и R для общего календаря.

    Returns
    -------
    pandas.DataFrame
        Дневные значения с h = 0 на обучении и h от 1 до 13 на прогнозе.
    """
    horizon = np.r_[
        np.zeros(len(training_dates), dtype=int), np.arange(1, len(FORECAST_DATES) + 1)
    ]
    return pd.DataFrame(
        {
            "date": training_dates.append(FORECAST_DATES),
            "code": country,
            "h": horizon,
            **case_quantiles,
            **r_quantiles,
        }
    )


def first_draw_table(first_day: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """Показать первую совместную итерацию на следующий день после обучения.

    Parameters
    ----------
    first_day : mapping
        Пары R и μ по кодам стран.

    Returns
    -------
    pandas.DataFrame
        Значения первого прогнозного дня.
    """
    date = FORECAST_DATES[0].strftime(DATE_FORMAT)
    return (
        pd.DataFrame.from_dict(
            dict(first_day), orient="index", columns=[f"R {date}", f"μ {date}"]
        )
        .rename(index=COUNTRY_NAMES)
        .rename_axis("Страна")
        .round(3)
    )

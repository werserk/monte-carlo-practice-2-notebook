"""Агрегация ошибок на отложенных датах без округления."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd


@dataclass
class ForecastScores:
    """Метрики за полный период, по окнам и по отдельным дням прогноза."""

    overall: pd.DataFrame
    windows: pd.DataFrame
    by_horizon: pd.DataFrame


def summarize_forecast_errors(group: pd.DataFrame) -> pd.Series:
    """Усреднить ошибки по парам страна-день с одинаковыми весами.

    Parameters
    ----------
    group : pandas.DataFrame
        Факты, ошибки, интервалы и логарифмы предсказательных вероятностей.

    Returns
    -------
    pandas.Series
        Сводные метрики и число наблюдений.
    """
    error = group["error"]
    return pd.Series(
        dict(
            n=len(group),
            mae=group["absolute_error"].mean(),
            rmse=np.sqrt((error**2).mean()),
            wape_pct=100 * group["absolute_error"].sum() / group["actual"].sum(),
            bias=error.mean(),
            width=group["interval_width"].mean(),
            hits=group["covered"].sum(),
            weekly_mae=group["weekly_absolute_error"].mean(),
            mean_neg_log_mass=-group["log_mass"].mean(),
        )
    )


def evaluate_forecast(
    scored: pd.DataFrame, window_ends: Sequence[int]
) -> ForecastScores:
    """Свести ошибки по странам и горизонту для отчёта и экспорта.

    Parameters
    ----------
    scored : pandas.DataFrame
        По одной строке на страну и день прогноза, начиная с h = 1.
    window_ends : sequence of int
        Последние дни последовательных окон включительно.

    Returns
    -------
    ForecastScores
        Метка ALL означает объединение наблюдений всех стран.
    """
    edges = [0, *window_ends]
    if not window_ends or edges[-1] != scored["h"].max() or any(np.diff(edges) <= 0):
        raise ValueError("Окна должны последовательно покрывать горизонт прогноза")
    labels = [f"{start + 1}–{end}" for start, end in zip(edges, window_ends)]
    both = pd.concat([scored, scored.assign(code="ALL")])
    both["window"] = pd.cut(both["h"], edges, labels=labels)
    overall = (
        both.groupby("code", sort=False)
        .apply(summarize_forecast_errors)
        .assign(window=f"1–{edges[-1]}")
        .reset_index()
    )
    windows = (
        both.groupby(["code", "window"], sort=False, observed=True)
        .apply(summarize_forecast_errors)
        .reset_index()
    )
    by_horizon = scored.groupby("h").apply(summarize_forecast_errors)
    return ForecastScores(overall, windows, cast(pd.DataFrame, by_horizon))

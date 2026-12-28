"""Общий стиль и прорисовка моделей, прогнозов и наблюдений."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib_inline.backend_inline import set_matplotlib_formats
from pandas import DataFrame, Timestamp

from src.data import COUNTRY_NAMES, RANDOM_SEED, TRAIN_END, IntArray

DATE_FORMAT = "%d.%m"
ZOOM_TRAIN_DAYS = 28
PLOT_TRAJECTORIES = 5

TRAIN_COLOR = "#16847a"
FORECAST_COLOR = "#bd5a21"
CASES_PER_THOUSAND = 1000


def configure_plots() -> None:
    """Выводить PNG и использовать общий стиль графиков ноутбука."""
    set_matplotlib_formats("png")
    plt.rcParams.update(
        {
            "figure.dpi": 105,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )


def display_figure(fig: Figure, alt: str) -> None:
    """Вывести рисунок в ноутбуке и закрыть его в Matplotlib.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Готовый рисунок.
    alt : str
        Текстовое описание для сохранённого изображения.
    """
    display(fig, metadata={"image/png": {"alt": alt}})
    plt.close(fig)


def plot_registration_panel(
    ax: Axes,
    summary: DataFrame,
    observed: IntArray,
    trajectories: IntArray,
    start_date: Timestamp,
    title: str,
    date_format: str,
) -> None:
    """Показать предсказания и фактические регистрации на одной оси.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Ось, на которую добавляются линии и точки.
    summary : pandas.DataFrame
        Даты и квантили y05, y50, y95 в случаях за сутки.
    observed : ndarray of int, shape (n_days,)
        Фактические регистрации на тех же датах.
    trajectories : ndarray of int, shape (n_paths, n_days)
        Выбранные предсказанные траектории в случаях за сутки.
    start_date : pandas.Timestamp
        Первая видимая дата.
    title : str
        Заголовок панели.
    date_format : str
        Шаблон strftime для подписей дат.
    """
    # Последняя дата обучения соединяет линии и заливки на границе прогноза.
    for period, color, label in (
        (summary.date <= TRAIN_END, TRAIN_COLOR, "Обучение"),
        (summary.date >= TRAIN_END, FORECAST_COLOR, "Прогноз"),
    ):
        selection = period & (summary.date >= start_date)
        part = summary.loc[selection]
        ax.plot(
            part.date,
            trajectories[:, selection.to_numpy()].T / CASES_PER_THOUSAND,
            linewidth=0.7,
            color=color,
            alpha=0.36,
        )
        ax.fill_between(
            part.date,
            part.y05 / CASES_PER_THOUSAND,
            part.y95 / CASES_PER_THOUSAND,
            color=color,
            alpha=0.13,
        )
        ax.plot(
            part.date,
            part.y50 / CASES_PER_THOUSAND,
            color=color,
            linewidth=1.9,
            label=label,
        )
    valid = (summary.date >= start_date) & (observed >= 0)
    ax.scatter(
        summary.date[valid],
        observed[valid] / CASES_PER_THOUSAND,
        color="#263238",
        s=10,
        label="Факт",
        zorder=3,
    )
    ax.axvline(mdates.date2num(TRAIN_END), color="0.4", linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.set(title=title, ylabel="Тысяч случаев")


def plot_reproduction_numbers(history: DataFrame) -> None:
    """Показать медиану и центральный интервал R по четырём странам.

    Parameters
    ----------
    history : pandas.DataFrame
        Даты и квантили r05, r50, r95 по странам.
    """
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.4), layout="constrained")
    for ax, (country, title) in zip(axes.flat, COUNTRY_NAMES.items()):
        part = history[history.code == country]
        ax.fill_between(part.date, part.r05, part.r95, color=TRAIN_COLOR, alpha=0.18)
        ax.plot(part.date, part.r50, color=TRAIN_COLOR)
        ax.axhline(1, color="0.4", linestyle="--", linewidth=0.8)
        ax.set(title=title, ylabel="R(t)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter(DATE_FORMAT))
    display_figure(
        fig, "Медианы и центральные 90% R(t) до 1 декабря по четырём странам."
    )


def plot_case_forecast(country: str, summary: DataFrame, cases: IntArray) -> None:
    """Сопоставить весь ряд и участок у границы обучения.

    Parameters
    ----------
    country : str
        Код страны.
    summary : pandas.DataFrame
        Календарь, факты и квантили регистраций.
    cases : ndarray of int
        Совместные траектории регистраций за обучение и прогноз.
    """
    title = COUNTRY_NAMES[country]
    observed = summary["actual"].to_numpy(dtype=int)
    # Одинаковые траектории на обеих панелях и по обе стороны от границы.
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.choice(len(cases), size=PLOT_TRAJECTORIES, replace=False)
    trajectories = cases[indices]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.3), layout="constrained")
    start_date = summary["date"].iloc[0]
    assert isinstance(start_date, pd.Timestamp)
    plot_registration_panel(
        axes[0],
        summary,
        observed,
        trajectories,
        start_date,
        f"{title} · весь период",
        DATE_FORMAT,
    )
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    zoom_start = TRAIN_END - pd.Timedelta(days=ZOOM_TRAIN_DAYS - 1)
    assert isinstance(zoom_start, pd.Timestamp)
    plot_registration_panel(
        axes[1],
        summary,
        observed,
        trajectories,
        zoom_start,
        "Последние 4 недели обучения и прогноз",
        DATE_FORMAT,
    )
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    display_figure(
        fig,
        f"{title}. Обучение, декабрьский прогноз и факты. "
        "Справа увеличен участок вокруг 1 декабря.",
    )


def plot_forecast_accuracy(by_horizon: DataFrame) -> None:
    """Сравнить ошибки двух прогнозов для каждого дня горизонта.

    Parameters
    ----------
    by_horizon : pandas.DataFrame
        MAE модели и повтора недели с индексом по дням прогноза.
    """
    fig, ax = plt.subplots(figsize=(7.5, 3.3), layout="constrained")
    ax.plot(
        by_horizon.index,
        by_horizon["mae"],
        color=FORECAST_COLOR,
        marker="o",
        label="rt-live",
    )
    ax.plot(
        by_horizon.index,
        by_horizon["weekly_mae"],
        color=TRAIN_COLOR,
        marker=".",
        label="Повтор недели",
    )
    ax.set(xlabel="День прогноза", ylabel="MAE, случаев", xticks=by_horizon.index)
    ax.set_ylim(bottom=0)
    ax.legend()
    display_figure(fig, "MAE по 13 дням прогноза для rt-live и повтора недели.")

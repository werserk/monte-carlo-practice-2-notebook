"""Общий стиль и прорисовка моделей, прогнозов и наблюдений."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from IPython.display import display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib_inline.backend_inline import set_matplotlib_formats
from pandas import DataFrame, Timestamp

from src.data import TRAIN_END, IntArray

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
        Даты, горизонт и квантили y05, y50, y95 в случаях за сутки.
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
    for is_future, color, label in (
        (False, TRAIN_COLOR, "Реплики обучения"),
        (True, FORECAST_COLOR, "Прогноз"),
    ):
        selection = ((summary.h > 0) == is_future) & (summary.date >= start_date)
        part = summary.loc[selection]
        ax.plot(
            part.date,
            trajectories[:, selection.to_numpy()].T / CASES_PER_THOUSAND,
            linewidth=0.7,
            color=color,
            alpha=0.23,
        )
        ax.fill_between(
            part.date,
            part.y05 / CASES_PER_THOUSAND,
            part.y95 / CASES_PER_THOUSAND,
            color=color,
            alpha=0.18,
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
        s=9,
        label="Факт",
        zorder=3,
    )
    ax.axvline(mdates.date2num(TRAIN_END), color="0.4", linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.set(title=title, ylabel="Тысяч случаев")

"""Общий стиль и прорисовка моделей, прогнозов и наблюдений."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from IPython.display import display
from matplotlib_inline.backend_inline import set_matplotlib_formats

from src.data import END

TRAIN_COLOR = "#16847a"
FORECAST_COLOR = "#bd5a21"
CASES_PER_THOUSAND = 1000


def configure_plots():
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


def show_figure(fig, alt):
    """Сохранить PNG с описанием и закрыть фигуру после вывода."""
    display(fig, metadata={"image/png": {"alt": alt}})
    plt.close(fig)


def panel(ax, summary, observed, paths, start, title, date_format):
    """Совместить пять траекторий, сводку всех итераций и факты на одной оси."""
    for is_future, color, label in (
        (False, TRAIN_COLOR, "Реплики обучения"),
        (True, FORECAST_COLOR, "Прогноз"),
    ):
        selection = ((summary.h > 0) == is_future) & (summary.date >= start)
        part = summary.loc[selection]
        ax.plot(
            part.date,
            paths[:, selection.to_numpy()].T / CASES_PER_THOUSAND,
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
    valid = (summary.date >= start) & (observed >= 0)
    ax.scatter(
        summary.date[valid],
        observed[valid] / CASES_PER_THOUSAND,
        color="#263238",
        s=9,
        label="Факт",
        zorder=3,
    )
    ax.axvline(END, color="0.4", linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.set(title=title, ylabel="Тысяч случаев")

"""Подготовка таблиц для отображения в ноутбуке."""

from collections.abc import Mapping
from typing import cast

import pandas as pd

from src.data import COUNTRY_NAMES, TrainingSeries

DATE_FORMAT = "%d.%m"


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
        Четыре показателя в порядке отчёта.
    """
    labels = {
        "rhat_max": "Макс. R̂",
        "bulk_min": "Мин. ESS bulk",
        "tail_min": "Мин. ESS tail",
        "divergences": "Расходимости",
    }
    selected = cast(pd.DataFrame, diagnostics[list(labels)])
    return (
        selected.rename(index=COUNTRY_NAMES, columns=labels)
        .rename_axis("Страна")
        .round({"Макс. R̂": 4, "Мин. ESS bulk": 0, "Мин. ESS tail": 0})
    )

"""Экспорт выборок прогноза и числовых сводок полного прогона."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FORECAST_DATES, PredictiveTrajectories
from src.evaluation import ForecastScores


def export_results(
    results_dir: Path,
    predictions: Mapping[str, PredictiveTrajectories],
    diagnostics: pd.DataFrame,
    evaluated: pd.DataFrame,
    scores: ForecastScores,
) -> None:
    """Записать результаты по странам и общие таблицы без округления.

    Parameters
    ----------
    results_dir : pathlib.Path
        Корневой каталог результатов.
    predictions : mapping
        Траектории R, μ и регистраций за обучение и прогноз по странам.
    diagnostics : pandas.DataFrame
        Диагностики цепей с индексом по странам.
    evaluated : pandas.DataFrame
        Дневные квантили, наблюдения и базовый прогноз.
    scores : ForecastScores
        Сводки точности, использованные в отчёте.
    """
    prediction_dir = results_dir / "predictions"
    metrics_dir = results_dir / "metrics"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    future = slice(-len(FORECAST_DATES), None)
    for country, draws in predictions.items():
        np.savez_compressed(
            prediction_dir / f"{country}_draws.npz",
            allow_pickle=False,
            future_r=draws["r"][:, future],
            future_mu=draws["mu"][:, future],
            cases=draws["cases"],
        )
    evaluated.to_csv(metrics_dir / "daily.csv", index=False)
    diagnostics.to_csv(metrics_dir / "diagnostics.csv")
    pd.concat([scores.overall, scores.windows]).to_csv(
        metrics_dir / "scores.csv", index=False
    )
    scores.by_horizon.to_csv(metrics_dir / "horizon.csv")

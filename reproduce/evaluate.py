"""Диагностика цепей и проверка *зафиксированного* прогноза на отложенных фактах."""
import numpy as np
import pandas as pd
import arviz as az

from common import NAMES, RESULTS, DATA, FUTURE, PAD, training
from predict import log_mass


def diagnostics(fit):
    # Не объединяем цепи до расчёта R-hat и ESS. Включаем каждый день log R,
    # в том числе скрытый буфер, и оба скалярных параметра.
    params = np.concatenate((fit["log_r"], fit["seed"][..., None],
                             fit["alpha"][..., None]), axis=2)
    return dict(rhat_max=np.max(az.rhat(params, method="rank")),
                bulk_min=np.min(az.ess(params, method="bulk")),
                tail_min=np.min(az.ess(params, method="tail", prob=(.05, .95))),
                bfmi_min=np.min(az.bfmi(fit["energy"])),
                divergences=fit["diverging"].sum(),
                depth_max=fit["tree_depth"].max(),
                acceptance=fit["acceptance_rate"].mean(),
                alpha_med=np.median(fit["alpha"]), seed_med=np.median(fit["seed"]))


def facts(code, path=DATA / "test.csv"):
    # Это единственное место в конвейере анализа, где читаются тестовые факты.
    df = pd.read_csv(path, parse_dates=["date"])
    y = df[df.code == code].set_index("date").cases.sort_index()
    if not y.index.equals(FUTURE) or y.isna().any() or (y < 0).any():
        raise ValueError("Ошибка дат или значений отложенной выборки")
    return y.to_numpy()


def summary(code, fit, draws):
    data = training(code)
    hist = np.exp(fit["log_r"][:, :, PAD:]).reshape(-1, len(data.cases))
    r = np.column_stack([hist, draws["future_r"]])
    frame = pd.DataFrame({"date": data.dates.append(FUTURE), "code": code,
                          "h": np.r_[np.zeros(len(data.cases), int), np.arange(1, 14)]})
    # Центральные интервалы по датам. Для дискретного ряда выбираем порядок
    # статистики, чтобы даже при чётном размере выборки получить целый счётчик.
    for name, array in [("y", draws["cases"]), ("r", r)]:
        method = "inverted_cdf" if name == "y" else "linear"
        for tag, col in zip(["05", "50", "95"], np.quantile(array, [.05, .50, .95],
                                                             axis=0, method=method)):
            frame[name + tag] = col
    test = facts(code)
    frame["actual"] = np.r_[data.cases, test]
    # Недельный наивный прогноз циклически повторяет последнюю известную неделю.
    frame.loc[frame.h > 0, "weekly"] = np.resize(data.cases[-7:], len(test))
    frame.loc[frame.h > 0, "log_mass"] = log_mass(test, draws["future_mu"], fit["alpha"].ravel())
    return frame


def metrics(group):
    error = group.y50 - group.actual
    return pd.Series(dict(n=len(group), mae=error.abs().mean(),
                          rmse=np.sqrt((error**2).mean()),
                          wape_pct=100 * error.abs().sum() / group.actual.sum(),
                          bias=error.mean(), width=(group.y95 - group.y05).mean(),
                          hits=group.actual.between(group.y05, group.y95).sum(),
                          weekly_mae=(group.weekly - group.actual).abs().mean(),
                          mean_neg_log_mass=-group.log_mass.mean()))


def evaluate(folder=RESULTS):
    daily, stats = [], []
    for code in NAMES:
        with np.load(folder / f"{code}_fit.npz") as fit, np.load(folder / f"{code}_draws.npz") as draws:
            stats.append({"code": code, **diagnostics(fit)})
            daily.append(summary(code, fit, draws))
    table = pd.concat(daily, ignore_index=True)
    test = table[table.h > 0].copy()
    test["window"] = pd.cut(test.h, [0, 3, 7, 13], labels=["1–3", "4–7", "8–13"])
    table.to_csv(folder / "daily.csv", index=False)
    pd.DataFrame(stats).to_csv(folder / "diagnostics.csv", index=False)
    # ALL усредняет ошибки отдельных пар страна-день, без взаимной компенсации.
    both = pd.concat([test, test.assign(code="ALL")])
    total = both.groupby("code", sort=False).apply(metrics).assign(window="1–13").reset_index()
    parts = both.groupby(["code", "window"], sort=False, observed=True).apply(metrics).reset_index()
    pd.concat([total, parts]).to_csv(folder / "scores.csv", index=False)
    test.groupby("h").apply(metrics).to_csv(folder / "horizon.csv")
    print(total.round(2).to_string(index=False))
    print(pd.DataFrame(stats).round(4).to_string(index=False))


if __name__ == "__main__":
    evaluate()

# Практика № 2. rt-live и прогноз регистраций

[Условие](practice-2-assignment.pdf) · [Подробный разбор шести заданий](practice-2-answers.pdf) · [Ноутбук с результатами](practice-2-end2end.ipynb) · [Офлайн-показ в PDF](demo/Demo.pdf)

Ретроспективный разбор четырёх агрегированных дневных рядов COVID-19 за 2020 год. Для России, Италии, Германии и Франции модель оценивает динамику R(t) до 1 декабря и предсказывает регистрации и R(t) на 2–14 декабря.

В этой ветке ноутбук и PDF содержат подробные пояснения. Ссылки из PDF открывают соответствующие задания в ноутбуке ветки main. Обе версии используют якоря task-1–task-6.

## Открыть и выполнить ноутбук

GitHub показывает сохранённые таблицы и графики. Для показа без интернета можно открыть скачанный ноутбук с outputs в Jupyter или [Demo.pdf](demo/Demo.pdf) в просмотрщике PDF.

Для выполнения ячеек используйте Python 3.12. Установите зависимости в новом окружении из корня клона.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r demo/requirements.txt jupyterlab
jupyter lab practice-2-end2end.ipynb
```

После установки можно отключить сеть и выполнить **Restart Kernel and Run All Cells** с ядром Python из этого окружения. Ноутбук использует CSV из `reproduce/data/` и сохранённые результаты из `demo/results/`.

- `daily.csv` и `diagnostics.csv` скопированы из исходной поставки. Квантили рассчитаны по 4 800 строкам на страну, диагностика учитывает четыре цепи.
- `sample.npz` содержит первые пять сохранённых траекторий регистраций на страну. Для первой итерации сохранены история log R, α, начальная интенсивность, будущие R и условные средние μ. Ячейки прогноза сверяют пересчитанные R и μ с этими значениями. Сводки и графики используют архивные квантили и реализации.
- Ошибки rt-live и повтора недели вычисляются в ноутбуке из прогнозных медиан и отложенных фактов. Сводки по странам, интервалам и горизонту можно сравнить с CSV полного расчёта.

<a id="full-reproduction" name="full-reproduction"></a>

## Полный расчёт

В `reproduce/` лежат скрипты обучения, прогноза и оценки из исходной реализации rt-live и её тесты. Входные CSV и веса задержки включены. Проверенная среда — Linux x86-64, Python 3.12.13, PyMC 6.5.1, PyTensor 3.4.1, ArviZ 1.4.0. Для компиляции PyTensor могут понадобиться C++ и BLAS. После установки зависимостей расчёт выполняется с локальными входами.

```sh
cd reproduce
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
python fit.py
python predict.py
python evaluate.py
python -m unittest -v
```

`fit.py` подгоняет четыре модели по `data/train.csv`. `predict.py` использует цепи и тот же обучающий набор. Отложенный `data/test.csv` читает оценка. В `reproduce/results/` появятся цепи и прогнозы NPZ, `daily.csv`, `diagnostics.csv`, `scores.csv` и `horizon.csv`. Порядок стран и начальные состояния генераторов заданы в скриптах. Для другой платформы сравнивайте диагностики, интервалы и ошибки, поскольку численные различия могут менять траектории NUTS.

## Источники

- Случаи по дате регистрации — [дневной архив ECDC по 14 декабря 2020](https://opendata.ecdc.europa.eu/covid19/casedistribution/csv/). Объёмы тестирования — [исторический срез Our World in Data](https://github.com/owid/covid-19-data/blob/c58678078f563d73f177e53630f67bb36dcaa38e/public/data/testing/covid-testing-all-observations.csv) и [описание рядов](https://ourworldindata.org/coronavirus-testing). Для Франции экспозиция основана на числе обследованных людей, для остальных стран — на числе тестов.
- Модель K. Systrom, T. Vladeck и T. Wiecki из [rt-live, ветка setuppy](https://github.com/twiecki/covid-model/tree/525cfe804a0f03186bd52a456102997dcc0f8486/covid/models) перенесена на PyMC и PyTensor. Агрегированные веса [p_delay.csv](https://github.com/twiecki/covid-model/blob/525cfe804a0f03186bd52a456102997dcc0f8486/data/p_delay.csv) приведены с [уведомлением](reproduce/data/NOTICE-rtlive.txt) и [лицензией Apache 2.0](reproduce/data/Apache-2.0.txt).
- «Фундамент» курса, §§ 7.1, 9.1, 10.1, 12.1, 13.1. Слайды Неверова, лекция 2 (слайды 4, 39–42), лекция 3 v2 (слайды 5–6), лекция 5 v2 (слайды 14–17). В EpiForecast на слайдах используется множитель текущего дня Rₜ и недельный эффект регистрации. В rt-live Rⱼ относится к прошлой когорте, а наблюдения моделируются отрицательным биномиальным законом с экспозицией.
- В `practice-2-assignment.pdf` сохранены страницы исходного `task.pdf` с удалёнными служебными метаданными. `demo/Demo.pdf` совпадает с демонстрацией исходной поставки.

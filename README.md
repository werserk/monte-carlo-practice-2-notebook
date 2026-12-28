# Практика № 2 · rt-live

1. Выполните `uv sync --locked`. Откройте [main.ipynb](main.ipynb) в VS Code с ядром из `.venv` или запустите `uv run jupyter lab main.ipynb`.
2. При первом запуске задайте `USE_CACHE = False` в первой ячейке кода и выполните все ячейки.
3. Для повторного запуска без обучения верните `USE_CACHE = True`. Кеш хранится только локально.

```text
.
├── README.md
├── assignment.pdf
├── main.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── cache.py
│   ├── tables.py
│   └── visualization.py
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── p_delay.csv
│   ├── NOTICE-rtlive.txt
│   └── Apache-2.0.txt
├── results/                    # После обучения
│   ├── posterior/fit.npz
│   └── metrics/diagnostics.csv
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_prediction.py
│   └── test_evaluation.py
├── .gitignore
├── .python-version
├── pyproject.toml
└── uv.lock
```

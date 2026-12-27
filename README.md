# Практика № 2 · rt-live

```text
.
├── README.md
├── assignment.pdf
├── main.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── cache.py
│   └── visualization.py
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── p_delay.csv
│   ├── NOTICE-rtlive.txt
│   └── Apache-2.0.txt
├── results/          # Создаётся локально
│   ├── posterior/
│   ├── predictions/
│   └── metrics/
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_prediction.py
├── .gitignore
├── .python-version
├── pyproject.toml
└── uv.lock
```

Выполните `uv sync` и откройте [main.ipynb](main.ipynb) в VS Code с ядром из `.venv` или через `uv run jupyter lab main.ipynb`.

Выполните все ячейки. `USE_CACHE = True` загружает локальные цепи. Для первого прогона установите `USE_CACHE = False`, чтобы обучить модели и создать `results/`.

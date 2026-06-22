# AGENTS.md

## Commands

```bash
make lint        # ruff check src/ tests/
make test        # pytest tests/ -v
make train       # python -m src.pipeline
```

Run lint before test before committing.

## Architecture

Single-package Python ML pipeline. `src/pipeline.py` loads `data/ventas.csv`, trains a `RandomForestRegressor`, and saves the model to `models/modelo_ingresos.pkl`.

## Gotchas

- **Module execution required**: The pipeline must be run as `python -m src.pipeline`, never as `python src/pipeline.py`. Paths (`DATA_PATH`, `MODEL_PATH`) are resolved relative to `__file__`.
- **Tests depend on real data**: `tests/test_pipeline.py` fixtures call `cargar_datos()` which reads `data/ventas.csv`. Tests will fail if the CSV is missing or its structure changes.
- **Model directory is auto-created**: `guardar_modelo()` creates `models/` automatically; no manual setup needed.

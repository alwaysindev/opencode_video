test:
	pytest tests/ -v

lint:
	ruff check src/ tests/

train:
	python -m src.pipeline

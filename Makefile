# One command for every check: make check
.PHONY: check lint typecheck test env-check

check: lint typecheck test

lint:
	ruff check .
	ruff format --check .
	python scripts/check_code_size.py

typecheck:
	mypy

test:
	pytest --cov --cov-report=term-missing

# Compare variable names in .env, .env.example and the code (names only, never values)
env-check:
	python scripts/check_env.py

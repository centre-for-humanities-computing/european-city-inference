.PHONY: install jupyterlab pre-commit pre-commit-update lint tests run-all-notebooks

install:
	uv sync --locked

jupyterlab:
	uv run ipython kernel install --user --env VIRTUAL_ENV "$(CURDIR)/.venv" --name=european_cities
	uv run jupyter lab --port 4444

pre-commit:
	uv run pre-commit install
	uv run pre-commit run --all-files

pre-commit-update:
	uv run pre-commit autoupdate

lint:
	uv run ruff format .
	uv run ruff check . --fix

tests:
	uv run pytest tests

run-all-notebooks:
	uv run jupyter nbconvert notebooks/*.ipynb --to notebook --execute --output-dir=results/notebooks --ExecutePreprocessor.timeout=600

.PHONY: check

check:
	uv run --locked ruff format --check .
	uv run --locked ruff check .
	uv run --locked mypy src/ --ignore-missing-imports --warn-unused-ignores
	uv run --locked pytest tests

# `docs/` exists as a directory, so the target must be phony.
.PHONY: docs
docs:
	@echo "--- 📖 Building documentation ---"
	uv run jupyter nbconvert --to markdown notebooks/tutorial_*.ipynb --output-dir docs/tutorials
	uv run zensical build --clean

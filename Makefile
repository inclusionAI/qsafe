.PHONY: build check check-fast commit format quality style

PYTHON ?= python3
RUFF ?= ruff
CHECK_PATHS := lingbotvla deploy scripts tasks setup.py

build:
	$(PYTHON) setup.py sdist bdist_wheel

check-fast:
	git diff --check
	$(PYTHON) -m compileall -q $(CHECK_PATHS) $(wildcard submit_*.py)
	@for script in $(wildcard *.sh scripts/*.sh tools/*.sh); do bash -n "$$script" || exit 1; done

check: check-fast

quality:
	@if command -v $(RUFF) >/dev/null 2>&1; then \
		$(RUFF) check $(CHECK_PATHS) && $(RUFF) format --check $(CHECK_PATHS); \
	else \
		echo "ruff is not installed; refusing to install it automatically" >&2; \
		exit 1; \
	fi

format:
	@if command -v $(RUFF) >/dev/null 2>&1; then \
		$(RUFF) check $(CHECK_PATHS) --fix && $(RUFF) format $(CHECK_PATHS); \
	else \
		echo "ruff is not installed; refusing to install it automatically" >&2; \
		exit 1; \
	fi

style: format

commit:
	pre-commit install
	pre-commit run --all-files

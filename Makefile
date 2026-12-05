PYTHON ?= python3

.PHONY: check ci-docker

check:
	$(PYTHON) -m black --check --line-length 79 notebooks/benchmark.py tests
	$(PYTHON) -m isort --check-only --profile black notebooks/benchmark.py tests
	$(PYTHON) -m flake8 notebooks/benchmark.py tests
	$(PYTHON) -m unittest discover -s tests -v

ci-docker:
	docker run --rm -v "$(CURDIR):/repo:ro" -w /repo python:3.13 \
		sh -ec 'pip install -q -r requirements.txt black isort flake8 && make check'

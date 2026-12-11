PYTHON ?= python3

.PHONY: figure paper-results verify-results test
figure:
	$(PYTHON) scripts/reproduce_paper_results.py --main-only

paper-results:
	$(PYTHON) scripts/reproduce_paper_results.py

verify-results:
	$(PYTHON) scripts/reproduce_paper_results.py --verify-only

test:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -m pytest -q

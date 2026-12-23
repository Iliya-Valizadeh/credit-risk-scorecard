# One command for each step. CI runs the same targets.
# Every target runs inside the uv environment, so no global installs are needed.

PKG := credit_risk_scorecard
RUN := uv run
# docs/archive holds the old requirements files, kept as a historical record and
# never rewritten. It is left out of the checks below, which are about the docs
# this repo maintains going forward.
DOCS := README.md CLAIMS.md CHANGELOG.md $(wildcard MODEL_CARD.md DATASHEET.md) \
	docs/eval_plan.md docs/whats_weak.md docs/model_card.md docs/glossary.md docs/ml_test_score.md \
	docs/results_in_full.md docs/tutorial.md docs/reference.md docs/explanation.md docs/how-to docs/decisions \
	docs/risk_assessment.md docs/model_policy.md

.PHONY: setup lint test eval eval-extra eval-history eval-v2 score-v2 feature-search score-full pack eval-torch demo check-docs all

setup:
	uv sync

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) mypy

test:
	$(RUN) pytest

DATA := data/application_train.csv

# The real evaluation needs the Kaggle data (ADR 0001, decision 5). Every script here
# writes a committed file under reports/: model, then gender_check, then logreg_check.
eval:
	@if [ ! -f "$(DATA)" ]; then \
		echo "Missing $(DATA). See data/README.md for how to download it."; \
		exit 1; \
	fi
	$(RUN) python -m $(PKG).model
	$(RUN) python -m $(PKG).gender_check
	$(RUN) python -m $(PKG).logreg_check

# Two more checks on the same data, kept apart from `eval` because together they take
# about 25 minutes: the model with and without class weighting, and the results on five
# random splits. Each writes its own report under reports/.
eval-extra:
	@if [ ! -f "$(DATA)" ]; then \
		echo "Missing $(DATA). See data/README.md for how to download it."; \
		exit 1; \
	fi
	$(RUN) python -m $(PKG).weighting_check
	$(RUN) python -m $(PKG).split_check

# The history-feature ablation: base, each history table alone, and all three. Needs
# bureau.csv, previous_application.csv and installments_payments.csv in data/. Takes
# about 3 hours: the tuning search on the train part (history_tuning.py), then the
# ablation (history_check.py). It writes reports/history_tuning.json, history_check.json
# and history_check.md.
eval-history:
	@if [ ! -f "data/installments_payments.csv" ]; then \
		echo "Missing the history tables. See data/README.md for how to download them."; \
		exit 1; \
	fi
	$(RUN) python -m $(PKG).history_tuning
	$(RUN) python -m $(PKG).history_check

# Version 2, in the order that keeps the test part clean. The first command chooses the
# model by cross-validation on the train part and writes reports/v2_protocol.json. Commit
# that file before running the second command, which scores the test part once and
# refuses to run if the protocol is missing or reports/v2_final.json already exists.
# Needs the features built by features_v2.py in data/features/. Takes about 2 hours.
eval-v2:
	$(RUN) python -m $(PKG).tune_v2
	@echo "Commit reports/v2_protocol.json now, then run: make score-v2"

score-v2:
	$(RUN) python -m $(PKG).final_v2

# Rates every group of columns with the quick check, about 5 minutes. Needs data/features/.
feature-search:
	$(RUN) python -m $(PKG).feature_search

# The full-history model. Follow cloud/README.md first. Scores the test part once.
score-full:
	$(RUN) python -m $(PKG).full_history score

# The Excel workbook and slides from the saved control tests. Needs no data.
pack:
	$(RUN) python -m $(PKG).control_pack

eval-torch:
	@if [ ! -f "$(DATA)" ]; then \
		echo "Missing $(DATA). See data/README.md for how to download it."; \
		exit 1; \
	fi
	$(RUN) python -m $(PKG).torch_check

demo:
	$(RUN) python -m $(PKG).demo

check-docs:
	$(RUN) python tools/writing_style_check.py $(DOCS)
	$(RUN) python tools/claims_check.py $(DOCS)
	$(RUN) python tools/readability_check.py --glossary docs/glossary.md $(DOCS)
	$(RUN) python tools/links_check.py $(DOCS)
	$(RUN) python tools/readme_sections.py check README.md
	$(RUN) python tools/readme_sections.py repo-map README.md --check

all: setup lint test eval demo check-docs

# Recipe tooling. See CONTRIBUTING.md.
#
#   make validate                 check .docs/index.toml
#   make lint                     lint every notebook (report only)
#   make lint-changed             lint notebooks whose file changed since BASE (strict, like CI)
#   make preview NB=path.ipynb    render one notebook as a docs page and compile it
#   make test                     run the tooling tests
#
# PYTHON defaults to python3 (3.11 or newer). PREVIEW_DIR is where `make preview` writes.
# Set DOCS_DIR to a weaviate/docs checkout to also sync the previewed page into it.

PYTHON ?= python3
BASE ?= origin/main
PREVIEW_DIR ?= .docs/.preview
SCRIPTS := .docs/scripts

.PHONY: validate lint lint-changed preview test node-deps

validate:
	$(PYTHON) $(SCRIPTS)/validate_index.py

lint:
	$(PYTHON) $(SCRIPTS)/lint_notebooks.py --report-only

lint-changed:
	$(PYTHON) $(SCRIPTS)/lint_notebooks.py --changed-from $(BASE)

node-deps: .docs/node_modules/.package-lock.json

.docs/node_modules/.package-lock.json: .docs/package.json .docs/package-lock.json
	npm ci --prefix .docs --no-audit --no-fund

preview: node-deps
ifndef NB
	$(error usage: make preview NB=path/to/notebook.ipynb)
endif
	$(PYTHON) $(SCRIPTS)/validate_index.py
	$(PYTHON) $(SCRIPTS)/lint_notebooks.py "$(NB)" --report-only
	$(PYTHON) $(SCRIPTS)/generate_markdown.py --out $(PREVIEW_DIR) --notebook "$(NB)" --list $(PREVIEW_DIR)/last-preview.txt
	node $(SCRIPTS)/check_mdx.mjs $$(cat $(PREVIEW_DIR)/last-preview.txt)
ifdef DOCS_DIR
	$(PYTHON) $(SCRIPTS)/sync_docs.py --docs-dir "$(DOCS_DIR)" --only "$(NB)"
endif
	@echo "Preview written under $(abspath $(PREVIEW_DIR))/docs"

test:
	$(PYTHON) -m pytest -q .docs/tests

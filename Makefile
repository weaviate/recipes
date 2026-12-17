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
	@# Clear only the recipe pages and images of the last preview, never a docs checkout.
	@[ -n "$(PREVIEW_DIR)" ] || { echo "PREVIEW_DIR is empty" >&2; exit 1; }
	@[ ! -e "$(PREVIEW_DIR)/docusaurus.config.js" ] || { echo "PREVIEW_DIR is a docs checkout. Use DOCS_DIR to sync into one." >&2; exit 1; }
	@for d in "$(PREVIEW_DIR)"/docs/*/recipes "$(PREVIEW_DIR)/static/img/recipes"; do [ ! -d "$$d" ] || find "$$d" -delete; done
	$(PYTHON) $(SCRIPTS)/generate_markdown.py --out "$(PREVIEW_DIR)" --notebook "$(NB)"
	node $(SCRIPTS)/check_mdx.mjs "$(PREVIEW_DIR)/docs"
ifdef DOCS_DIR
	$(PYTHON) $(SCRIPTS)/sync_docs.py --docs-dir "$(DOCS_DIR)" --only "$(NB)"
endif
	@echo "Preview written under $$(cd "$(PREVIEW_DIR)" && pwd)/docs"

test:
	$(PYTHON) -m pytest -q .docs/tests

# Recipe tooling. See CONTRIBUTING.md.
#
#   make validate                 check .docs/index.toml
#   make lint                     lint every notebook (report only)
#   make lint-changed             lint notebooks affected since BASE (strict, like CI)
#   make preview NB=path.ipynb    render one notebook as a docs page and compile it
#   make test                     run the tooling tests
#
# PYTHON defaults to python3 (3.11 or newer). `make preview` writes to .docs/.preview.

PYTHON ?= python3
BASE ?= origin/main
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
	@test -n "$(NB)" || { echo "usage: make preview NB=path/to/notebook.ipynb" >&2; exit 1; }
	$(PYTHON) $(SCRIPTS)/lint_notebooks.py "$(NB)" --report-only
	@[ ! -d .docs/.preview ] || find .docs/.preview -delete
	$(PYTHON) $(SCRIPTS)/generate_markdown.py --out .docs/.preview --notebook "$(NB)"
	node $(SCRIPTS)/check_mdx.mjs .docs/.preview/docs

test:
	$(PYTHON) -m pytest -q .docs/tests

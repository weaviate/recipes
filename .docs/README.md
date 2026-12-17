# Recipe tooling

The scripts in this folder turn recipe notebooks into Weaviate docs pages and check them. Contributors use them through the `Makefile` at the repo root. The rules they enforce are in [CONTRIBUTING.md](../CONTRIBUTING.md).

Generated pages are never committed to this repo. The sync workflow writes them into `weaviate/docs` through one pull request.

## Files

| File | What it does |
|---|---|
| `index.toml` | One `[[recipe]]` entry per recipe the docs use: docs status, page fields, verification mode, keys, owner |
| `scripts/recipes_index.py` | Shared schema, git, path and notebook helpers used by every script |
| `scripts/validate_index.py` | Checks `index.toml` against the schema |
| `scripts/lint_notebooks.py` | Banned APIs, secrets in code and outputs, the CI budget, install pins and Python left in markdown cells. `--report-only`, `--changed-from REF` (affected notebooks), `--pages` |
| `scripts/notebook_converter.py` | Converts one notebook to MDX: frontmatter, generated marker, `RecipeHeader`, MDX-safe escaping, images, pinned links |
| `scripts/generate_markdown.py` | Renders one notebook into a scratch folder in the docs layout, for `make preview` |
| `scripts/sync_docs.py` | Writes the pages, images, `src/data/recipes.json` and redirects into a docs checkout |
| `scripts/check_mdx.mjs` | Compiles pages with MDX 3 and the docs remark plugins, and checks that referenced images exist |
| `scripts/ci_plan.py` | Lists the `verify = "ci"` notebooks CI runs, with their compose file and keys |
| `scripts/run_notebook.py` | Executes one notebook with papermill in CI and writes its tested-with result. `--redact DIR` removes secrets from the executed copy |
| `tests/` | pytest tests for the validator, linter, converter and sync |
| `package.json` | Pinned Node packages for `check_mdx.mjs` |

## Commands

```bash
pip install -r .docs/requirements.txt
make validate
make lint                                   # report for every notebook
make lint-changed BASE=origin/main          # strict, on notebooks affected since BASE
make preview NB=path/to/notebook.ipynb      # render one page and compile it
make test
```

A notebook is affected when its file changed, or its index entry is new or changed its `docs` or `verify` value. CI lints affected notebooks strictly and runs the affected `verify = "ci"` ones.

To sync every page into a local docs checkout:

```bash
python3 .docs/scripts/sync_docs.py --docs-dir <path to your weaviate/docs checkout>
```

## What the sync owns in the docs repo

- Pages under `docs/<section>/recipes/` that start with the marker `{/* Generated from weaviate/recipes@<sha> <notebook>. Do not edit here: edit the notebook. */}`
- Everything under `static/img/recipes/`, one folder per page: `static/img/recipes/<section>/<slug>/`
- `src/data/recipes.json` (the catalogue the docs components read)
- The rules it writes in `src/data/recipes-redirects.json`

Each run deletes the generated pages and images and writes them fresh, so unchanged notebooks give unchanged files. Each page is pinned to the last commit that changed its notebook: the marker, `github_url`, `colab_url` and `source_sha` all use that full sha, so a page only changes when its notebook does.

Hand-written pages, without the marker, are never touched. If a hand-written file sits where a generated page goes (`<slug>.md` or `<slug>.mdx`), the sync stops before it changes anything and lists the file. Remove or move it, then sync again.

When a page goes away, the sync deletes it and its images and adds the redirect `{from, to, notebook, sha}`. Its `to` is the notebook's current page if it has one (a new slug), else the notebook on GitHub: on `main` while the file exists, else at the commit the page was pinned to. Each sync recomputes `to` for these rules and drops a rule whose `from` is a page again. Rules with only `from` and `to` are kept as they are.

`tested` in `recipes.json` comes from `--tested-json`: the weekly CI run for `verify = "ci"` pages, or a release hand-check for `verify = "manual"` pages. Each value is `{weaviate, client, date}`. Without a new value, a page keeps its old one only while its notebook commit is the same. The sync workflow starts from the `recipes.json` of the open sync PR, so values that are not merged yet are kept.

## How the converter renders a notebook

- Frontmatter from `index.toml`: `title`, `description`, `sidebar_label`, `displayed_sidebar`, `custom_edit_url`, `keywords`.
- The generated marker, then `import RecipeHeader` and `<RecipeHeader slug=... section=... />`. The docs component renders the title area, buttons and tested-with banner.
- The Colab badge and the first H1 are removed.
- Markdown cells: known HTML tags are kept as JSX (void tags self-closed, `style` and `class` converted), unbalanced or unknown tags and stray `<`, `{`, `}` and `$` are escaped (so `$` math shows as text), HTML comments are dropped, and lines starting with `import` or `export` are escaped. Colab table-of-contents links (`#scrollTo=...`) keep their text and lose the link.
- Code cells become `python` blocks. Outputs become `text` blocks titled Output, with ANSI codes removed and long outputs cut at 200 lines. Standard error and widget outputs are dropped.
- Images: figures referenced by relative path or by a `github.com/weaviate/recipes` URL are copied to `static/img/recipes/<section>/<slug>/`. A path that leaves the repo is dropped with a warning. Base64 output images and cell attachments are written out as files.
- Links into this repo are pinned to the notebook's last commit.

The converter uses only the Python standard library and gives byte-identical output for the same notebook, entry and commit.

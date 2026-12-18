# Contributing a recipe

A recipe is one Jupyter notebook that solves one task with Weaviate, end to end. The notebook is the only source. Some recipes are also published as pages in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes). Those pages are generated from the notebook by CI, so you never edit Markdown by hand in either repository.

This guide is the recipe contract. CI checks the rules marked (CI).

## Ship a recipe in one PR

Before you start: the tooling needs Python 3.11 or newer, Node.js 22 and `make`. The notebooks themselves run on Python 3.10 or newer, except those that pin `weaviate-client` 4.25.0 or later, which needs Python 3.11. CI runs them on Python 3.12. Install the tooling with `pip install -r .docs/requirements.txt`. `make preview` installs its Node packages into `.docs/node_modules` on first use.

1. Copy [`templates/recipe-template.ipynb`](./templates/recipe-template.ipynb) into the folder that fits the recipe, for example `weaviate-features/<feature>/`.
2. Write the recipe. Run it top to bottom against Weaviate and keep the outputs.
3. If the docs should use it, add an entry for it in [`.docs/index.toml`](./.docs/index.toml). A recipe without an entry lives in this repo only.
4. Check it locally:

   ```bash
   make validate       # the index entries
   make lint-changed   # the strict lint CI runs on the notebooks this branch changes or promotes
   make lint           # the lint report for every notebook
   make preview        # render every docs page and compile it
   ```

   `make lint-changed` compares with `origin/main`. Set `BASE` to compare with another branch, for example `make lint-changed BASE=upstream/main`.

   `make preview` writes every docs page to `.docs/.preview/` and compiles it with the same MDX toolchain as the docs. A notebook needs a `docs = "page"` entry in the index before it can be previewed.
5. Open the PR. CI validates the index, lints the notebooks you changed or promoted, renders every docs page, compiles it, and runs your notebook if it has `verify = "ci"`. The rendered pages are attached to the run as the `recipe-pages` artifact.

After the merge, a workflow opens or updates one pull request in `weaviate/docs` on the branch `recipes-sync`. A docs maintainer merges it by hand.

## Scope and shape

- One recipe solves one task. Title it by the outcome, for example "Answer questions about PDFs with ColPali multi-vectors", not "ColPali demo".
- The first cell says what you will build, how long it takes, what you need (accounts, keys, hardware) and links the docs pages it relies on.
- It runs top to bottom in under 10 minutes on a laptop or free Colab, with no manual steps between cells. CI runs `ci` recipes this way.
- It ends with a cleanup cell that deletes what it created and closes the client.

## Code

- Use the standard connection cell from the template: local Docker or Weaviate Cloud, chosen by environment variables. Use Embedded Weaviate only when the recipe is about Embedded.
- A `ci` recipe's connection cell prints the line from the template, whatever it connects to. CI reads the Weaviate version for the "tested with" banner from it, and the run fails without it. (CI)

  ```python
  print(f"Connected: {client.is_ready()}, Weaviate {client.get_meta()['version']}")
  ```
- Read every key from environment variables or Colab secrets. No key or token in any cell or in outputs. (CI)
- Write a placeholder as `<your-api-key>` or as the env var name (`OPENAI_API_KEY`). A provider-shaped placeholder such as `sk-xxxx...` fails the secret check. (CI)
- Use current APIs only. These are banned: `weaviate.Client(`, `connect_to_wcs`, `Configure.Vectorizer`, the v3 query builders (`client.query.get`, `.with_near_text` and friends) and retired model names such as `gpt-3.5`, `text-davinci`, `claude-2` and `claude-3-`. (CI: an error for docs pages, reported for other notebooks)
- Pin dependencies in the install cell with a lower and an upper bound, for example `weaviate-client>=4.18,<5`. (CI: a warning for the `weaviate-client` install in docs pages)
- Make it re-runnable: delete the collection if it exists before you create it.
- Use small, public datasets with a stated license, loaded from Hugging Face or from `datasets/` in this repo.

## Keys and CI

A recipe with `verify = "ci"` runs in CI on every PR that changes its notebook, a file under its folder (subfolders count), its index entry, its compose file or the notebook runner, and every week. A PR from a fork does not run recipes that need keys, because GitHub does not pass secrets to it. CI can only give it these keys, and only the ones its entry lists in `keys`:

`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `COHERE_API_KEY`, `JINAAI_API_KEY`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`

A `ci` recipe reads its keys under these names. CI sets no other names, such as `WCD_URL` or `CO_API_KEY`.

To run in CI, a recipe must also stay inside this budget. (CI)

- No third-party embedding calls. Get vectors from a local model module (for example `text2vec-transformers` or `text2vec-ollama`), from a precomputed-vector dataset, or from Weaviate Embeddings (`text2vec-weaviate` on Weaviate Cloud), which is allowed.
- At most 5 generative calls, each with a small `max_tokens`. The lint counts generative call sites in the code, so a call inside a loop counts once: keep loops over generative calls out of `ci` recipes. A `.generate.` query with `single_prompt` makes one generative call per result, so it needs a literal `limit` of 5 or less.

Recipes that need other keys, call a third-party embedding provider or make more than 5 generative calls use `verify = "manual"`. CI does not run them. Their author runs them and keeps the outputs current.

Before it runs a `ci` recipe, CI starts Weaviate 1.41.3 with the compose file in the recipe's own folder, or with the shared `weaviate-features/_docker/docker-compose-apis.yml` if the folder has none.

## Metadata: `.docs/index.toml`

The index lists only the recipes the docs use. A notebook without an entry is not in the docs. `make validate` fails when an entry points at a missing file, so update the entry in the same PR when you move or rename a notebook. (CI)

| Field | Required | Values |
|---|---|---|
| `notebook` | always | Normalized path from the repo root, without `./` or `..` |
| `title` | always | Outcome-first title |
| `docs` | always | `page` or `link-ready` |
| `description` | pages | One sentence |
| `section` | pages | `weaviate` or `query-agent` |
| `slug` | pages | The page URL: lowercase letters, digits, `_` and `-`, starting with a letter or digit. Not `index`. Unique per section. Keep it stable |
| `group` | pages | `search`, `rag`, `agents`, `ingest`, `operate` or `evaluate` |
| `tags` | no | List of strings |
| `verify` | no | `ci` (pages only) or `manual` (the default) |
| `keys` | no | Environment variables the notebook reads. For `ci`, only the CI keys above |
| `colab` | no | `true` (the default) or `false`. Set `false` when the notebook needs a local stack that Colab cannot provide, such as the Docker Compose file in its folder. The docs page then shows no Open in Colab button |

The `docs` value decides what the docs show:

- `page`: the recipe is a page in the docs, generated from the notebook. Pages need `description`, `section`, `slug` and `group`.
- `link-ready`: the recipe is good enough to link from the docs later. Nothing renders yet.

To put a recipe in the docs, add an entry with `docs = "page"` and the page fields. To take it out, delete its entry. The sync deletes the page and redirects its URL to the notebook on GitHub. Changing a `slug` redirects the old URL to the new page. The Query Agent get-started page is listed by id in the docs sidebar, so changing its slug also needs a matching edit to `sidebars.js` in `weaviate/docs`.

## Rendering

- Commit the outputs of a full run. CI does not keep the outputs of its own runs, so the page shows the outputs you commit.
- Keep images in a `figures/` folder next to the notebook and reference them by relative path. The sync copies them into the docs. Plots in outputs are copied too.
- Never edit generated Markdown. If a notebook renders badly, fix the notebook or the converter in `.docs/scripts/`.
- Docs pages use the docs style: sentence-case headings, short paragraphs, bold key terms and links on first mention.
- `$` in markdown cells is shown as a literal dollar sign. LaTeX math is not rendered, so write formulas as text or as an image.
- The docs page adds the title, the Colab and GitHub buttons and the "tested with" banner. Do not add a Colab badge for the docs. The converter removes the badge and the first H1.

## Review

- A maintainer reviews the PR and merges it once CI is green.
- Weaviate staff review community recipes within two weeks, or close them with a reason.

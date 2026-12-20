# Contributing a recipe

A recipe is one Jupyter notebook that solves one task with Weaviate, end to end. The notebook is the only source. Some recipes are also published as pages in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes). Those pages are generated from the notebook by CI, so you never edit Markdown by hand in either repository.

This guide is the recipe contract. CI checks the rules marked (CI). When CI checks only part of a rule, the mark names that part.

## Ship a recipe in one PR

Before you start: the tooling needs Python 3.11 or later, Node.js 22 and `make`. The notebooks run on Python 3.10 or later, and a notebook that installs `weaviate-client` 4.25.0 or later needs Python 3.11 or later. CI runs them on Python 3.12. Install the tooling with `pip install -r .docs/requirements.txt`. `make preview` installs its Node packages into `.docs/node_modules` on first use.

1. Copy [`templates/recipe-template.ipynb`](./templates/recipe-template.ipynb) into the folder that fits the recipe, for example `weaviate-features/<feature>/`.
2. Write the recipe. Run it top to bottom against Weaviate and keep the outputs.
3. If the docs should use it, add an entry for it in [`.docs/index.toml`](./.docs/index.toml). A recipe without an entry lives in this repo only.
4. Check it locally:

   ```bash
   make validate       # the index entries
   make lint-changed   # the strict lint CI runs on the notebooks this branch changes or whose entry it changes
   make lint           # the lint report for every notebook
   make preview        # render every docs page and compile it
   ```

   `make lint-changed` compares with `origin/main`. Set `BASE` to compare with another branch, for example `make lint-changed BASE=upstream/main`.

   `make preview` writes every docs page to `.docs/.preview/` and compiles it with the same MDX toolchain as the docs. A notebook needs a `docs = "page"` entry in the index before it can be previewed.
5. Open the PR. CI validates the index, lints the notebooks you changed or whose index entry you changed (every docs page when you change the lint, the converter or `recipes_index.py`), renders every docs page, compiles it, and runs your notebook if it has `verify = "ci"` and no `keys`. The rendered pages are attached to the run as the `recipe-pages` artifact.

After the merge, a workflow opens or updates one pull request in `weaviate/docs` on the branch `recipes-sync`. A docs maintainer merges it by hand.

## Scope and shape

- One recipe solves one task and teaches one concept.
- It runs top to bottom in under 10 minutes on a laptop or free Colab, with no manual steps between cells. CI runs `ci` recipes this way.
- It ends with a cleanup cell that deletes what it created and closes the client.

### Shape of a docs recipe

Every `docs = "page"` recipe has these parts, in this order. The template shows each one. The lint checks the parts marked (CI) for docs pages only. Other notebooks are not held to them.

1. **Title.** The first cell starts with one H1, and it is the only H1 in the notebook. It equals the `title` in the index entry. Write a verb-first outcome that names the feature people search for, in 45 characters or fewer, for example "Control access with RBAC roles and users". A Colab badge above it is allowed. (CI: the H1 and its match with the index. Over 45 characters is a warning)
2. **Intro.** Directly under the H1, with no heading: 2 to 4 sentences. The first sentence names the feature and Weaviate, says what the feature does and the problem it solves, and makes sense on its own. Then say what you build and when to use the feature over the alternative. Link the concept page on first mention.
3. **Docs link.** Under the intro, in the first cell, this line on its own, with the page URL from the index entry (`https://docs.weaviate.io/<section>/recipes/<slug>`). It points GitHub and Colab readers at the docs page. The converter drops it from the page. (CI)

   ```markdown
   Read this recipe in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes/rbac).
   ```
4. **`## Prerequisites`.** A list where each bullet is a bold lead and then a sentence, for example `- **The latest Weaviate version**, running in Docker with Docker Compose. The compose file next to this notebook starts Weaviate 1.41.3.` Keep this order: Weaviate and how it runs (Docker, Weaviate Cloud or Embedded), Python and the client version, the API keys and what the calls cost, where it runs (a local machine, Colab or both), and the run time when you measured it. A notebook that installs `weaviate-client` 4.25.0 or later needs Python 3.11 or later. The Weaviate bullet always says to use the latest Weaviate version and never states a minimum Weaviate version. Write "or later" for Python and client versions, as in "Python 3.10 or later". Setup commands such as `docker compose up` or a model pull go under `Set up`. (CI: the heading)
5. **`## Set up`.** Install, then connect: the connect cell belongs here. A recipe that must connect later says why in one sentence. (CI: the heading)
6. **`## Prepare the data`**, when the recipe has a data step. Say what the dataset is, its size and why it fits.
7. **Task sections.** 2 to 6 H2s that start with a verb and are not numbered: "Create the collection", not "1. Create the collection" or "Step 1: Create the collection". Use H3s under them where it helps, and never skip a level. (CI: no numbered H2 and no skipped level)
8. **`## Results and when to use it`**, only when the recipe measures something. Give the numbers from your run and a rule for when to use the feature.
9. **`## Clean up`.** Delete what the recipe created and close the client. (CI: the heading, second to last)
10. **`## Next steps`.** The last H2. 3 to 5 bullets in the form `- [Page title](https://docs.weaviate.io/...): what it gives you.`, with absolute URLs: the matching how-to page, the concept or reference page, and 1 or 2 related recipes. (CI: links to at least 3 different docs pages)

Write the H2s exactly as above, in sentence case: `Set up`, not `Setup`. (CI: `Prerequisites`, `Set up`, `Clean up` and `Next steps`, each once)

### Text and code cells

- The markdown right before a code cell ends with 1 to 3 sentences on what the cell does and why. Longer concept explanation goes in its own paragraph before that. Do not restate the code. This includes the install and connect cells. (CI: the markdown cell has visible text, not only headings, images, comments or rules)
- After an output that carries the point, add one sentence that says what it shows.
- Keep each step's output in one block. The `print` calls of a cell run into one output box on the page, but each `display` call or rich output starts a new box. Standard error is not shown.
- Keep each output box to 40 lines or fewer. No install or progress logs. (CI: 40 lines per box)
- Write in the second person and the imperative.
- Use sentence-case headings. (CI: an H2 or H3 in Title Case is a warning)
- Define and link each term on first use.
- Use US English spelling.
- Use bold only for key terms on first mention, never for emphasis.
- No blockquote callouts such as `> **Note:**`. Write a normal sentence.
- Remove leftover code comments that do not help the reader.
- No byline, no author line, no difficulty level and no emoji. (CI: a byline or emoji is a warning)
- The index `description` is 140 to 160 characters, unique, outcome first, and names the feature. (CI: the length is a warning)

## Code

- Start from the template's connection cell, which connects to local Docker or Weaviate Cloud, chosen by environment variables. A recipe may use Embedded Weaviate instead.
- A new docs recipe reads its Weaviate Cloud URL and key from `WEAVIATE_URL` and `WEAVIATE_API_KEY`.
- A `ci` recipe's connection cell prints the line from the template, whatever it connects to. CI reads the Weaviate version for the "tested with" banner from it, and the run fails without it. (CI)

  ```python
  print(f"Connected: {client.is_ready()}, Weaviate {client.get_meta()['version']}")
  ```
- Read every key from environment variables or Colab secrets. No key or token in any cell or in outputs. (CI)
- Write a placeholder as `<your-api-key>` or as the env var name (`OPENAI_API_KEY`). A provider-shaped placeholder such as `sk-xxxx...` fails the secret check. (CI)
- Use current APIs only. These are banned: `weaviate.Client(`, `connect_to_wcs`, `Configure.Vectorizer`, the v3 query builders (`client.query.get`, `.with_near_text` and friends) and retired model names such as `gpt-3.5`, `text-davinci`, `claude-2` and `claude-3-`. (CI: an error for docs pages, reported for other notebooks)
- Pin dependencies in the install cell with a lower and an upper bound, for example `weaviate-client>=4.18,<5`. A `ci` recipe with `keys` pins exact versions instead (see [Keys and CI](#keys-and-ci)). (CI: a warning for the `weaviate-client` install in docs pages)
- Make it re-runnable: delete the collection if it exists before you create it.
- Use small, public datasets with a stated license, loaded from Hugging Face or from `datasets/` in this repo.

## Keys and CI

A recipe with `verify = "ci"` and no `keys` runs in CI on every PR that changes its notebook, a file under its folder (subfolders count), its index entry, its compose file or the notebook runner, and every week. A `ci` recipe with `keys` never runs on a PR, from a fork or not, because pull requests get no API keys. It runs on `main` only, every week and on manual runs, and the PR shows a notice that it was skipped. Run it locally before you open the PR. CI can only give it these keys, and only the ones its entry lists in `keys`:

`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `COHERE_API_KEY`, `JINAAI_API_KEY`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`

A `ci` recipe reads its keys under these names. CI sets no other names, such as `WCD_URL` or `CO_API_KEY`.

Giving a recipe only the keys its entry lists limits accidental exposure. It does not isolate the keys from hostile code: any code in that CI job can read every key the job receives, so review a keyed recipe as code that runs with the keys.

A `ci` recipe with `keys` pins every package it installs to one exact version, for example `%pip install -q "weaviate-client==4.18.3" openai==1.99.0`, and installs only from the default index (PyPI). A range, a bare name, a URL or a `-r` file is a lint error for it, because CI hands it API keys. So are `--index-url`, `--extra-index-url`, `-i`, `--find-links`, `-f` or `--trusted-host`, conda or mamba installs, and installs through `subprocess` or `os.system`. Exact pins reduce the dependency risk, but they do not remove it: dependencies of dependencies are not pinned. (CI)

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
| `title` | always | Verb-first outcome that names the feature, 45 characters or fewer. For pages it equals the notebook's H1 |
| `docs` | always | `page` or `link-ready` |
| `description` | pages | 140 to 160 characters, outcome first, that names the feature |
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
- The docs page adds the title, the Colab and GitHub buttons, the "tested with" banner and the date of the notebook's last commit. The converter removes the Colab badge, the first H1 and the "Read this recipe in the Weaviate docs" line.

## Review

- A maintainer reviews the PR and merges it once CI is green.
- Weaviate staff review community recipes within two weeks, or close them with a reason.

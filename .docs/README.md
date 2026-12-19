# Recipe tooling

The scripts in this folder turn recipe notebooks into Weaviate docs pages and check them. Contributors use them through the `Makefile` at the repo root, and the rules they enforce are in [CONTRIBUTING.md](../CONTRIBUTING.md). Each script's docstring lists its options.

Generated pages are never committed to this repo. The sync workflow writes them into `weaviate/docs` through one pull request.

To sync every page into a local docs checkout:

```bash
python3 .docs/scripts/sync_docs.py --docs-dir <path to your weaviate/docs checkout>
```

## What the sync owns in the docs repo

- Pages under `docs/<section>/recipes/` that start with the marker `{/* Generated from weaviate/recipes@<sha> <notebook>. Do not edit here: edit the notebook. */}`
- Everything under `static/img/recipes/`
- `src/data/recipes.json`, the catalogue the docs components read
- Redirect rules it appends to the end of `netlify.toml`

Each run deletes the generated pages and images and writes them fresh. A page's marker and its links into this repo are pinned to the last commit that changed its notebook. A page changes when its notebook, its index entry, the converter or the images it copies change. Pages without the marker are never touched. If a hand-written file sits where a generated page goes, the sync stops before it changes anything.

When a page goes away, the sync appends a 301 rule for its URL to `netlify.toml`. The target is the notebook's new page if it has one, else the notebook on GitHub at the commit in the page's marker, so the link works after the notebook is deleted. A URL that already has a rule is skipped. The sync never edits or removes a rule. Rules are not forced, so a page that comes back is served instead of its rule. To change a target, edit the rule in the docs repo.

`updated` in `recipes.json` is the committer date in UTC (`YYYY-MM-DD`) of the last commit that changed the notebook, the same commit that pins the page's links. After a merge commit, that is the date of the commit on the branch, not of the merge.

`colab` in `recipes.json` is the entry's `colab` value from `index.toml`, `true` unless the entry sets `false`. The docs hide the Open in Colab button of a page whose value is `false`.

`tested` in `recipes.json` is `{weaviate, client, date}` from `--tested-json`. The sync workflow builds that file on its weekly or manual run: it runs every `verify = "ci"` page and passes the results of the ones that passed, unless `main` moved during the run. No workflow produces a value for `verify = "manual"` pages. Without a new value, a page keeps its old one only while its notebook commit is the same. The sync workflow starts from the `recipes.json` of the open sync PR, so values that are not merged yet are kept.

## How the converter renders a notebook

- Frontmatter from `index.toml`, the generated marker, then `<RecipeHeader>`, which renders the title area, buttons and tested-with banner. The Colab badge, the first H1 and the "Read this recipe in the Weaviate docs" line are removed.
- Markdown cells: known HTML tags become JSX when they pair up the way MDX accepts. If one tag of a pair is alone on its line, the other must be too. A pair that spans paragraphs, list items or code blocks needs each tag alone on its line. Other tags and stray `<`, `{`, `}` and `$` are escaped, so `$` math shows as text. HTML comments are dropped, except inside code or around a code block. Lines starting with `import` or `export` are escaped. Colab `#scrollTo=` links keep only their text.
- Code cells become `python` blocks. Outputs become `text` blocks titled Output, without ANSI codes and cut at 200 lines. The stdout chunks of a cell run into one block until another output comes. Standard error and widget outputs are dropped. The lint counts output lines with the same grouping (`output_blocks` in `notebook_converter.py`).
- Images referenced by relative path or by a `github.com/weaviate/recipes` URL, base64 output images and cell attachments are written to `static/img/recipes/<section>/<slug>/`. A path that leaves the repo is dropped with a warning.
- Links into this repo are pinned to the notebook's last commit.

The converter uses only the Python standard library. The same notebook, entry and commit give byte-identical output.

## CI keys

Pull requests never receive API keys. `recipes-ci.yml` passes no secrets, and its plan (`ci_plan.py --changed-from`) leaves out every recipe with `keys`. Keyed `verify = "ci"` recipes run only in the `run-keyed` job of `run-notebooks.yml`, on the weekly and manual runs of `sync-docs.yml` from `main`. That job takes its keys from the GitHub environment `docs-sync`, whose branch policy lets only `main` use it.

The same environment holds the GitHub App secrets of the sync. `sync-docs.yml` passes the notebook job only the six keys, by name, and the only job that reads the App secrets (`publish`) runs no code from this repository. Code merged to `main` runs with the keys, so the settings below that control who can get code onto `main` matter as much as the environment.

Checklist for a repository admin:

- [ ] Settings, Environments, `docs-sync`, Deployment branches and tags: "Selected branches and tags", with one rule of type Branch for `main` and nothing else.
- [ ] `docs-sync` holds the environment secrets `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `COHERE_API_KEY`, `JINAAI_API_KEY`, `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `RECIPES_SYNC_APP_ID` and `RECIPES_SYNC_PRIVATE_KEY`.
- [ ] No repository or organization secret holds any of these keys, under any name. A pull request from a branch of this repo can read those.
- [ ] Each provider key has a low spending limit. The Weaviate Cloud cluster holds no real data.
- [ ] Settings, Rules, Rulesets, the ruleset for `main` (`PR-required` today): "Dismiss stale pull request approvals when new commits are pushed" is on.
- [ ] The same ruleset: "Require approval of the most recent reviewable push" is on.
- [ ] Settings, Actions, General: "Allow GitHub Actions to create and approve pull requests" is off.
- [ ] Settings, Actions, General, Workflow permissions: "Read repository contents and packages permissions" (read only) is the default.

Repository admins can bypass the ruleset, so every admin can still get code onto `main` without a review.

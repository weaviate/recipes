<!--
Thank you for contributing to Weaviate recipes. Please read CONTRIBUTING.md first:
https://github.com/weaviate/recipes/blob/main/CONTRIBUTING.md
-->

## Description
<!-- What does the recipe do, or what does this PR change? -->

## Checklist
- [ ] The notebook follows the recipe contract in [CONTRIBUTING.md](https://github.com/weaviate/recipes/blob/main/CONTRIBUTING.md): first cell, standard connection cell, pinned installs, cleanup cell
- [ ] It runs top to bottom and the outputs are committed
- [ ] No keys, tokens or account IDs in code or outputs
- [ ] For a recipe the docs use: its `.docs/index.toml` entry is added or updated for a moved or renamed notebook (`make validate`)
- [ ] `make lint-changed` shows no errors (the strict lint CI runs on the notebooks in this PR)
- [ ] For a docs page (`docs = "page"`): `make preview` renders and compiles
- [ ] For `verify = "ci"`: the connection cell prints the template's `Connected: ...` line, no third-party embedding calls, at most 5 generative calls, and `keys` lists only CI keys
- [ ] For a `ci` recipe with `keys`: every install is pinned to one exact version, and you ran it locally before opening the PR (CI runs it on `main` only)

## Promotion (optional)
<!-- We'd love to promote your work. Leave a handle if you'd like a shoutout. -->
- X handle:
- LinkedIn:

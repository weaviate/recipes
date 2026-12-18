"""Check .docs/index.toml against the recipe schema.

Usage: python .docs/scripts/validate_index.py

Exits non-zero when any entry is invalid. Notebooks without an entry are not in the docs,
which is fine.
"""

from __future__ import annotations

import posixpath
import re
import sys
from pathlib import Path

import recipes_index as ri

KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# Slugs are URL path segments. `index` would collide with the section landing page.
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RESERVED_SLUGS = ("index",)


def slug_problem(slug: str) -> str | None:
    """Why a slug is not allowed, or None when it is fine."""
    if not SLUG_RE.match(slug):
        return "may only use lowercase letters, digits, '_' and '-', and must start with a letter or digit"
    if slug in RESERVED_SLUGS:
        return "is reserved for the section landing page"
    return None


def validate(index: dict, root: Path) -> list[str]:
    errors: list[str] = []
    for key in index:
        if key != "recipe":
            errors.append(f"top level: unknown table [{key}] (only [[recipe]] entries are allowed)")

    seen_notebooks: dict[str, int] = {}
    seen_slugs: dict[tuple[str, str], int] = {}
    raw_entries = index.get("recipe", [])
    if not isinstance(raw_entries, list):
        return errors + ["top level: `recipe` must be an array of tables ([[recipe]])"]

    for n, e in enumerate(raw_entries, start=1):
        if not isinstance(e, dict):
            errors.append(f"entry {n}: must be a table ([[recipe]]), got {e!r}")
            continue
        where = f"entry {n} ({e.get('notebook', 'no notebook')})"

        def err(msg: str) -> None:
            errors.append(f"{where}: {msg}")

        for field in e:
            if field not in ri.FIELDS:
                err(f"unknown field `{field}` (allowed: {', '.join(ri.FIELDS)})")

        nb = e.get("notebook")
        if not isinstance(nb, str) or not nb:
            err("`notebook` is required")
        else:
            if not nb.endswith(".ipynb"):
                err("`notebook` must point at a .ipynb file")
            # The path keys git lookups, page markers and URLs, so only one spelling may name a notebook.
            if posixpath.isabs(nb) or nb.split("/")[0] == ".." or posixpath.normpath(nb) != nb:
                err(f"`notebook` must be a normalized path inside the repo, relative to its root (got {nb!r})")
            elif not (root / nb).is_file():
                err(f"notebook file not found: {nb}")
            if nb in seen_notebooks:
                err(f"duplicate entry for this notebook (first at entry {seen_notebooks[nb]})")
            seen_notebooks.setdefault(nb, n)

        for field in ("title", "description", "section", "slug", "group"):
            if field in e and (not isinstance(e[field], str) or not e[field].strip()):
                err(f"`{field}` must be a non-empty string")
        if not isinstance(e.get("title"), str) or not e.get("title", "").strip():
            err("`title` is required")

        docs = e.get("docs")
        if docs not in ri.DOCS_VALUES:
            err(f"`docs` is {docs!r}, expected one of {', '.join(ri.DOCS_VALUES)}")
        verify = e.get("verify", "manual")
        if verify not in ri.VERIFY_VALUES:
            err(f"`verify` is {verify!r}, expected one of {', '.join(ri.VERIFY_VALUES)}")
        if verify == "ci" and docs != "page":
            err('verify = "ci" is only valid on docs = "page" entries')
        if "section" in e and e["section"] not in ri.SECTIONS:
            err(f"`section` is {e['section']!r}, expected one of {', '.join(ri.SECTIONS)}")
        if "group" in e and e["group"] not in ri.GROUPS:
            err(f"`group` is {e['group']!r}, expected one of {', '.join(ri.GROUPS)}")
        if "slug" in e and isinstance(e["slug"], str) and e["slug"].strip():
            problem = slug_problem(e["slug"])
            if problem:
                err(f"`slug` {e['slug']!r} {problem}")

        if "colab" in e and not isinstance(e["colab"], bool):
            err(f"`colab` must be true or false, got {e['colab']!r}")

        for field in ("tags", "keys"):
            if field in e and (not isinstance(e[field], list) or not all(isinstance(x, str) and x for x in e[field])):
                err(f"`{field}` must be a list of strings")
        keys = e.get("keys", []) if isinstance(e.get("keys"), list) else []
        for k in keys:
            if isinstance(k, str) and not KEY_RE.match(k):
                err(f"key {k!r} is not an environment variable name")
        if verify == "ci":
            extra = sorted(set(k for k in keys if isinstance(k, str)) - set(ri.CI_KEYS))
            if extra:
                err(
                    f"verify = \"ci\" but keys {', '.join(extra)} are not available in CI "
                    f"(allowed: {', '.join(ri.CI_KEYS)}). Use verify = \"manual\" or drop the key."
                )

        if docs == "page":
            # Page markers, GitHub and Colab URLs and the docs redirects break on whitespace.
            if isinstance(nb, str) and re.search(r"\s", nb):
                err("`notebook` path contains whitespace. Rename the file so its path has none")
            for field in ri.PAGE_REQUIRED:
                if field not in e:
                    err(f"`{field}` is required when docs = \"page\"")
            sec, slug = e.get("section"), e.get("slug")
            if isinstance(sec, str) and isinstance(slug, str):
                if (sec, slug) in seen_slugs:
                    err(f"slug {slug!r} is already used in section {sec!r} (entry {seen_slugs[(sec, slug)]})")
                seen_slugs.setdefault((sec, slug), n)
    return errors


def main() -> int:
    try:
        index = ri.load_index()
    except Exception as exc:  # TOML syntax errors carry the line number
        print(f"{ri.INDEX_PATH}: cannot parse TOML: {exc}", file=sys.stderr)
        return 1

    errors = validate(index, ri.REPO_ROOT)
    if errors:
        print(f"index.toml: {len(errors)} problem(s)", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    all_entries = ri.entries(index)
    pages = sum(1 for e in all_entries if e["docs"] == "page")
    print(f"index.toml OK: {len(all_entries)} entries, {pages} docs pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())

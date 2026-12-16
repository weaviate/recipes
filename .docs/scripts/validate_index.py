"""Check .docs/index.toml against the recipe schema.

Usage: python .docs/scripts/validate_index.py [--index PATH] [--root PATH] [--suggest]

Exits non-zero when any entry is invalid or a notebook in the repo has no entry.
--suggest prints a starter entry for every notebook that is missing one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import recipes_index as ri

KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")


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
            if not (root / nb).is_file():
                err(f"notebook file not found: {nb}")
            if nb in seen_notebooks:
                err(f"duplicate entry for this notebook (first at entry {seen_notebooks[nb]})")
            seen_notebooks.setdefault(nb, n)

        for field in ("title", "description", "section", "slug", "group", "min_weaviate", "owner"):
            if field in e and (not isinstance(e[field], str) or not e[field].strip()):
                err(f"`{field}` must be a non-empty string")
        if not isinstance(e.get("title"), str) or not e.get("title", "").strip():
            err("`title` is required")

        docs = e.get("docs", "repo-only")
        if docs not in ri.DOCS_VALUES:
            err(f"`docs` is {docs!r}, expected one of {', '.join(ri.DOCS_VALUES)}")
        verify = e.get("verify", "manual")
        if verify not in ri.VERIFY_VALUES:
            err(f"`verify` is {verify!r}, expected one of {', '.join(ri.VERIFY_VALUES)}")
        if "section" in e and e["section"] not in ri.SECTIONS:
            err(f"`section` is {e['section']!r}, expected one of {', '.join(ri.SECTIONS)}")
        if "group" in e and e["group"] not in ri.GROUPS:
            err(f"`group` is {e['group']!r}, expected one of {', '.join(ri.GROUPS)}")
        if "slug" in e and isinstance(e["slug"], str) and e["slug"].strip():
            problem = ri.slug_problem(e["slug"])
            if problem:
                err(f"`slug` {e['slug']!r} {problem}")
        if "min_weaviate" in e and isinstance(e["min_weaviate"], str) and not VERSION_RE.match(e["min_weaviate"]):
            err(f"`min_weaviate` {e['min_weaviate']!r} must look like 1.41.0")
        if "owner" in e and isinstance(e["owner"], str) and not OWNER_RE.match(e["owner"]):
            err(f"`owner` {e['owner']!r} must be a GitHub handle without '@'")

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
            for field in ri.PAGE_REQUIRED:
                if field not in e:
                    err(f"`{field}` is required when docs = \"page\"")
            sec, slug = e.get("section"), e.get("slug")
            if isinstance(sec, str) and isinstance(slug, str):
                if (sec, slug) in seen_slugs:
                    err(f"slug {slug!r} is already used in section {sec!r} (entry {seen_slugs[(sec, slug)]})")
                seen_slugs.setdefault((sec, slug), n)

    for nb in ri.list_notebooks(root):
        if nb not in seen_notebooks:
            errors.append(f"{nb}: notebook has no entry in .docs/index.toml (run with --suggest for a starter entry)")
    return errors


def suggestion(root: Path, nb: str) -> str:
    notebook = ri.read_notebook(root / nb)
    lines = [
        "[[recipe]]",
        f"notebook = {json.dumps(nb)}",
        f"title = {json.dumps(ri.notebook_title(notebook, nb), ensure_ascii=False)}",
        'docs = "repo-only"',
    ]
    keys = ri.env_keys(notebook)
    if keys:
        lines.append("keys = [" + ", ".join(json.dumps(k) for k in keys) + "]")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=ri.INDEX_PATH)
    parser.add_argument("--root", type=Path, default=ri.REPO_ROOT)
    parser.add_argument("--suggest", action="store_true", help="print starter entries for notebooks without one")
    args = parser.parse_args()

    try:
        index = ri.load_index(args.index)
    except Exception as exc:  # TOML syntax errors carry the line number
        print(f"{args.index}: cannot parse TOML: {exc}", file=sys.stderr)
        return 1

    errors = validate(index, args.root)
    if args.suggest:
        listed = {e.get("notebook") for e in index.get("recipe", [])}
        for nb in ri.list_notebooks(args.root):
            if nb not in listed:
                print(suggestion(args.root, nb))

    all_entries = ri.entries(index)
    pages = sum(1 for e in all_entries if e["docs"] == "page")
    if errors:
        print(f"index.toml: {len(errors)} problem(s)", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"index.toml OK: {len(all_entries)} entries, {pages} docs pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())

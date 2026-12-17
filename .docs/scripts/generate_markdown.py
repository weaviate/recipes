"""Render one recipe notebook to an MDX page in a scratch directory, for `make preview`.

Usage: python .docs/scripts/generate_markdown.py --out DIR --notebook PATH

The output uses the docs repo layout: DIR/docs/<section>/recipes/<slug>.mdx and
DIR/static/img/recipes/<section>/<slug>/. A notebook that is not a page yet is previewed with a
slug taken from its file name, so you can check a recipe before you promote it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import recipes_index as ri
from notebook_converter import convert_notebook


def preview_slug(notebook: str) -> str:
    """A valid page slug from a notebook file name, e.g. "RAG (1).ipynb" -> "rag-1"."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", Path(notebook).stem.lower()).strip("-_")
    return slug if slug and slug not in ri.RESERVED_SLUGS else f"preview-{slug or 'notebook'}"


def preview_entry(notebook: str) -> dict:
    """The notebook's index entry, with the page-only fields filled in when it is not a page."""
    entry = next((e for e in ri.entries(ri.load_index()) if e["notebook"] == notebook), None)
    e = dict(entry or {"notebook": notebook, "title": Path(notebook).stem, "tags": []})
    e.setdefault("section", "weaviate")
    e.setdefault("slug", preview_slug(notebook))
    e.setdefault("group", "search")
    e.setdefault("description", "Preview of a recipe that is not a docs page yet.")
    return e


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output directory (docs repo layout)")
    parser.add_argument("--notebook", required=True, help="notebook path")
    args = parser.parse_args()

    notebook = ri.repo_path(args.notebook)
    if not (ri.REPO_ROOT / notebook).is_file():
        ri.die(f"notebook not found: {notebook}")
    page = convert_notebook(preview_entry(notebook))
    (args.out / page.page_path).parent.mkdir(parents=True, exist_ok=True)
    (args.out / page.page_path).write_text(page.mdx, encoding="utf-8")
    for name, data in page.images.items():
        (args.out / page.image_dir).mkdir(parents=True, exist_ok=True)
        (args.out / page.image_dir / name).write_bytes(data)
    print(f"{args.out / page.page_path}  ({len(page.images)} images)")
    for w in page.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

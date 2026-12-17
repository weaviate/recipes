"""Render recipe notebooks to MDX pages in a scratch directory (no ownership rules, no catalogue).

Usage:
  python .docs/scripts/generate_markdown.py --out DIR                  # every docs = "page" entry
  python .docs/scripts/generate_markdown.py --out DIR --notebook PATH  # one notebook (any docs value)

The output uses the docs repo layout: DIR/docs/<section>/recipes/<slug>.mdx and
DIR/static/img/recipes/<section>/<slug>/. A notebook that is not a page yet is previewed with a slug
taken from its file name, so you can check a recipe before you promote it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import recipes_index as ri
from notebook_converter import ConvertedPage, convert_notebook


def preview_slug(notebook: str) -> str:
    """A valid page slug from a notebook file name, e.g. "RAG (1).ipynb" -> "rag-1"."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", Path(notebook).stem.lower()).strip("-_")
    return slug if slug and slug not in ri.RESERVED_SLUGS else f"preview-{slug or 'notebook'}"


def preview_entry(entry: dict) -> dict:
    """Fill the page-only fields so any index entry can be previewed."""
    e = dict(entry)
    e.setdefault("section", "weaviate")
    e.setdefault("slug", preview_slug(e["notebook"]))
    e.setdefault("group", "search")
    e.setdefault("description", "Preview of a recipe that is not a docs page yet.")
    return e


def select_entries(index: dict, notebooks: list[str]) -> list[dict]:
    if not notebooks:
        return ri.page_entries(index)
    by_nb = {e["notebook"]: e for e in ri.entries(index)}
    out = []
    for nb in notebooks:
        nb = Path(nb).resolve().relative_to(ri.REPO_ROOT).as_posix() if Path(nb).is_absolute() else Path(nb).as_posix()
        entry = by_nb.get(nb) or {"notebook": nb, "title": Path(nb).stem, "tags": []}
        if not (ri.REPO_ROOT / nb).is_file():
            ri.die(f"notebook not found: {nb}")
        out.append(preview_entry(entry))
    return out


def write_page(page: ConvertedPage, out: Path) -> list[Path]:
    written = []
    page_file = out / page.page_path
    page_file.parent.mkdir(parents=True, exist_ok=True)
    page_file.write_text(page.mdx, encoding="utf-8")
    written.append(page_file)
    for name, data in page.images.items():
        img = out / page.image_dir / name
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(data)
        written.append(img)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output directory (docs repo layout)")
    parser.add_argument("--notebook", action="append", default=[], help="notebook path; repeat for several")
    parser.add_argument("--source-sha", help="recipes commit to pin links to (default: each notebook's last commit)")
    parser.add_argument("--list", type=Path, help="also write the generated page paths to this file")
    args = parser.parse_args()

    index = ri.load_index()
    sha = args.source_sha  # None: each page is pinned to its notebook's last commit
    pages = []
    for entry in select_entries(index, args.notebook):
        page = convert_notebook(entry, ri.REPO_ROOT, sha)
        write_page(page, args.out)
        pages.append(str(args.out / page.page_path))
        print(f"{pages[-1]}  ({len(page.images)} images)")
        for w in page.warnings:
            print(f"  warning: {w}", file=sys.stderr)
    if args.list:
        args.list.parent.mkdir(parents=True, exist_ok=True)
        args.list.write_text("\n".join(pages) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

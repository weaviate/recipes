"""Write the docs = "page" recipes into a checkout of weaviate/docs.

Usage: python .docs/scripts/sync_docs.py --docs-dir PATH [--tested-json FILE]

What the sync owns in the docs checkout, and nothing else:
  - pages under docs/<section>/recipes/ that carry the "Generated from weaviate/recipes" marker
  - everything under static/img/recipes/
  - src/data/recipes.json
  - redirect rules appended to the end of netlify.toml

Each run deletes the generated pages and images and writes them fresh. How pages, `tested`
values and redirects are kept: .docs/README.md ("What the sync owns in the docs repo").
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import recipes_index as ri
from notebook_converter import MARKER_PREFIX, colab_url, convert_notebook, github_url
from validate_index import validate

MARKER_RE = re.compile(r"\{/\* " + re.escape(MARKER_PREFIX) + r"(?P<sha>\S+) (?P<notebook>\S+?)\. Do not edit here")
PAGE_EXTS = (".mdx", ".md")
RECIPES_JSON = "src/data/recipes.json"
NETLIFY_TOML = "netlify.toml"
IMAGES_DIR = "static/img/recipes"
TESTED_FIELDS = {"weaviate", "client", "date"}
CATALOGUE_FIELDS = ("slug", "section", "title", "description", "group", "tags", "verify", "notebook", "colab")


class SyncError(Exception):
    pass


def read_marker(path: Path) -> re.Match | None:
    try:
        return MARKER_RE.search(path.read_text(encoding="utf-8")[:4000])
    except (OSError, UnicodeDecodeError):
        return None


def load_json(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def write_json(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_tested(tested: object) -> dict:
    if not isinstance(tested, dict) or not all(
        isinstance(v, dict) and set(v) == TESTED_FIELDS and all(isinstance(x, str) and x for x in v.values())
        for v in tested.values()
    ):
        raise SyncError('--tested-json must map "<section>/<slug>" to {"weaviate", "client", "date"} strings')
    return tested


def sync(docs: Path, index: dict, tested: dict, root: Path = ri.REPO_ROOT) -> int:
    """Sync the pages and return how many there are."""
    errors = validate(index, root)
    if errors:
        raise SyncError("index.toml is invalid (run validate_index.py):\n  " + "\n  ".join(errors))
    check_tested(tested)
    pages = sorted(ri.page_entries(index), key=lambda e: (e["section"], e["slug"]))
    # One commit per notebook pins its links and dates its catalogue entry.
    commits = {e["notebook"]: ri.notebook_commit(e["notebook"], root) for e in pages}
    converted = [convert_notebook(e, root, commits[e["notebook"]][0]) for e in pages]

    # Check everything before deleting anything.
    redirected = existing_redirects(docs / NETLIFY_TOML)
    generated = {}  # existing generated page -> its marker
    for s in ri.SECTIONS:
        for f in sorted((docs / "docs" / s / "recipes").glob("*.md*")):
            if f.suffix in PAGE_EXTS and (m := read_marker(f)):
                generated[f] = m
    targets = [docs / "docs" / e["section"] / "recipes" / f"{e['slug']}{ext}" for e in pages for ext in PAGE_EXTS]
    hand_written = [f.relative_to(docs).as_posix() for f in targets if f.is_file() and f not in generated]
    if hand_written:
        raise SyncError("hand-written files sit where generated pages go. Remove or move them:\n  "
                        + "\n  ".join(hand_written))

    live = {ri.page_route(e): e["notebook"] for e in pages}
    removed = {p: m for f, m in generated.items() if (p := f"/{f.parent.parent.name}/recipes/{f.stem}") not in live}

    for f in generated:
        f.unlink()
    shutil.rmtree(docs / IMAGES_DIR, ignore_errors=True)
    for page in converted:
        (docs / page.page_path).parent.mkdir(parents=True, exist_ok=True)
        (docs / page.page_path).write_text(page.mdx, encoding="utf-8")
        for name, data in page.images.items():
            (docs / page.image_dir).mkdir(parents=True, exist_ok=True)
            (docs / page.image_dir / name).write_bytes(data)
        for w in page.warnings:
            print(f"warning: {page.page_path}: {w}", file=sys.stderr)

    old = {f"{r['section']}/{r['slug']}": r for r in load_json(docs / RECIPES_JSON)}
    catalogue = []
    for e in pages:
        key, (sha, updated) = f"{e['section']}/{e['slug']}", commits[e["notebook"]]
        prev = old.get(key, {})
        catalogue.append({
            **{k: e[k] for k in CATALOGUE_FIELDS},
            "github_url": github_url(e["notebook"], sha),
            "colab_url": colab_url(e["notebook"], sha),
            "source_sha": sha,
            "updated": updated,
            "tested": tested.get(key, prev.get("tested") if prev.get("source_sha") == sha else None),
        })
    write_json(docs / RECIPES_JSON, catalogue)
    append_redirects(docs / NETLIFY_TOML, redirected, live, removed)
    return len(pages)


def existing_redirects(path: Path) -> set:
    """The `from` of every redirect in netlify.toml."""
    if not path.is_file():
        return set()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SyncError(f"{path.name} does not parse: {exc}") from exc
    return {r.get("from") for r in data.get("redirects", [])}


def append_redirects(path: Path, redirected: set, live: dict, removed: dict) -> None:
    """Append a 301 for each removed page to netlify.toml. Existing text is never changed.

    The target is the notebook's new page, else the notebook on GitHub at the page's commit.
    Rules are not forced, so a page that exists again wins over its rule.
    """
    page_of = {nb: page for page, nb in live.items()}
    blocks = []
    for src, m in removed.items():
        if src in redirected:
            continue
        nb = m.group("notebook")
        to = page_of.get(nb) or github_url(nb, m.group("sha"))
        blocks.append(f"\n[[redirects]]\nfrom = {json.dumps(src)}\nto   = {json.dumps(to)}\nstatus = 301\n")
    if not blocks:
        return
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if text and not text.endswith("\n") else "") + "".join(blocks))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs-dir", type=Path, required=True, help="checkout of weaviate/docs")
    parser.add_argument("--tested-json", type=Path, help="tested-with results from a CI run")
    args = parser.parse_args()

    if not args.docs_dir.is_dir():
        ri.die(f"--docs-dir {args.docs_dir} is not a directory")
    tested = json.loads(args.tested_json.read_text(encoding="utf-8")) if args.tested_json else {}
    try:
        count = sync(args.docs_dir, ri.load_index(), tested)
    except SyncError as exc:
        ri.die(f"sync refused: {exc}")
    print(f"synced {count} pages into {args.docs_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

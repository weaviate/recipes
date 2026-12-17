"""Write the docs = "page" recipes into a checkout of weaviate/docs.

Usage:
  python .docs/scripts/sync_docs.py --docs-dir PATH [--adopt] [--source-sha SHA]
                                    [--tested-json FILE] [--tested-base FILE] [--only NOTEBOOK]
                                    [--dry-run]

What the sync owns in the docs checkout, and nothing else:
  - pages under docs/<section>/recipes/ that carry the "Generated from weaviate/recipes" marker
  - everything under static/img/recipes/ (one folder per page: <section>/<slug>/)
  - src/data/recipes.json and src/data/recipes-sync.json, and appends to
    src/data/recipes-redirects.json

Each page is pinned to its notebook's last commit (marker, github_url, colab_url, source_sha),
so a page only changes when its notebook does. src/data/recipes-sync.json records the recipes
commit the whole sync ran at ({"source_sha": ...}, --source-sha, default HEAD).

A page slug whose file exists without the marker is a hand-written page. The sync refuses to
overwrite it unless --adopt is given (first run). A generated page whose slug is no longer a
page is deleted and a redirect to its notebook on GitHub is appended. Redirect chains are
collapsed, so every internal target is a page that exists after the sync.

--tested-json takes {"<section>/<slug>": {"weaviate": ..., "client": ..., "date": ...}} from a CI
run or a release hand-check, for verify = "ci" and "manual" pages alike. Any field may be
"unknown". Without it, the existing `tested` value of each page is kept (null for new pages).
--tested-base takes another recipes.json, in CI the one on the open `recipes-sync` branch, so
results that are not merged into the docs yet are kept too. Its non-null values win over the docs
checkout's, and --tested-json wins over both.
--only renders one notebook and skips removals and recipes-sync.json (used by `make preview`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable

import recipes_index as ri
from notebook_converter import MARKER_PREFIX, colab_url, convert_notebook, github_url

MARKER_RE = re.compile(r"\{/\* " + re.escape(MARKER_PREFIX) + r"(?P<sha>\S+) (?P<notebook>\S+?)\. Do not edit here")
PAGE_EXTS = (".mdx", ".md")
RECIPES_JSON = "src/data/recipes.json"
REDIRECTS_JSON = "src/data/recipes-redirects.json"
SYNC_JSON = "src/data/recipes-sync.json"
IMAGES_DIR = "static/img/recipes"
TESTED_FIELDS = ("weaviate", "client", "date")
# Redirect targets the docs accept (src/plugins/recipes-redirects in weaviate/docs): a notebook
# on GitHub, or another recipe page. Matched with fullmatch, like the plugin's anchored regexes.
TARGET_GITHUB_RE = re.compile(r"https://github\.com/weaviate/recipes/blob/\S+\.ipynb")
TARGET_INTERNAL_RE = re.compile(r"/(weaviate|query-agent)/recipes/[a-z0-9][a-z0-9_-]*")
REDIRECT_TARGET_RES = (TARGET_GITHUB_RE, TARGET_INTERNAL_RE)


class SyncError(Exception):
    pass


def read_marker(path: Path) -> re.Match | None:
    try:
        head = path.read_text(encoding="utf-8")[:4000]
    except (OSError, UnicodeDecodeError):
        return None
    return MARKER_RE.search(head)


def dump_json(data) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def valid_redirect_target(to: str) -> bool:
    return isinstance(to, str) and any(p.fullmatch(to) for p in REDIRECT_TARGET_RES)


def check_tested(tested: object, source: str = "--tested-json") -> dict:
    """Validate {"<section>/<slug>": {weaviate, client, date}} with string values."""
    if not isinstance(tested, dict):
        raise SyncError(f"{source} must be a JSON object keyed by \"<section>/<slug>\"")
    for key, val in tested.items():
        if not isinstance(val, dict) or set(val) != set(TESTED_FIELDS) or not all(
            isinstance(val[f], str) and val[f] for f in TESTED_FIELDS
        ):
            raise SyncError(f"{source} entry {key!r} must have exactly {', '.join(TESTED_FIELDS)} as strings "
                            "(use \"unknown\" for a value that is not known)")
    return tested


def tested_from_catalogue(catalogue: object, source: str) -> dict:
    """The non-null `tested` values of a recipes.json array, keyed by "<section>/<slug>"."""
    if not isinstance(catalogue, list):
        raise SyncError(f"{source} must be a JSON array (a recipes.json)")
    found = {
        f"{r.get('section')}/{r.get('slug')}": r["tested"]
        for r in catalogue
        if isinstance(r, dict) and r.get("tested") is not None
    }
    return check_tested(found, source)


class Sync:
    def __init__(self, docs_dir: Path, root: Path, sha: str, dry_run: bool = False,
                 page_sha: Callable[[str], str] | None = None):
        self.docs = docs_dir
        self.root = root
        self.sha = sha  # the recipes commit the sync runs at, for recipes-sync.json
        self.dry_run = dry_run
        self._page_sha = page_sha
        self._page_shas: dict[str, str] = {}
        self.created: list[str] = []
        self.updated: list[str] = []
        self.deleted: list[str] = []
        self.warnings: list[str] = []

    # --- file ops that record what changed ---

    def write(self, rel: str, data: bytes) -> None:
        path = self.docs / rel
        if path.is_file():
            if path.read_bytes() == data:
                return
            self.updated.append(rel)
        else:
            self.created.append(rel)
        if not self.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def delete(self, rel: str) -> None:
        path = self.docs / rel
        if path.is_file():
            self.deleted.append(rel)
            if not self.dry_run:
                path.unlink()

    def prune_empty_dirs(self, rel: str) -> None:
        base = self.docs / rel
        if self.dry_run or not base.is_dir():
            return
        for d in sorted((p for p in base.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
        if not any(base.iterdir()):
            base.rmdir()

    def page_sha(self, notebook: str) -> str:
        """The notebook's last commit: what its page, links and catalogue entry are pinned to."""
        if notebook not in self._page_shas:
            fn = self._page_sha or (lambda nb: ri.notebook_sha(nb, self.root))
            self._page_shas[notebook] = fn(notebook)
        return self._page_shas[notebook]

    # --- scanning ---

    def generated_pages(self) -> dict[tuple[str, str], tuple[str, re.Match]]:
        """Existing generated pages: (section, slug) -> (relative path, marker match)."""
        found = {}
        for section in ri.SECTIONS:
            d = self.docs / "docs" / section / "recipes"
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.suffix in PAGE_EXTS and f.is_file():
                    m = read_marker(f)
                    if m:
                        found[(section, f.stem)] = (f.relative_to(self.docs).as_posix(), m)
        return found

    def conflicts(self, pages: list[dict]) -> list[str]:
        """Files at a page's target path (either extension) that the sync does not own."""
        out = []
        for e in pages:
            for ext in PAGE_EXTS:
                f = self.docs / "docs" / e["section"] / "recipes" / f"{e['slug']}{ext}"
                if f.is_file() and not read_marker(f):
                    out.append(f.relative_to(self.docs).as_posix())
        return out

    # --- main ---

    def run(self, index: dict, adopt: bool, tested_new: dict, only: str | None,
            tested_base: dict | None = None) -> None:
        """tested_base: non-null `tested` values from another recipes.json (--tested-base)."""
        pages = ri.page_entries(index)
        bad = []
        for e in pages:
            slug = e.get("slug")
            problem = ri.slug_problem(slug) if isinstance(slug, str) else "is missing"
            if problem:
                bad.append(f"{e['notebook']}: slug {slug!r} {problem}")
        if bad:
            raise SyncError("invalid slugs (run validate_index.py):\n  " + "\n  ".join(bad))
        tested_new = check_tested(tested_new)
        if only:
            pages = [e for e in pages if e["notebook"] == only]
            if not pages:
                raise SyncError(f"{only} is not a docs = \"page\" entry in index.toml")

        conflicts = self.conflicts(pages)
        if conflicts and not adopt:
            raise SyncError(
                "these files sit where generated pages go but are not generated "
                "(no marker). Re-run with --adopt to replace them:\n  " + "\n  ".join(conflicts)
            )
        for rel in conflicts:
            self.delete(rel)  # adopted: the generated .mdx replaces it

        existing = self.generated_pages()
        old_catalogue = self.load_json(RECIPES_JSON, [])
        old_tested = {f"{r.get('section')}/{r.get('slug')}": r.get("tested") for r in old_catalogue if isinstance(r, dict)}
        # --tested-base (the open sync PR's recipes.json) wins over the docs checkout's values.
        old_tested.update(check_tested(tested_base or {}, "--tested-base"))

        catalogue = []
        current_keys = set()
        for e in sorted(ri.page_entries(index), key=lambda e: (e["section"], e["slug"])):
            key = f"{e['section']}/{e['slug']}"
            current_keys.add((e["section"], e["slug"]))
            if only and e["notebook"] != only:
                continue
            catalogue.append(
                {
                    "slug": e["slug"],
                    "section": e["section"],
                    "title": e["title"],
                    "description": e["description"],
                    "group": e["group"],
                    "tags": e.get("tags", []),
                    "verify": e.get("verify", "manual"),
                    "notebook": e["notebook"],
                    "github_url": github_url(e["notebook"], self.page_sha(e["notebook"])),
                    "colab_url": colab_url(e["notebook"], self.page_sha(e["notebook"])),
                    "source_sha": self.page_sha(e["notebook"]),
                    "tested": tested_new.get(key, old_tested.get(key)),
                }
            )

        for e in pages:
            page = convert_notebook(e, self.root, self.page_sha(e["notebook"]))
            # A generated copy under the .md extension would share the doc id with the new .mdx.
            other = f"docs/{e['section']}/recipes/{e['slug']}.md"
            if existing.get((e["section"], e["slug"]), ("",))[0] == other:
                self.delete(other)
            self.write(page.page_path, page.mdx.encode("utf-8"))
            self.sync_images(page.section, page.slug, page.images)
            self.warnings += [f"{e['notebook']}: {w}" for w in page.warnings]

        # A single-page sync (--only) leaves removals, stray images and redirects alone, and
        # keeps the other pages' catalogue entries as they are.
        if only:
            keep = [r for r in old_catalogue if isinstance(r, dict) and r.get("notebook") != only
                    and (r.get("section"), r.get("slug")) != (catalogue[0]["section"], catalogue[0]["slug"])]
            catalogue = sorted(keep + catalogue, key=lambda r: (str(r.get("section")), str(r.get("slug"))))
        else:
            redirects_add = []
            fallbacks = {}  # removed page path -> its notebook on GitHub
            for (section, slug), (rel, m) in sorted(existing.items()):
                if (section, slug) in current_keys:
                    continue
                self.delete(rel)
                self.delete_images(f"{section}/{slug}")
                nb, sha = m.group("notebook"), m.group("sha")
                redirects_add.append(self.redirect_for(index, section, slug, nb, sha))
                fallbacks[f"/{section}/recipes/{slug}"] = self.notebook_url(nb, sha)
            self.prune_stray_images(current_keys)
            self.update_redirects(redirects_add, current_keys, fallbacks)
            self.write(SYNC_JSON, dump_json({"source_sha": self.sha}).encode("utf-8"))

        self.write(RECIPES_JSON, dump_json(catalogue).encode("utf-8"))

    def notebook_url(self, notebook: str, page_sha: str) -> str:
        """The notebook on GitHub: main while it exists, else the commit its page was pinned to."""
        return github_url(notebook) if (self.root / notebook).is_file() else github_url(notebook, page_sha)

    def redirect_for(self, index: dict, section: str, slug: str, notebook: str, page_sha: str) -> dict:
        # A page whose notebook is still a page under a new slug redirects to the new page (an
        # internal path). Otherwise the old URL goes to the notebook on GitHub.
        to = self.notebook_url(notebook, page_sha)
        for e in ri.page_entries(index):
            if e["notebook"] == notebook:
                to = f"/{e['section']}/recipes/{e['slug']}"
                break
        if not valid_redirect_target(to):
            raise SyncError(f"redirect target {to!r} for /{section}/recipes/{slug} is not one the docs accept")
        return {"from": f"/{section}/recipes/{slug}", "to": to}

    # --- images ---

    def sync_images(self, section: str, slug: str, images: dict[str, bytes]) -> None:
        rel = f"{IMAGES_DIR}/{section}/{slug}"
        d = self.docs / rel
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.name not in images:
                    self.delete(f.relative_to(self.docs).as_posix())
        for name, data in sorted(images.items()):
            self.write(f"{rel}/{name}", data)
        self.prune_empty_dirs(rel)

    def delete_images(self, sub: str) -> None:
        """Delete every file under static/img/recipes/<sub>."""
        d = self.docs / IMAGES_DIR / sub
        if d.is_dir():
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    self.delete(f.relative_to(self.docs).as_posix())
            self.prune_empty_dirs(f"{IMAGES_DIR}/{sub}")

    def prune_stray_images(self, keys: set[tuple[str, str]]) -> None:
        """Delete image folders and files that do not belong to a current page."""
        d = self.docs / IMAGES_DIR
        if not d.is_dir():
            return
        for child in sorted(d.iterdir()):
            if child.is_file():
                self.delete(child.relative_to(self.docs).as_posix())
            elif child.name not in ri.SECTIONS:
                self.delete_images(child.name)
            else:
                for page_dir in sorted(child.iterdir()):
                    if page_dir.is_file():
                        self.delete(page_dir.relative_to(self.docs).as_posix())
                    elif (child.name, page_dir.name) not in keys:
                        self.delete_images(f"{child.name}/{page_dir.name}")
                self.prune_empty_dirs(f"{IMAGES_DIR}/{child.name}")

    # --- json ---

    def load_json(self, rel: str, default):
        path = self.docs / rel
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SyncError(f"{rel} is not valid JSON: {exc}") from exc

    def hand_written_paths(self) -> set[str]:
        """URL paths of the hand-written recipe pages (no marker), which the sync never removes."""
        out = set()
        for section in ri.SECTIONS:
            d = self.docs / "docs" / section / "recipes"
            if d.is_dir():
                out |= {f"/{section}/recipes/{f.stem}" for f in d.iterdir()
                        if f.suffix in PAGE_EXTS and f.is_file() and not read_marker(f)}
        return out

    def update_redirects(self, add: list[dict], current_keys: set[tuple[str, str]],
                         fallbacks: dict[str, str] | None = None) -> None:
        path = self.docs / REDIRECTS_JSON
        old = self.load_json(REDIRECTS_JSON, [])
        live = {f"/{s}/recipes/{slug}" for s, slug in current_keys}
        out, seen = [], set()
        for r in old + add:
            if not isinstance(r, dict) or "from" not in r:
                out.append(r)
                continue
            if r["from"] in live:
                continue  # the page exists again, so its redirect would hide it
            if r["from"] in seen:
                # A newer redirect for the same path replaces the older one.
                out = [x for x in out if not (isinstance(x, dict) and x.get("from") == r["from"])]
            seen.add(r["from"])
            out.append(r)
        out = self.collapse_chains(out, live | self.hand_written_paths(), fallbacks or {})
        if out == old and path.is_file():
            return
        if not out and not path.is_file():
            return
        self.write(REDIRECTS_JSON, dump_json(out).encode("utf-8"))

    def collapse_chains(self, rules: list, live: set[str], fallbacks: dict[str, str]) -> list:
        """Point every internal target at a live page, following from -> to through the rules.

        The docs build fails on an internal target that is not a page. A chain that ends
        nowhere (or loops) falls back to the notebook on GitHub of a removed page on it, and
        a rule with no such fallback is dropped with a warning.
        """
        targets = {r["from"]: r.get("to") for r in rules if isinstance(r, dict) and "from" in r}
        out = []
        for r in rules:
            if not isinstance(r, dict) or "from" not in r:
                out.append(r)
                continue
            visited = [r["from"]]
            to = r.get("to")
            dead_end = False
            while isinstance(to, str) and TARGET_INTERNAL_RE.fullmatch(to) and to not in live:
                if to in visited or to not in targets:
                    to = next((fallbacks[f] for f in reversed(visited) if f in fallbacks), None)
                    dead_end = to is None
                    break
                visited.append(to)
                to = targets[to]
            if dead_end:
                self.warnings.append(f"dropped the redirect from {r['from']}: {r.get('to')} is not a page "
                                     "and no notebook is known to send it to")
                continue
            out.append(r if to == r.get("to") else {**r, "to": to})
        return out

    def summary(self) -> str:
        lines = []
        for label, items in (("created", self.created), ("updated", self.updated), ("deleted", self.deleted)):
            lines.append(f"{label}: {len(items)}")
            lines += [f"  {i}" for i in items]
        if not (self.created or self.updated or self.deleted):
            lines.append("no changes")
        return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs-dir", type=Path, required=True, help="checkout of weaviate/docs")
    parser.add_argument("--adopt", action="store_true", help="replace hand-written files at page slugs")
    parser.add_argument("--source-sha", help="recipes commit recorded in recipes-sync.json (default: HEAD). "
                        "Pages are pinned to their notebook's last commit")
    parser.add_argument("--tested-json", type=Path, help="tested-with results from a CI run")
    parser.add_argument("--tested-base", type=Path, help="a recipes.json (the open sync PR's) whose non-null "
                        "`tested` values win over the docs checkout's")
    parser.add_argument("--only", help="sync one page notebook only (repo-relative path)")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = parser.parse_args()

    if not args.docs_dir.is_dir():
        ri.die(f"--docs-dir {args.docs_dir} is not a directory")
    tested = {}
    if args.tested_json:
        tested = json.loads(args.tested_json.read_text(encoding="utf-8"))
    sync = Sync(args.docs_dir, ri.REPO_ROOT, args.source_sha or ri.git_head_sha(), args.dry_run)
    try:
        tested_base = None
        if args.tested_base:
            try:
                base = json.loads(args.tested_base.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SyncError(f"--tested-base {args.tested_base}: {exc}") from exc
            tested_base = tested_from_catalogue(base, "--tested-base")
        sync.run(ri.load_index(), args.adopt, tested, args.only, tested_base)
    except SyncError as exc:
        print(f"sync refused: {exc}", file=sys.stderr)
        return 1
    print(sync.summary())
    for w in sync.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

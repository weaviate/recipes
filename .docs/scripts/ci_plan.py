"""Plan which notebooks CI executes, and how. Prints a JSON list for a GitHub Actions matrix.

Usage:
  python .docs/scripts/ci_plan.py --changed-from REF   # verify = "ci" notebooks whose .ipynb file
                                                       # changed since REF (index-only changes do not run)
  python .docs/scripts/ci_plan.py --all-pages          # every docs = "page" notebook with verify = "ci"

  --skip-keyed  drop items that need secrets (non-empty `keys`), for fork PRs where GitHub
                withholds them. Prints one line per skipped notebook to stderr.

Each item: {notebook, slug, section, artifact, keys, compose, connection}
  artifact: a unique name for the run's artifacts and folder: "<section>-<slug>" for a docs page,
    else "repo-<notebook path with separators as dashes>-<short hash of the path>".
  connection: "local" (start `compose` first), "embedded" or "cloud" (no Docker needed).
  compose: the notebook's own compose file if its folder has one, else a shared file
  from weaviate-features/_docker/ (all on Weaviate 1.41.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import recipes_index as ri
from lint_notebooks import changed_notebooks

SHARED = "weaviate-features/_docker"
DEFAULT_COMPOSE = f"{SHARED}/docker-compose-apis.yml"
COMPOSE_NAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")
# Notebooks that need a shared compose file other than the default.
COMPOSE_OVERRIDES = {
    "weaviate-features/model-providers/transformers/hybrid_search_transformers.ipynb": f"{SHARED}/docker-compose-transformers.yml",
}


def connection(nb: dict) -> str:
    code = "\n".join(src for _, src in ri.code_sources(nb))
    if "connect_to_local" in code or "connect_to_custom" in code:
        return "local"
    if "connect_to_embedded" in code:
        return "embedded"
    if "connect_to_weaviate_cloud" in code:
        return "cloud"
    return "local"


def compose_for(notebook: str, root: Path) -> str:
    if notebook in COMPOSE_OVERRIDES:
        return COMPOSE_OVERRIDES[notebook]
    folder = (root / notebook).parent
    for name in COMPOSE_NAMES:
        if (folder / name).is_file():
            return (folder / name).relative_to(root).as_posix()
    return DEFAULT_COMPOSE


def artifact_name(entry: dict) -> str:
    """A stable name for the artifacts of one notebook's run, unique across the index."""
    if entry.get("docs") == "page":
        return f"{entry['section']}-{entry['slug']}"
    # Artifact names may not hold / \ : < > | * ? " or newlines. The hash keeps two paths that
    # clean up to the same text apart.
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", entry["notebook"].removesuffix(".ipynb")).strip("-.")
    digest = hashlib.sha1(entry["notebook"].encode("utf-8")).hexdigest()[:8]
    return f"repo-{stem}-{digest}"


def plan(entries: list[dict], root: Path) -> list[dict]:
    items = []
    for e in sorted(entries, key=lambda e: e["notebook"]):
        nb = ri.read_notebook(root / e["notebook"])
        conn = connection(nb)
        items.append(
            {
                "notebook": e["notebook"],
                "slug": e.get("slug", Path(e["notebook"]).stem),
                "section": e.get("section", ""),
                "artifact": artifact_name(e),
                "keys": list(e.get("keys", [])),
                "connection": conn,
                "compose": compose_for(e["notebook"], root) if conn == "local" else "",
            }
        )
    return items


def skip_keyed(items: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop items that need secrets (fork PRs get none). Returns the rest and one notice per skip."""
    notices = [
        f"Skipped {item['notebook']}: it needs {', '.join(item['keys'])}, "
        "which GitHub does not pass to pull requests from forks."
        for item in items if item["keys"]
    ]
    return [item for item in items if not item["keys"]], notices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--changed-from", metavar="REF")
    group.add_argument("--all-pages", action="store_true")
    parser.add_argument("--skip-keyed", action="store_true", help="drop items that need secrets")
    args = parser.parse_args()

    root = ri.REPO_ROOT
    ci_entries = [e for e in ri.entries(ri.load_index()) if e["verify"] == "ci"]
    if args.all_pages:
        selected = [e for e in ci_entries if e["docs"] == "page"]
    else:
        changed = set(changed_notebooks(args.changed_from, root))
        selected = [e for e in ci_entries if e["notebook"] in changed]
    items = plan(selected, root)
    if args.skip_keyed:
        items, notices = skip_keyed(items)
        for line in notices:
            print(line, file=sys.stderr)
    print(json.dumps(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())

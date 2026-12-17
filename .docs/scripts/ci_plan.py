"""Plan which notebooks CI executes, and how. Prints a JSON list for a GitHub Actions matrix.

Usage:
  python .docs/scripts/ci_plan.py --changed-from REF   # verify = "ci" notebooks affected since REF
  python .docs/scripts/ci_plan.py --all-pages          # every verify = "ci" notebook

  --skip-keyed  drop items that need secrets (non-empty `keys`), for fork PRs where GitHub
                withholds them. Prints one line per skipped notebook to stderr.

"Affected" is the same as for the strict lint: the .ipynb changed, or its index entry is new or
changed its `docs` or `verify` value.

Each item: {notebook, artifact, keys, connection, compose}
  artifact: "<section>-<slug>", unique per page, names the run's folder and artifacts.
  connection: "local" (start `compose` first), "embedded" or "cloud" (no Docker needed).
  compose: the notebook's own compose file if its folder has one, else the shared
  weaviate-features/_docker/docker-compose-apis.yml (Weaviate 1.41.3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import recipes_index as ri

DEFAULT_COMPOSE = "weaviate-features/_docker/docker-compose-apis.yml"
COMPOSE_NAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")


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
    folder = (root / notebook).parent
    for name in COMPOSE_NAMES:
        if (folder / name).is_file():
            return (folder / name).relative_to(root).as_posix()
    return DEFAULT_COMPOSE


def plan(entries: list[dict], root: Path) -> list[dict]:
    items = []
    for e in sorted(entries, key=lambda e: e["notebook"]):
        conn = connection(ri.read_notebook(root / e["notebook"]))
        items.append(
            {
                "notebook": e["notebook"],
                "artifact": f"{e['section']}-{e['slug']}",
                "keys": list(e["keys"]),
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
    selected = [e for e in ri.page_entries(ri.load_index()) if e["verify"] == "ci"]
    if args.changed_from:
        affected = set(ri.affected_notebooks(args.changed_from, root))
        selected = [e for e in selected if e["notebook"] in affected]
    items = plan(selected, root)
    if args.skip_keyed:
        items, notices = skip_keyed(items)
        for line in notices:
            print(line, file=sys.stderr)
    print(json.dumps(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())

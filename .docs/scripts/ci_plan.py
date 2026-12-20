"""Plan which notebooks CI executes, and how. Prints {"plain": [...], "keyed": [...]}, two JSON
lists for GitHub Actions matrices.

Usage:
  python .docs/scripts/ci_plan.py --changed-from REF   # pull requests: verify = "ci" notebooks affected since REF
  python .docs/scripts/ci_plan.py --all-pages          # main: every verify = "ci" notebook

"plain" holds the items with no `keys`, "keyed" the items that need API keys. run-notebooks.yml runs
the keyed ones in a separate job that takes its keys from the `docs-sync` environment.
--changed-from is the pull request mode: pull requests never get keys, so "keyed" is always empty
and each keyed notebook it leaves out prints one line to stderr.

--changed-from selects a notebook when its .ipynb changed or its index entry is new or changed a
field the lint reads (affected_notebooks), when any field of its index entry changed, when
a file under its folder or its compose file changed, or when a file every run uses changed
(SHARED_INPUTS: the runner, its requirements and the workflow).

Each item: {notebook, artifact, keys, compose}
  artifact: "<section>-<slug>", unique per page, names the run's folder and artifacts.
  compose: the notebook's own compose file if its folder has one, else the shared
  weaviate-features/_docker/docker-compose-apis.yml (Weaviate 1.41.3). CI always starts it.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
from pathlib import Path

import recipes_index as ri

DEFAULT_COMPOSE = "weaviate-features/_docker/docker-compose-apis.yml"
COMPOSE_NAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")
# Files every notebook run uses. A change to one runs every ci notebook.
SHARED_INPUTS = (
    ".docs/requirements.txt",
    ".docs/scripts/run_notebook.py",
    ".docs/scripts/recipes_index.py",
    ".docs/scripts/ci_plan.py",
    ".github/workflows/run-notebooks.yml",
)


def compose_for(notebook: str, root: Path) -> str:
    folder = (root / notebook).parent
    for name in COMPOSE_NAMES:
        if (folder / name).is_file():
            return (folder / name).relative_to(root).as_posix()
    return DEFAULT_COMPOSE


def changed_ci_entries(entries: list[dict], ref: str, root: Path) -> list[dict]:
    """The ci entries whose run could change since REF. Wider than the strict lint's set."""
    # Without --no-renames a moved file lists only its new path, so the folder it left is missed.
    files = set(ri.git(root, "diff", "--name-only", "--no-renames", f"{ref}...HEAD").splitlines())
    if files & set(SHARED_INPUTS):
        return entries
    affected = set(ri.affected_notebooks(ref, root))
    before = {r.get("notebook"): r for r in ri.entries({"recipe": ri.index_at(ref, root)})}
    out = []
    for e in entries:
        folder = posixpath.dirname(e["notebook"])
        if (e["notebook"] in affected or before.get(e["notebook"]) != e
                or compose_for(e["notebook"], root) in files
                or any(f.startswith(f"{folder}/") for f in files)):
            out.append(e)
    return out


def plan(entries: list[dict], root: Path) -> list[dict]:
    return [
        {
            "notebook": e["notebook"],
            "artifact": f"{e['section']}-{e['slug']}",
            "keys": list(e["keys"]),
            "compose": compose_for(e["notebook"], root),
        }
        for e in sorted(entries, key=lambda e: e["notebook"])
    ]


def split(items: list[dict]) -> dict[str, list[dict]]:
    """The items without keys ("plain") and the items that need API keys ("keyed")."""
    return {"plain": [i for i in items if not i["keys"]], "keyed": [i for i in items if i["keys"]]}


def pull_request_plan(items: list[dict]) -> tuple[dict[str, list[dict]], list[str]]:
    """A pull request runs no keyed item. Returns the plan and one notice per skipped item."""
    parts = split(items)
    notices = [
        f"Skipped {item['notebook']}: it needs {', '.join(item['keys'])}. Pull requests get no API keys, "
        "so recipes with keys run only on main, every week and on manual runs. Run it locally before you merge."
        for item in parts["keyed"]
    ]
    return {"plain": parts["plain"], "keyed": []}, notices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--changed-from", metavar="REF", help="pull request mode: never plans keyed items")
    group.add_argument("--all-pages", action="store_true", help="main: plans every ci item, keyed ones apart")
    args = parser.parse_args()

    root = ri.REPO_ROOT
    selected = [e for e in ri.page_entries(ri.load_index()) if e["verify"] == "ci"]
    if args.changed_from:
        result, notices = pull_request_plan(plan(changed_ci_entries(selected, args.changed_from, root), root))
        for line in notices:
            print(line, file=sys.stderr)
    else:
        result = split(plan(selected, root))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

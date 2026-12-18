"""Shared helpers for the recipes tooling: the index schema, git, paths and notebook reading.

Every script in .docs/scripts imports this module, so the schema lives in one place.
"""

from __future__ import annotations

import json
import posixpath
import subprocess
import sys
import tomllib
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPTS_DIR.parent
REPO_ROOT = DOCS_DIR.parent
INDEX_PATH = DOCS_DIR / "index.toml"
INDEX_REL = ".docs/index.toml"

GITHUB_REPO = "weaviate/recipes"
GITHUB_BASE = f"https://github.com/{GITHUB_REPO}"
COLAB_BASE = f"https://colab.research.google.com/github/{GITHUB_REPO}"

# --- Schema ---------------------------------------------------------------

DOCS_VALUES = ("page", "link-ready")
SECTIONS = ("weaviate", "query-agent")
GROUPS = ("search", "rag", "agents", "ingest", "operate", "evaluate")
VERIFY_VALUES = ("ci", "manual")
FIELDS = ("notebook", "title", "description", "docs", "section", "slug", "group", "tags", "verify", "keys", "colab")
PAGE_REQUIRED = ("description", "section", "slug", "group")

# Secrets the CI workflows can pass to a notebook. A ci notebook may only declare these.
CI_KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "COHERE_API_KEY",
    "JINAAI_API_KEY",
    "WEAVIATE_URL",
    "WEAVIATE_API_KEY",
)

# Sidebar each section's generated pages display (the sidebar that holds the section's landing).
DISPLAYED_SIDEBAR = {
    "weaviate": "othersSidebar",
    "query-agent": "agentsSidebar",
}

# Notebooks under these folders are not recipes.
EXCLUDED_DIRS = ("templates/",)

# --- Loading --------------------------------------------------------------


def load_index(path: Path = INDEX_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def entries(index: dict) -> list[dict]:
    """Recipe entries with defaults applied."""
    out = []
    for raw in index.get("recipe", []):
        e = dict(raw)
        e.setdefault("verify", "manual")
        e.setdefault("tags", [])
        e.setdefault("keys", [])
        e.setdefault("colab", True)
        out.append(e)
    return out


def page_entries(index: dict) -> list[dict]:
    return [e for e in entries(index) if e.get("docs") == "page"]


def repo_path(path: str, root: Path = REPO_ROOT) -> str:
    """A notebook path from the command line as a repo-relative POSIX path (`./a` and `/abs/a` work)."""
    p = Path(path)
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(root.resolve())
        except ValueError:
            die(f"{path} is not inside the repo {root}")
    return posixpath.normpath(p.as_posix())


def list_notebooks(root: Path = REPO_ROOT) -> list[str]:
    """Repo-relative paths of every notebook (tracked or untracked, not ignored), sorted."""
    out = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "*.ipynb")
    paths = {p for p in out.splitlines() if p and (root / p).exists() and ".ipynb_checkpoints" not in p}
    return sorted(p for p in paths if not p.startswith(EXCLUDED_DIRS))


# --- Git ------------------------------------------------------------------


def git(root: Path, *args: str) -> str:
    """Output of a git command. Exits with git's error when it fails."""
    # Without core.quotePath=false git prints a non-ASCII path quoted and octal-escaped.
    cmd = ["git", "-C", str(root), "-c", "core.quotePath=false", *args]
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        die(f"git {' '.join(args)} failed: {getattr(exc, 'stderr', '') or exc}".strip())


def notebook_sha(notebook: str, root: Path = REPO_ROOT) -> str:
    """Full sha of the last commit that changed the notebook, else HEAD (an uncommitted notebook)."""
    return git(root, "log", "-1", "--format=%H", "--", notebook).strip() or git(root, "rev-parse", "HEAD").strip()


def index_at(ref: str, root: Path = REPO_ROOT) -> list[dict]:
    """The raw [[recipe]] tables of the index at REF. Empty when it is missing or does not parse."""
    old = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{INDEX_REL}"], capture_output=True, text=True)
    try:
        raw = tomllib.loads(old.stdout).get("recipe", []) if old.returncode == 0 else []
    except tomllib.TOMLDecodeError:
        raw = []
    return [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []


def affected_notebooks(ref: str, root: Path = REPO_ROOT) -> list[str]:
    """Notebooks to check strictly since REF.

    A notebook counts when its .ipynb changed, or its index entry is new or has another
    `docs` or `verify` value than the index at REF (missing or older schema: all count).
    """
    changed = set(git(root, "diff", "--name-only", "--diff-filter=ACMR", f"{ref}...HEAD", "--", "*.ipynb").splitlines())
    before = {r.get("notebook"): (r.get("docs"), r.get("verify", "manual")) for r in index_at(ref, root)}
    for e in entries(load_index(root / INDEX_REL)):
        if before.get(e["notebook"]) != (e.get("docs"), e["verify"]) and (root / e["notebook"]).is_file():
            changed.add(e["notebook"])
    return sorted(p for p in changed if not p.startswith(EXCLUDED_DIRS))


# --- Notebooks ------------------------------------------------------------


def read_notebook(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    sys.exit(code)

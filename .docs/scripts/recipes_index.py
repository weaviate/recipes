"""Shared helpers for the recipes tooling: the index schema, git, paths and notebook reading.

Every script in .docs/scripts imports this module, so the schema lives in one place.
"""

from __future__ import annotations

import json
import posixpath
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPTS_DIR.parent
REPO_ROOT = DOCS_DIR.parent
INDEX_PATH = DOCS_DIR / "index.toml"
INDEX_REL = ".docs/index.toml"

GITHUB_REPO = "weaviate/recipes"
GITHUB_BASE = f"https://github.com/{GITHUB_REPO}"
COLAB_BASE = f"https://colab.research.google.com/github/{GITHUB_REPO}"
DOCS_SITE = "https://docs.weaviate.io"
# The line in a notebook's first cell that points GitHub and Colab readers at its docs page.
# The converter drops it, so a page never links to itself.
DOCS_LINK_RE = re.compile(r"^[ \t]*Read this recipe in the \[Weaviate docs\]\((?P<url>[^)\s]*)\)\.?[ \t]*$")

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


def page_route(entry: dict) -> str:
    """The docs URL path of a page entry, for example /weaviate/recipes/rbac."""
    return f"/{entry['section']}/recipes/{entry['slug']}"


def page_url(entry: dict) -> str:
    return DOCS_SITE + page_route(entry)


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


def notebook_commit(notebook: str, root: Path = REPO_ROOT) -> tuple[str, str]:
    """Full sha and UTC committer date (YYYY-MM-DD) of the last commit that changed the notebook.

    An uncommitted notebook gets HEAD's.
    """
    out = git(root, "log", "-1", "--format=%H %ct", "--", notebook).strip() or git(root, "log", "-1", "--format=%H %ct", "HEAD").strip()
    sha, ts = out.split()
    return sha, datetime.fromtimestamp(int(ts), timezone.utc).date().isoformat()


def notebook_sha(notebook: str, root: Path = REPO_ROOT) -> str:
    return notebook_commit(notebook, root)[0]


def index_at(ref: str, root: Path = REPO_ROOT) -> list[dict]:
    """The raw [[recipe]] tables of the index at REF. Empty when it is missing or does not parse."""
    old = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{INDEX_REL}"], capture_output=True, text=True)
    try:
        raw = tomllib.loads(old.stdout).get("recipe", []) if old.returncode == 0 else []
    except tomllib.TOMLDecodeError:
        raw = []
    return [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []


# Index fields the notebook lint reads. A change to one of them re-lints the notebook.
LINTED_FIELDS = ("docs", "verify", "keys", "title", "description", "section", "slug")
# The defaults entries() applies, so a raw table at REF compares equal to its loaded entry.
LINTED_DEFAULTS = {"verify": "manual", "keys": []}


def lint_key(raw: dict) -> tuple:
    return tuple(raw.get(f, LINTED_DEFAULTS.get(f)) for f in LINTED_FIELDS)


def affected_notebooks(ref: str, root: Path = REPO_ROOT) -> list[str]:
    """Notebooks to check strictly since REF.

    A notebook counts when its .ipynb changed, or its index entry is new or has another value
    for a field the lint reads (LINTED_FIELDS) than the index at REF (missing or older schema: all count).
    """
    changed = set(git(root, "diff", "--name-only", "--diff-filter=ACMR", f"{ref}...HEAD", "--", "*.ipynb").splitlines())
    before = {r.get("notebook"): lint_key(r) for r in index_at(ref, root)}
    for e in entries(load_index(root / INDEX_REL)):
        if before.get(e["notebook"]) != lint_key(e) and (root / e["notebook"]).is_file():
            changed.add(e["notebook"])
    return sorted(p for p in changed if not p.startswith(EXCLUDED_DIRS))


# Scripts that decide what the strict lint reports. A change to one lints every docs page strictly.
LINT_INPUTS = (
    ".docs/scripts/lint_notebooks.py",
    ".docs/scripts/recipes_index.py",
    ".docs/scripts/notebook_converter.py",
)


def strict_lint_notebooks(ref: str, root: Path = REPO_ROOT) -> list[str]:
    """Notebooks the strict lint checks since REF: affected_notebooks, plus every docs page
    when a file in LINT_INPUTS changed, so a new rule cannot merge while a page breaks it."""
    targets = set(affected_notebooks(ref, root))
    if set(git(root, "diff", "--name-only", f"{ref}...HEAD", "--", *LINT_INPUTS).splitlines()):
        targets |= {e["notebook"] for e in page_entries(load_index(root / INDEX_REL)) if (root / e["notebook"]).is_file()}
    return sorted(targets)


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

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
FIELDS = ("notebook", "title", "description", "docs", "section", "slug", "group", "tags", "verify", "keys", "owner")
PAGE_REQUIRED = ("description", "section", "slug", "group")
# Slugs are URL path segments. `index` would collide with the section landing page.
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RESERVED_SLUGS = ("index",)


def slug_problem(slug: str) -> str | None:
    """Why a slug is not allowed, or None when it is fine."""
    if not SLUG_RE.match(slug):
        return "may only use lowercase letters, digits, '_' and '-', and must start with a letter or digit"
    if slug in RESERVED_SLUGS:
        return "is reserved for the section landing page"
    return None


# Secrets the CI workflows can pass to a notebook. A ci notebook may only declare these.
CI_KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "COHERE_API_KEY",
    "JINAAI_API_KEY",
    "WEAVIATE_URL",
    "WEAVIATE_API_KEY",
)

# Older notebooks read the Weaviate Cloud credentials under other names.
# The index records the canonical name and CI exports the aliases with the same value.
KEY_ALIASES = {
    "WCD_URL": "WEAVIATE_URL",
    "WCD_CLUSTER_URL": "WEAVIATE_URL",
    "WCS_URL": "WEAVIATE_URL",
    "WCS_CLUSTER_URL": "WEAVIATE_URL",
    "WEAVIATE_CLUSTER_URL": "WEAVIATE_URL",
    "WEAVIATE_REST_ENDPOINT": "WEAVIATE_URL",
    "WCD_API_KEY": "WEAVIATE_API_KEY",
    "WCD_CLUSTER_KEY": "WEAVIATE_API_KEY",
    "WCD_AUTH_KEY": "WEAVIATE_API_KEY",
    "WCS_API_KEY": "WEAVIATE_API_KEY",
    "WEAVIATE_ADMIN_KEY": "WEAVIATE_API_KEY",
    "WEAVIATE_KEY": "WEAVIATE_API_KEY",
    "JINA_API_KEY": "JINAAI_API_KEY",
    "CO_API_KEY": "COHERE_API_KEY",
}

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
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        die(f"git {' '.join(args)} failed: {getattr(exc, 'stderr', '') or exc}".strip())


def notebook_sha(notebook: str, root: Path = REPO_ROOT) -> str:
    """Full sha of the last commit that changed the notebook, else HEAD (an uncommitted notebook)."""
    return git(root, "log", "-1", "--format=%H", "--", notebook).strip() or git(root, "rev-parse", "HEAD").strip()


def affected_notebooks(ref: str, root: Path = REPO_ROOT) -> list[str]:
    """Notebooks to check strictly since REF.

    A notebook counts when its .ipynb changed, or its index entry is new or has another
    `docs` or `verify` value than the index at REF (missing or older schema: all count).
    """
    changed = set(git(root, "diff", "--name-only", "--diff-filter=ACMR", f"{ref}...HEAD", "--", "*.ipynb").splitlines())
    old = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{INDEX_REL}"], capture_output=True, text=True)
    try:
        old_raw = tomllib.loads(old.stdout).get("recipe", []) if old.returncode == 0 else []
    except tomllib.TOMLDecodeError:
        old_raw = []
    before = {r.get("notebook"): (r.get("docs"), r.get("verify", "manual")) for r in old_raw if isinstance(r, dict)}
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


def code_sources(nb: dict) -> list[tuple[int, str]]:
    return [(i, cell_source(c)) for i, c in enumerate(nb.get("cells", [])) if c.get("cell_type") == "code"]


FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


def fenced_lines(lines: list[str]) -> tuple[list[bool], str | None]:
    """For each markdown line, whether it is in a code fence (delimiters included).

    Also returns the fence still open after the last line, or None.
    """
    flags: list[bool] = []
    open_fence: str | None = None
    for line in lines:
        s = line.strip()
        if open_fence is None:
            m = FENCE_RE.match(s)
            open_fence = m.group(1) if m else None
            flags.append(bool(m))
        else:
            flags.append(True)
            if len(s) >= len(open_fence) and set(s) == {open_fence[0]}:
                open_fence = None
    return flags, open_fence


def die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    sys.exit(code)

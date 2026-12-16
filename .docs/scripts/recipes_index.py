"""Shared helpers for the recipes tooling: the index schema, notebook discovery and scanning.

Every script in .docs/scripts imports this module, so the schema lives in one place.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPTS_DIR.parent
REPO_ROOT = DOCS_DIR.parent
INDEX_PATH = DOCS_DIR / "index.toml"

GITHUB_REPO = "weaviate/recipes"
GITHUB_BASE = f"https://github.com/{GITHUB_REPO}"
COLAB_BASE = f"https://colab.research.google.com/github/{GITHUB_REPO}"

# --- Schema ---------------------------------------------------------------

DOCS_VALUES = ("page", "link-ready", "repo-only")
SECTIONS = ("weaviate", "query-agent")
GROUPS = ("search", "rag", "agents", "ingest", "operate", "evaluate")
VERIFY_VALUES = ("ci", "manual")
FIELDS = (
    "notebook",
    "title",
    "description",
    "docs",
    "section",
    "slug",
    "group",
    "tags",
    "verify",
    "keys",
    "min_weaviate",
    "owner",
)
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

# Notebooks under these folders are not recipes and need no index entry.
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
        e.setdefault("docs", "repo-only")
        e.setdefault("verify", "manual")
        e.setdefault("tags", [])
        e.setdefault("keys", [])
        out.append(e)
    return out


def page_entries(index: dict) -> list[dict]:
    return [e for e in entries(index) if e["docs"] == "page"]


def list_notebooks(root: Path = REPO_ROOT) -> list[str]:
    """Repo-relative paths of every notebook, sorted. Uses git when available."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "*.ipynb"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        paths = {p for p in out.splitlines() if p and (root / p).exists()}
    except (OSError, subprocess.CalledProcessError):
        paths = {p.relative_to(root).as_posix() for p in root.rglob("*.ipynb")}
    paths = {p for p in paths if ".ipynb_checkpoints" not in p}
    return sorted(p for p in paths if not p.startswith(EXCLUDED_DIRS))


def git_head_sha(root: Path = REPO_ROOT) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "0" * 40


def notebook_sha(notebook: str, root: Path = REPO_ROOT) -> str:
    """Full sha of the last commit that changed the notebook, else HEAD (an uncommitted notebook)."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "log", "-1", "--format=%H", "--", notebook],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = ""
    return sha or git_head_sha(root)


# --- Notebook scanning ----------------------------------------------------


def read_notebook(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def code_sources(nb: dict) -> list[tuple[int, str]]:
    return [(i, cell_source(c)) for i, c in enumerate(nb.get("cells", [])) if c.get("cell_type") == "code"]


GENERIC_HEADINGS = {"setup", "dependencies", "introduction", "overview", "prerequisites", "install", "installation"}


def first_heading(nb: dict) -> str | None:
    """The first H1 in the notebook's markdown, else the first heading of any level."""
    headings = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "markdown":
            continue
        for line in cell_source(c).splitlines():
            m = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if m:
                headings.append((len(m.group(1)), clean_heading(m.group(2))))
    for level, text in headings:
        if level == 1 and text:
            return text
    return headings[0][1] if headings and headings[0][1] else None


def notebook_title(nb: dict, path: str) -> str:
    """Title for an index entry: first heading, or the file name when the heading is generic."""
    heading = first_heading(nb)
    if heading and heading.lower().strip(" :") not in GENERIC_HEADINGS:
        return heading
    return Path(path).stem.replace("_", " ").replace("-", " ")


def clean_heading(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)  # inline HTML
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


ENV_PATTERNS = (
    re.compile(r"""os\.environ\s*\[\s*["']([A-Z][A-Z0-9_]+)["']\s*\]"""),
    re.compile(r"""os\.environ\.get\(\s*["']([A-Z][A-Z0-9_]+)["']"""),
    re.compile(r"""os\.getenv\(\s*["']([A-Z][A-Z0-9_]+)["']"""),
    re.compile(r"""userdata\.get\(\s*["']([A-Z][A-Z0-9_]+)["']"""),
    re.compile(r"""["']([A-Z][A-Z0-9_]+)["']\s+(?:not\s+)?in\s+os\.environ"""),
)
KEYLIKE = re.compile(r"(KEY|TOKEN|SECRET|_URL|ENDPOINT|PASSWORD)$|API")
# SDK clients that read their key from the environment without naming it in code.
IMPLICIT_KEYS = (
    (re.compile(r"\bAnthropic\(\s*\)"), "ANTHROPIC_API_KEY"),
    (re.compile(r"\bOpenAI\(\s*\)"), "OPENAI_API_KEY"),
    (re.compile(r"\bcohere\.ClientV?2?\(\s*\)"), "COHERE_API_KEY"),
)


def env_keys(nb: dict) -> list[str]:
    """Credential-like env var names a notebook reads, mapped to canonical CI names."""
    found = set()
    for _, src in code_sources(nb):
        for line in src.splitlines():
            if line.lstrip().startswith("#"):
                continue
            for pat in ENV_PATTERNS:
                for name in pat.findall(line):
                    if KEYLIKE.search(name):
                        found.add(KEY_ALIASES.get(name, name))
            for pat, name in IMPLICIT_KEYS:
                if pat.search(line):
                    found.add(name)
    return sorted(found)


def die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    sys.exit(code)

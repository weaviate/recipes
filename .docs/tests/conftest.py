import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# 1x1 transparent PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src, outputs=None):
    return {"cell_type": "code", "metadata": {}, "execution_count": 1, "source": src, "outputs": outputs or []}


def write_nb(path: Path, cells):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    """A tiny recipes repo with two notebooks and a figure."""
    root = tmp_path / "recipes"
    (root / "feat" / "figures").mkdir(parents=True)
    (root / "feat" / "figures" / "diagram.png").write_bytes(PNG)
    write_nb(
        root / "feat" / "one.ipynb",
        [
            md("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/feat/one.ipynb)\n\n# One recipe\n\nIntro text."),
            md("![Diagram](./figures/diagram.png)"),
            code("import sqlite3\nconn = sqlite3.connect(':memory:')\nconn",
                 [{"output_type": "execute_result", "execution_count": 1, "metadata": {},
                   "data": {"text/plain": "<sqlite3.Connection object at 0x7f00>"}}]),
        ],
    )
    write_nb(root / "feat" / "two.ipynb", [md("# Two recipe\n"), code("print('hi')")])
    return root


def page_entry(notebook="feat/one.ipynb", slug="one", **kw):
    e = {
        "notebook": notebook,
        "title": "One recipe",
        "description": "Does one thing.",
        "docs": "page",
        "section": "weaviate",
        "slug": slug,
        "group": "search",
        "tags": ["Search"],
        "verify": "ci",
        "keys": [],
        "owner": "dudanogueira",
    }
    e.update(kw)
    return e


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def git_repo(repo):
    """The tiny repo as a git repo: commit 1 has both notebooks and an index, commit 2 changes two.ipynb."""
    (repo / ".docs").mkdir()
    (repo / ".docs" / "index.toml").write_text(
        '[[recipe]]\nnotebook = "feat/one.ipynb"\ntitle = "One"\n\n'
        '[[recipe]]\nnotebook = "feat/two.ipynb"\ntitle = "Two"\n'
    )
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one")
    write_nb(repo / "feat" / "two.ipynb", [md("# Two recipe, edited\n")])
    git(repo, "commit", "-q", "-am", "two")
    return repo

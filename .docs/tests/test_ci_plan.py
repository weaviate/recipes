import pytest
from conftest import git, page_entry, write_nb

from ci_plan import changed_ci_entries
from recipes_index import entries, load_index


def toml_entry(e):
    lines = ["[[recipe]]"]
    for k, v in e.items():
        lines.append(f"{k} = {v!r}".replace("'", '"'))
    return "\n".join(lines) + "\n"


@pytest.fixture
def ci_repo(repo):
    """Two ci pages: feat/one.ipynb uses the shared compose file, other/two.ipynb has its own."""
    write_nb(repo / "other" / "two.ipynb", [])
    (repo / "feat" / "data.csv").write_text("a\n")
    (repo / "other" / "compose.yml").write_text("services: {}\n")
    (repo / "shared").mkdir()
    (repo / "shared" / "data.csv").write_text("a\n")
    (repo / ".docs").mkdir()
    (repo / ".docs" / "requirements.txt").write_text("papermill\n")
    (repo / ".docs" / "index.toml").write_text(
        toml_entry(page_entry()) + toml_entry(page_entry(notebook="other/two.ipynb", slug="two")))
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def selected(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    ci = [e for e in entries(load_index(repo / ".docs" / "index.toml")) if e.get("verify") == "ci"]
    return [e["notebook"] for e in changed_ci_entries(ci, "main", repo)]


@pytest.mark.parametrize("change, expected", [
    (lambda r: None, []),
    (lambda r: (r / "shared" / "data.csv").write_text("b\n"), []),
    (lambda r: (r / "feat" / "figures" / "diagram.png").write_bytes(b"x"), ["feat/one.ipynb"]),
    (lambda r: (r / "other" / "compose.yml").write_text("services: {x: {}}\n"), ["other/two.ipynb"]),
    (lambda r: ((r / "weaviate-features" / "_docker").mkdir(parents=True),
                (r / "weaviate-features" / "_docker" / "docker-compose-apis.yml").write_text("x\n")), ["feat/one.ipynb"]),
    (lambda r: (r / ".docs" / "requirements.txt").write_text("papermill==2\n"), ["feat/one.ipynb", "other/two.ipynb"]),
    (lambda r: (r / ".docs" / "index.toml").write_text(
        '["OPENAI_API_KEY"]'.join((r / ".docs" / "index.toml").read_text().rsplit("[]", 1))), ["other/two.ipynb"]),
    (lambda r: git(r, "mv", "feat/data.csv", "shared/moved.csv"), ["feat/one.ipynb"]),
], ids=["nothing", "file-outside-ci-folders", "file-in-folder", "own-compose", "shared-compose", "shared-input",
        "index-keys", "file-moved-out-of-folder"])
def test_changed_ci_entries(ci_repo, change, expected):
    git(ci_repo, "checkout", "-q", "-b", "pr")
    change(ci_repo)
    assert selected(ci_repo) == expected

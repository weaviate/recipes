import json

import pytest
from conftest import git, page_entry, write_nb

from ci_plan import changed_ci_entries, plan, pull_request_plan, split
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


# --- Keyed items: main only -------------------------------------------------

ITEMS = [
    {"notebook": "a.ipynb", "artifact": "weaviate-a", "keys": [], "compose": "c.yml"},
    {"notebook": "b.ipynb", "artifact": "weaviate-b", "keys": ["OPENAI_API_KEY", "WEAVIATE_URL"], "compose": "c.yml"},
]


def test_a_keyed_item_lands_only_in_the_keyed_plan():
    parts = split(ITEMS)
    assert parts == {"plain": [ITEMS[0]], "keyed": [ITEMS[1]]}
    assert json.loads(json.dumps(parts)) == parts


def test_pull_requests_never_plan_keyed_items():
    parts, notices = pull_request_plan(ITEMS)
    assert parts == {"plain": [ITEMS[0]], "keyed": []}
    assert notices == [
        "Skipped b.ipynb: it needs OPENAI_API_KEY, WEAVIATE_URL. Pull requests get no API keys, "
        "so recipes with keys run only on main, every week and on manual runs. Run it locally before you merge."
    ]
    assert pull_request_plan([ITEMS[0]]) == ({"plain": [ITEMS[0]], "keyed": []}, [])


def test_a_changed_keyed_ci_entry_is_planned_on_main_but_not_on_pull_requests(ci_repo):
    git(ci_repo, "checkout", "-q", "-b", "pr")
    index = ci_repo / ".docs" / "index.toml"
    index.write_text('["OPENAI_API_KEY"]'.join(index.read_text().rsplit("[]", 1)))
    git(ci_repo, "add", "-A")
    git(ci_repo, "commit", "-q", "-m", "keys")
    ci = [e for e in entries(load_index(index)) if e.get("verify") == "ci"]

    parts, notices = pull_request_plan(plan(changed_ci_entries(ci, "main", ci_repo), ci_repo))
    assert parts == {"plain": [], "keyed": []}
    assert len(notices) == 1 and notices[0].startswith("Skipped other/two.ipynb: it needs OPENAI_API_KEY.")

    main = split(plan(ci, ci_repo))
    assert [i["notebook"] for i in main["plain"]] == ["feat/one.ipynb"]
    assert [(i["notebook"], i["keys"], i["compose"]) for i in main["keyed"]] == [
        ("other/two.ipynb", ["OPENAI_API_KEY"], "other/compose.yml")]

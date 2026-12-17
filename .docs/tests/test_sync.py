import json

import pytest
from conftest import git, md, page_entry, write_nb

from notebook_converter import MARKER_PREFIX
from sync_docs import SyncError, sync

GITHUB = "https://github.com/weaviate/recipes/blob"
PAGE = "docs/weaviate/recipes/one.mdx"


def index(*entries):
    return {"recipe": list(entries)}


def two(**kw):
    return page_entry(notebook="feat/two.ipynb", slug="two", title="Two", **kw)


def read_json(docs, name):
    return json.loads((docs / "src/data" / name).read_text())


def files(docs):
    return {p.relative_to(docs).as_posix(): p.read_bytes() for p in sorted(docs.rglob("*")) if p.is_file()}


def sha_of(repo, notebook="feat/one.ipynb"):
    return git(repo, "log", "-1", "--format=%H", "--", notebook)


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    return d


def test_fresh_sync_writes_page_images_catalogue(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sha = sha_of(git_repo)
    assert f"weaviate/recipes@{sha} feat/one.ipynb" in (docs / PAGE).read_text()
    assert (docs / "static/img/recipes/weaviate/one/diagram.png").is_file()
    assert read_json(docs, "recipes.json") == [{
        "slug": "one", "section": "weaviate", "title": "One recipe", "description": "Does one thing.",
        "group": "search", "tags": ["Search"], "verify": "ci", "notebook": "feat/one.ipynb",
        "github_url": f"{GITHUB}/{sha}/feat/one.ipynb",
        "colab_url": f"https://colab.research.google.com/github/weaviate/recipes/blob/{sha}/feat/one.ipynb",
        "source_sha": sha, "tested": None,
    }]
    assert not (docs / "src/data/recipes-redirects.json").exists()


def test_second_run_changes_no_file(git_repo, docs):
    stamp = {"weaviate": "1.41.3", "client": "4.25.1", "date": "2026-12-16"}
    sync(docs, index(page_entry(), two()), {"weaviate/one": stamp}, git_repo)
    sync(docs, index(page_entry()), {}, git_repo)  # removes two, so there is a redirect too
    before = files(docs)
    sync(docs, index(page_entry()), {}, git_repo)
    assert files(docs) == before


@pytest.mark.parametrize("ext", [".md", ".mdx"])
def test_hand_written_file_at_a_slug_is_refused_before_anything_changes(git_repo, docs, ext):
    sync(docs, index(two()), {}, git_repo)
    hand = docs / "docs/weaviate/recipes" / f"one{ext}"
    hand.write_text("---\ntitle: old\n---\nHand copy.\n")
    before = files(docs)
    with pytest.raises(SyncError, match=f"docs/weaviate/recipes/one{ext}"):
        sync(docs, index(page_entry()), {}, git_repo)
    assert files(docs) == before


def test_other_hand_written_pages_are_untouched(git_repo, docs):
    other = docs / "docs/query-agent/recipes/query-agent-vs-diy.md"
    other.parent.mkdir(parents=True)
    other.write_text("Hand written.\n")
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(), {}, git_repo)
    assert other.read_text() == "Hand written.\n"


def test_removal_deletes_page_and_images_and_redirects_to_github(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(), {}, git_repo)
    assert not (docs / PAGE).exists() and not (docs / "static/img/recipes/weaviate/one").exists()
    assert read_json(docs, "recipes.json") == []
    rule = {"from": "/weaviate/recipes/one", "to": f"{GITHUB}/main/feat/one.ipynb",
            "notebook": "feat/one.ipynb", "sha": sha_of(git_repo)}
    assert read_json(docs, "recipes-redirects.json") == [rule]
    sync(docs, index(), {}, git_repo)
    assert read_json(docs, "recipes-redirects.json") == [rule]


def test_old_generated_md_page_is_removed(git_repo, docs):
    old = docs / "docs/weaviate/recipes/one.md"
    old.parent.mkdir(parents=True)
    old.write_text("{/* " + MARKER_PREFIX + "b" * 40 + " feat/one.ipynb. Do not edit here: edit the notebook. */}\n")
    sync(docs, index(page_entry()), {}, git_repo)
    assert not old.exists() and (docs / PAGE).is_file()


def test_rename_twice_then_remove(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(page_entry(slug="one-b")), {}, git_repo)
    sync(docs, index(page_entry(slug="one-c")), {}, git_repo)
    rules = read_json(docs, "recipes-redirects.json")
    assert [(r["from"], r["to"]) for r in rules] == [
        ("/weaviate/recipes/one", "/weaviate/recipes/one-c"),
        ("/weaviate/recipes/one-b", "/weaviate/recipes/one-c"),
    ]
    sync(docs, index(), {}, git_repo)
    rules = read_json(docs, "recipes-redirects.json")
    assert [r["from"] for r in rules] == ["/weaviate/recipes/one", "/weaviate/recipes/one-b", "/weaviate/recipes/one-c"]
    assert {r["to"] for r in rules} == {f"{GITHUB}/main/feat/one.ipynb"}


def test_redirect_follows_its_notebook_when_another_takes_the_page(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(page_entry(slug="two")), {}, git_repo)
    sync(docs, index(page_entry(slug="three"), page_entry(notebook="feat/two.ipynb", slug="two", title="Two")),
         {}, git_repo)
    rules = read_json(docs, "recipes-redirects.json")
    assert [(r["from"], r["to"]) for r in rules] == [("/weaviate/recipes/one", "/weaviate/recipes/three")]


def test_redirect_keeps_its_page_when_the_notebook_file_is_renamed(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(page_entry(slug="one-b")), {}, git_repo)
    sync(docs, index(page_entry(notebook="feat/two.ipynb", slug="one-b")), {}, git_repo)
    rules = read_json(docs, "recipes-redirects.json")
    assert [(r["from"], r["to"]) for r in rules] == [("/weaviate/recipes/one", "/weaviate/recipes/one-b")]


def test_deleted_notebook_redirects_to_its_pinned_commit(git_repo, docs):
    sync(docs, index(page_entry(), two()), {}, git_repo)
    sync(docs, index(page_entry(slug="one-b"), two()), {}, git_repo)
    (git_repo / "feat/one.ipynb").unlink()
    sync(docs, index(two()), {}, git_repo)
    pinned = f"{GITHUB}/{sha_of(git_repo)}/feat/one.ipynb"
    assert [r["to"] for r in read_json(docs, "recipes-redirects.json")] == [pinned, pinned]


def test_repromoted_page_drops_its_redirect_and_keeps_hand_written_rules(git_repo, docs):
    hand_rule = {"from": "/query-agent/recipes/old-vs", "to": "/query-agent/recipes/gone"}
    (docs / "src/data").mkdir(parents=True)
    (docs / "src/data/recipes-redirects.json").write_text(json.dumps([hand_rule]))
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(), {}, git_repo)
    assert len(read_json(docs, "recipes-redirects.json")) == 2
    sync(docs, index(page_entry()), {}, git_repo)
    assert read_json(docs, "recipes-redirects.json") == [hand_rule]


def test_tested_stamp_is_kept_only_for_the_same_notebook_commit(git_repo, docs):
    stamp = {"weaviate": "1.41.3", "client": "4.25.1", "date": "2026-12-16"}
    sync(docs, index(page_entry()), {"weaviate/one": stamp}, git_repo)
    sync(docs, index(page_entry()), {}, git_repo)
    assert read_json(docs, "recipes.json")[0]["tested"] == stamp

    write_nb(git_repo / "feat/one.ipynb", [md("# One recipe, edited\n")])
    git(git_repo, "commit", "-q", "-am", "edit one")
    sync(docs, index(page_entry()), {}, git_repo)
    assert read_json(docs, "recipes.json")[0]["tested"] is None

    newer = dict(stamp, date="2026-12-23")
    sync(docs, index(page_entry()), {"weaviate/one": newer}, git_repo)
    assert read_json(docs, "recipes.json")[0]["tested"] == newer


@pytest.mark.parametrize("bad", [
    {"weaviate/one": {"weaviate": "1.41.3"}},
    {"weaviate/one": {"weaviate": "1.41.3", "client": None, "date": "2026-12-16"}},
    {"weaviate/one": "1.41.3"},
    [],
])
def test_malformed_tested_is_refused(git_repo, docs, bad):
    with pytest.raises(SyncError, match="tested-json"):
        sync(docs, index(page_entry()), bad, git_repo)
    assert files(docs) == {}


def test_invalid_index_is_refused(git_repo, docs):
    with pytest.raises(SyncError, match="index.toml is invalid"):
        sync(docs, index(page_entry(slug="../escape")), {}, git_repo)
    assert files(docs) == {}

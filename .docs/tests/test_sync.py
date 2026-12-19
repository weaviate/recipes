import json
import os
import subprocess
import tomllib
from datetime import datetime, timezone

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


def redirects(docs):
    data = tomllib.loads((docs / "netlify.toml").read_text())
    return [(r["from"], r["to"], r["status"]) for r in data.get("redirects", [])]


def files(docs):
    return {p.relative_to(docs).as_posix(): p.read_bytes() for p in sorted(docs.rglob("*")) if p.is_file()}


def sha_of(repo, notebook="feat/one.ipynb"):
    return git(repo, "log", "-1", "--format=%H", "--", notebook)


def updated_of(repo, notebook="feat/one.ipynb"):
    ts = int(git(repo, "log", "-1", "--format=%ct", "--", notebook))
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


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
        "group": "search", "tags": ["Search"], "verify": "ci", "notebook": "feat/one.ipynb", "colab": True,
        "github_url": f"{GITHUB}/{sha}/feat/one.ipynb",
        "colab_url": f"https://colab.research.google.com/github/weaviate/recipes/blob/{sha}/feat/one.ipynb",
        "source_sha": sha, "updated": updated_of(git_repo), "tested": None,
    }]
    assert not (docs / "netlify.toml").exists()


def test_colab_flag_goes_into_the_catalogue(git_repo, docs):
    sync(docs, index(page_entry(colab=False), two()), {}, git_repo)
    assert {r["slug"]: r["colab"] for r in read_json(docs, "recipes.json")} == {"one": False, "two": True}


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


def test_removal_deletes_page_and_images_and_redirects_to_the_pinned_notebook(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(), {}, git_repo)
    assert not (docs / PAGE).exists() and not (docs / "static/img/recipes/weaviate/one").exists()
    assert read_json(docs, "recipes.json") == []
    rule = ("/weaviate/recipes/one", f"{GITHUB}/{sha_of(git_repo)}/feat/one.ipynb", 301)
    assert redirects(docs) == [rule]


def test_old_generated_md_page_is_removed(git_repo, docs):
    old = docs / "docs/weaviate/recipes/one.md"
    old.parent.mkdir(parents=True)
    old.write_text("{/* " + MARKER_PREFIX + "b" * 40 + " feat/one.ipynb. Do not edit here: edit the notebook. */}\n")
    sync(docs, index(page_entry()), {}, git_repo)
    assert not old.exists() and (docs / PAGE).is_file()


def test_slug_change_redirects_to_the_new_page(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(page_entry(slug="one-b")), {}, git_repo)
    assert redirects(docs) == [("/weaviate/recipes/one", "/weaviate/recipes/one-b", 301)]


def test_existing_from_is_not_duplicated(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    # Other spacing, quotes and key order than the sync writes, so only a TOML parse finds it.
    toml = "[[redirects]]\n  status=302\n  from='/weaviate/recipes/one'\n  to='/elsewhere'\n"
    (docs / "netlify.toml").write_text(toml)
    sync(docs, index(), {}, git_repo)
    assert (docs / "netlify.toml").read_text() == toml


@pytest.mark.parametrize("tail", ["status = 302\n", "status = 302", "status = 302\n\n\n"])
def test_existing_netlify_toml_is_kept_byte_for_byte(git_repo, docs, tail):
    sync(docs, index(page_entry()), {}, git_repo)
    before = ('[build]\n  publish = "build"  # comment\n\n## Last rule\n'
              '[[redirects]]\nfrom = "/e/*"\nto   = "/errors"\n' + tail).encode()
    (docs / "netlify.toml").write_bytes(before)
    sync(docs, index(), {}, git_repo)
    after = (docs / "netlify.toml").read_bytes()
    assert after.startswith(before) and after.endswith(b"301\n")
    assert redirects(docs) == [("/e/*", "/errors", 302),
                               ("/weaviate/recipes/one", f"{GITHUB}/{sha_of(git_repo)}/feat/one.ipynb", 301)]


def test_no_removal_leaves_netlify_toml_untouched(git_repo, docs):
    toml = docs / "netlify.toml"
    toml.write_text("# hand written\n")
    stat = toml.stat()
    sync(docs, index(page_entry()), {}, git_repo)
    sync(docs, index(page_entry()), {}, git_repo)
    assert toml.read_text() == "# hand written\n" and toml.stat().st_mtime_ns == stat.st_mtime_ns


def test_unparsable_netlify_toml_is_refused_before_anything_changes(git_repo, docs):
    sync(docs, index(page_entry()), {}, git_repo)
    (docs / "netlify.toml").write_text("[[redirects]\n")
    before = files(docs)
    with pytest.raises(SyncError, match="netlify.toml does not parse"):
        sync(docs, index(), {}, git_repo)
    assert files(docs) == before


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


def test_updated_is_the_utc_date_of_the_notebook_commit(git_repo, docs):
    # Late on 16 December in New York is 17 December in UTC.
    write_nb(git_repo / "feat/one.ipynb", [md("# One recipe, edited\n")])
    env = {**os.environ, "GIT_COMMITTER_DATE": "2026-12-16T23:30:00-05:00", "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00"}
    subprocess.run(["git", "-C", str(git_repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "commit", "-q", "-am", "edit one"], check=True, env=env)
    # A later commit that does not touch the notebook does not move its date.
    write_nb(git_repo / "feat/two.ipynb", [md("# Two recipe, edited again\n")])
    git(git_repo, "commit", "-q", "-am", "edit two")
    sync(docs, index(page_entry()), {}, git_repo)
    entry = read_json(docs, "recipes.json")[0]
    assert entry["updated"] == "2026-12-17"
    assert list(entry)[-3:] == ["source_sha", "updated", "tested"]
    assert "last_update" not in (docs / PAGE).read_text()

import json

import pytest
from conftest import page_entry

from notebook_converter import MARKER_PREFIX
from sync_docs import Sync, SyncError

SHA = "b" * 40
HEAD = "d" * 40


def index(*entries):
    return {"recipe": list(entries)}


def run(repo, docs, idx, adopt=False, tested=None, only=None, sha=SHA, head=HEAD, tested_base=None):
    # sha: what every notebook's last commit is. head: the recipes commit the sync runs at.
    s = Sync(docs, repo, head, page_sha=lambda nb: sha)
    s.run(idx, adopt, {} if tested is None else tested, only, tested_base)
    return s


def write_redirects(docs, rules):
    (docs / "src/data").mkdir(parents=True, exist_ok=True)
    (docs / "src/data/recipes-redirects.json").write_text(json.dumps(rules))


NB_ONE = "https://github.com/weaviate/recipes/blob/main/feat/one.ipynb"


def read_json(docs, rel):
    return json.loads((docs / rel).read_text())


def test_fresh_sync_writes_page_images_catalogue(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    s = run(repo, docs, index(page_entry()))
    assert "docs/weaviate/recipes/one.mdx" in s.created
    assert (docs / "static/img/recipes/weaviate/one/diagram.png").is_file()
    cat = read_json(docs, "src/data/recipes.json")
    assert cat == [{
        "slug": "one", "section": "weaviate", "title": "One recipe", "description": "Does one thing.",
        "group": "search", "tags": ["Search"], "verify": "ci", "notebook": "feat/one.ipynb",
        "github_url": f"https://github.com/weaviate/recipes/blob/{SHA}/feat/one.ipynb",
        "colab_url": f"https://colab.research.google.com/github/weaviate/recipes/blob/{SHA}/feat/one.ipynb",
        "source_sha": SHA, "tested": None,
    }]
    assert not (docs / "src/data/recipes-redirects.json").exists()
    assert read_json(docs, "src/data/recipes-sync.json") == {"source_sha": HEAD}


def test_second_run_changes_nothing(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    s = run(repo, docs, index(page_entry()))
    assert (s.created, s.updated, s.deleted) == ([], [], [])
    assert "no changes" in s.summary()


@pytest.mark.parametrize("ext", [".md", ".mdx"])
def test_hand_written_page_needs_adopt(repo, tmp_path, ext):
    docs = tmp_path / "docs"
    hand = docs / "docs/weaviate/recipes" / f"one{ext}"
    hand.parent.mkdir(parents=True)
    hand.write_text("---\ntitle: old\n---\nHand copy.\n")
    with pytest.raises(SyncError, match=f"docs/weaviate/recipes/one{ext}"):
        run(repo, docs, index(page_entry()))
    assert hand.read_text().endswith("Hand copy.\n")
    assert not (docs / "src/data/recipes.json").exists()

    s = run(repo, docs, index(page_entry()), adopt=True)
    new = docs / "docs/weaviate/recipes/one.mdx"
    assert MARKER_PREFIX in new.read_text()
    if ext == ".md":
        assert not hand.exists()
        assert "docs/weaviate/recipes/one.md" in s.deleted


def test_other_hand_written_pages_untouched(repo, tmp_path):
    docs = tmp_path / "docs"
    other = docs / "docs/query-agent/recipes/query-agent-vs-diy.md"
    other.parent.mkdir(parents=True)
    other.write_text("Hand written.\n")
    run(repo, docs, index(page_entry()), adopt=True)
    run(repo, docs, index(page_entry(docs="repo-only")))
    assert other.read_text() == "Hand written.\n"


def test_removal_deletes_page_images_and_adds_redirect(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    s = run(repo, docs, index(page_entry(docs="repo-only")))
    assert "docs/weaviate/recipes/one.mdx" in s.deleted
    assert not (docs / "static/img/recipes/weaviate/one").exists()
    assert read_json(docs, "src/data/recipes.json") == []
    assert read_json(docs, "src/data/recipes-redirects.json") == [
        {"from": "/weaviate/recipes/one", "to": "https://github.com/weaviate/recipes/blob/main/feat/one.ipynb"}
    ]
    # Re-running does not duplicate the redirect.
    run(repo, docs, index(page_entry(docs="repo-only")))
    assert len(read_json(docs, "src/data/recipes-redirects.json")) == 1


def test_removal_of_generated_md_page(repo, tmp_path):
    docs = tmp_path / "docs"
    old = docs / "docs/weaviate/recipes/one.md"
    old.parent.mkdir(parents=True)
    old.write_text("{/* " + MARKER_PREFIX + SHA + " feat/one.ipynb. Do not edit here: edit the notebook. */}\n")
    s = run(repo, docs, index())
    assert "docs/weaviate/recipes/one.md" in s.deleted


def test_slug_rename_redirects_to_new_page(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    run(repo, docs, index(page_entry(slug="one-renamed")))
    assert not (docs / "docs/weaviate/recipes/one.mdx").exists()
    assert (docs / "docs/weaviate/recipes/one-renamed.mdx").is_file()
    assert read_json(docs, "src/data/recipes-redirects.json") == [
        {"from": "/weaviate/recipes/one", "to": "/weaviate/recipes/one-renamed"}
    ]


def test_rename_twice_points_every_old_url_at_the_current_page(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    run(repo, docs, index(page_entry(slug="one-b")))
    run(repo, docs, index(page_entry(slug="one-c")))
    assert read_json(docs, "src/data/recipes-redirects.json") == [
        {"from": "/weaviate/recipes/one", "to": "/weaviate/recipes/one-c"},
        {"from": "/weaviate/recipes/one-b", "to": "/weaviate/recipes/one-c"},
    ]


def test_rename_then_remove_sends_every_old_url_to_github(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    run(repo, docs, index(page_entry(slug="one-b")))
    run(repo, docs, index(page_entry(slug="one-b", docs="repo-only")))
    assert read_json(docs, "src/data/recipes-redirects.json") == [
        {"from": "/weaviate/recipes/one", "to": NB_ONE},
        {"from": "/weaviate/recipes/one-b", "to": NB_ONE},
    ]


def test_redirect_cycle_is_dropped_not_followed_forever(repo, tmp_path):
    docs = tmp_path / "docs"
    write_redirects(docs, [
        {"from": "/weaviate/recipes/x", "to": "/weaviate/recipes/y"},
        {"from": "/weaviate/recipes/y", "to": "/weaviate/recipes/x"},
        {"from": "/weaviate/recipes/z", "to": "/weaviate/recipes/gone"},
        {"from": "/weaviate/recipes/old", "to": NB_ONE},
    ])
    s = run(repo, docs, index(page_entry()))
    # No notebook is known for x, y or z, so their rules go; the GitHub one stays.
    assert read_json(docs, "src/data/recipes-redirects.json") == [{"from": "/weaviate/recipes/old", "to": NB_ONE}]
    assert sum("dropped the redirect" in w for w in s.warnings) == 3


def test_redirect_cycle_falls_back_to_a_removed_notebook(repo, tmp_path):
    s = Sync(tmp_path, repo, HEAD)
    rules = [
        {"from": "/weaviate/recipes/x", "to": "/weaviate/recipes/y"},
        {"from": "/weaviate/recipes/y", "to": "/weaviate/recipes/x"},
    ]
    assert s.collapse_chains(rules, set(), {"/weaviate/recipes/y": NB_ONE}) == [
        {"from": "/weaviate/recipes/x", "to": NB_ONE},
        {"from": "/weaviate/recipes/y", "to": NB_ONE},
    ]


def test_redirect_to_a_hand_written_page_is_kept(repo, tmp_path):
    docs = tmp_path / "docs"
    hand = docs / "docs/query-agent/recipes/query-agent-vs-diy.md"
    hand.parent.mkdir(parents=True)
    hand.write_text("Hand written.\n")
    rule = {"from": "/query-agent/recipes/old-vs", "to": "/query-agent/recipes/query-agent-vs-diy"}
    write_redirects(docs, [rule])
    run(repo, docs, index(page_entry()))
    assert read_json(docs, "src/data/recipes-redirects.json") == [rule]


def test_repromoted_page_drops_its_redirect_and_keeps_others(repo, tmp_path):
    docs = tmp_path / "docs"
    (docs / "src/data").mkdir(parents=True)
    (docs / "src/data/recipes-redirects.json").write_text(json.dumps([
        {"from": "/weaviate/recipes/one", "to": "https://example.com/old"},
        {"from": "/weaviate/recipes/hybrid_search_mistral", "to": "https://example.com/m"},
    ]))
    run(repo, docs, index(page_entry()))
    assert read_json(docs, "src/data/recipes-redirects.json") == [
        {"from": "/weaviate/recipes/hybrid_search_mistral", "to": "https://example.com/m"}
    ]


def test_tested_values_kept_or_replaced(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    stamp = {"weaviate": "1.41.3", "client": "4.25.0", "date": "2026-12-16"}
    run(repo, docs, index(page_entry()), tested={"weaviate/one": stamp})
    assert read_json(docs, "src/data/recipes.json")[0]["tested"] == stamp
    run(repo, docs, index(page_entry()), sha="c" * 40)
    assert read_json(docs, "src/data/recipes.json")[0]["tested"] == stamp
    newer = dict(stamp, date="2026-12-23")
    run(repo, docs, index(page_entry()), tested={"weaviate/one": newer})
    assert read_json(docs, "src/data/recipes.json")[0]["tested"] == newer


def test_stale_images_removed(repo, tmp_path):
    docs = tmp_path / "docs"
    stray = docs / "static/img/recipes/weaviate/one/old.png"
    orphan = docs / "static/img/recipes/weaviate/gone/x.png"
    old_layout = docs / "static/img/recipes/one/diagram.png"
    for f in (stray, orphan, old_layout):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
    run(repo, docs, index(page_entry()))
    assert not stray.exists() and not orphan.exists() and not old_layout.exists()
    assert not (docs / "static/img/recipes/one").exists()
    assert (docs / "static/img/recipes/weaviate/one/diagram.png").is_file()


def test_only_leaves_other_pages(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    two = page_entry(notebook="feat/two.ipynb", slug="two", title="Two")
    run(repo, docs, index(page_entry(), two))
    s = run(repo, docs, index(page_entry()), only="feat/one.ipynb")
    assert (docs / "docs/weaviate/recipes/two.mdx").is_file()
    assert s.deleted == []


def test_tested_base_wins_over_the_docs_checkout_and_tested_json_over_both(repo, tmp_path):
    from sync_docs import tested_from_catalogue

    docs = tmp_path / "docs"
    docs.mkdir()
    two = page_entry(notebook="feat/two.ipynb", slug="two", title="Two")
    on_main = {"weaviate": "1.41.2", "client": "4.24.0", "date": "2026-12-09"}
    run(repo, docs, index(page_entry(), two), tested={"weaviate/one": on_main, "weaviate/two": on_main})

    on_branch = dict(on_main, weaviate="1.41.3", date="2026-12-16")
    branch_catalogue = [
        {"section": "weaviate", "slug": "one", "tested": on_branch},
        {"section": "weaviate", "slug": "two", "tested": None},  # null never wipes a value
    ]
    base = tested_from_catalogue(branch_catalogue, "--tested-base")
    run(repo, docs, index(page_entry(), two), tested_base=base)
    by_slug = {r["slug"]: r["tested"] for r in read_json(docs, "src/data/recipes.json")}
    assert by_slug == {"one": on_branch, "two": on_main}

    newest = dict(on_main, date="2026-12-23")
    run(repo, docs, index(page_entry(), two), tested={"weaviate/one": newest}, tested_base=base)
    assert read_json(docs, "src/data/recipes.json")[0]["tested"] == newest


@pytest.mark.parametrize("bad", [
    {"slug": "one"},
    [{"section": "weaviate", "slug": "one", "tested": {"weaviate": "1.41.3"}}],
])
def test_malformed_tested_base_is_refused(bad):
    from sync_docs import tested_from_catalogue

    with pytest.raises(SyncError, match="tested-base"):
        tested_from_catalogue(bad, "--tested-base")


def test_tested_accepts_manual_pages_and_unknown(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    stamp = {"weaviate": "1.41.3", "client": "unknown", "date": "2026-12-16"}
    run(repo, docs, index(page_entry(verify="manual")), tested={"weaviate/one": stamp})
    assert read_json(docs, "src/data/recipes.json")[0]["tested"] == stamp


@pytest.mark.parametrize("bad", [
    {"weaviate/one": {"weaviate": "1.41.3"}},
    {"weaviate/one": {"weaviate": "1.41.3", "client": None, "date": "2026-12-16"}},
    {"weaviate/one": "1.41.3"},
    [],
])
def test_malformed_tested_is_refused(repo, tmp_path, bad):
    docs = tmp_path / "docs"
    docs.mkdir()
    with pytest.raises(SyncError, match="tested-json"):
        run(repo, docs, index(page_entry()), tested=bad)


def test_invalid_slug_is_refused(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    with pytest.raises(SyncError, match="invalid slugs"):
        run(repo, docs, index(page_entry(slug="../escape")))
    assert not any(docs.iterdir())


def test_only_does_not_write_the_sync_watermark(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()), only="feat/one.ipynb")
    assert not (docs / "src/data/recipes-sync.json").exists()


def test_redirect_targets_match_what_the_docs_accept(repo, tmp_path):
    from sync_docs import valid_redirect_target

    assert valid_redirect_target("https://github.com/weaviate/recipes/blob/main/feat/one.ipynb")
    assert valid_redirect_target("/query-agent/recipes/query-agent-get-started")
    assert not valid_redirect_target("https://example.com/x")
    assert not valid_redirect_target("/weaviate/recipes/../admin")
    # Like the docs plugin: a GitHub target must be a notebook, and nothing may trail it.
    assert not valid_redirect_target("https://github.com/weaviate/recipes/blob/main/feat/")
    assert not valid_redirect_target("https://github.com/weaviate/recipes/blob/main/feat/one.ipynb\n")
    assert not valid_redirect_target("/weaviate/recipes/one\n")


def test_pages_pinned_to_their_notebooks_last_commit(git_repo, tmp_path):
    from conftest import git

    first = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    head = git(git_repo, "rev-parse", "HEAD")
    docs = tmp_path / "docs"
    docs.mkdir()
    two = page_entry(notebook="feat/two.ipynb", slug="two", title="Two")
    Sync(docs, git_repo, head).run(index(page_entry(), two), False, {}, None)
    by_slug = {r["slug"]: r for r in read_json(docs, "src/data/recipes.json")}
    assert by_slug["one"]["source_sha"] == first
    assert by_slug["one"]["github_url"].endswith(f"/blob/{first}/feat/one.ipynb")
    assert by_slug["two"]["source_sha"] == head
    assert f"weaviate/recipes@{first} feat/one.ipynb" in (docs / "docs/weaviate/recipes/one.mdx").read_text()
    assert read_json(docs, "src/data/recipes-sync.json") == {"source_sha": head}


def test_removed_notebook_redirects_to_the_pinned_commit(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    (repo / "feat/one.ipynb").unlink()  # gone from main, so a main link would 404
    run(repo, docs, index())
    pinned = f"https://github.com/weaviate/recipes/blob/{SHA}/feat/one.ipynb"
    assert read_json(docs, "src/data/recipes-redirects.json") == [{"from": "/weaviate/recipes/one", "to": pinned}]


def test_removed_notebook_fallback_uses_the_pinned_commit(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    run(repo, docs, index(page_entry()))
    run(repo, docs, index(page_entry(slug="one-b")))
    (repo / "feat/one.ipynb").unlink()
    run(repo, docs, index())
    pinned = f"https://github.com/weaviate/recipes/blob/{SHA}/feat/one.ipynb"
    assert [r["to"] for r in read_json(docs, "src/data/recipes-redirects.json")] == [pinned, pinned]


def test_only_keeps_the_other_catalogue_entries(repo, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    two = page_entry(notebook="feat/two.ipynb", slug="two", title="Two")
    run(repo, docs, index(page_entry(), two), tested={"weaviate/two": {"weaviate": "1.41.3", "client": "4.18.0", "date": "2026-12-01"}})
    before = read_json(docs, "src/data/recipes.json")
    # --only leaves the page for two in place, so its entry stays even though the index dropped it,
    # and a new page that was never synced gets no entry.
    three = page_entry(notebook="feat/two.ipynb", slug="three", title="Three")
    run(repo, docs, index(page_entry(title="One, retitled"), three), only="feat/one.ipynb")
    after = read_json(docs, "src/data/recipes.json")
    assert [r["slug"] for r in after] == ["one", "two"]
    assert after[0]["title"] == "One, retitled"
    assert after[1] == before[1]

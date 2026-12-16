from conftest import page_entry

from validate_index import validate


def repo_only(nb):
    return {"notebook": nb, "title": nb}


def test_valid_index_passes(repo):
    index = {"recipe": [page_entry(), repo_only("feat/two.ipynb")]}
    assert validate(index, repo) == []


def test_page_needs_page_fields(repo):
    e = page_entry()
    del e["slug"], e["group"]
    errors = validate({"recipe": [e, repo_only("feat/two.ipynb")]}, repo)
    assert any("`slug` is required" in x for x in errors)
    assert any("`group` is required" in x for x in errors)


def test_bad_values_and_unknown_fields(repo):
    e = page_entry(docs="featured", group="misc", verify="nightly", featured=True)
    errors = validate({"recipe": [e, repo_only("feat/two.ipynb")]}, repo)
    assert any("`docs` is 'featured'" in x for x in errors)
    assert any("`group` is 'misc'" in x for x in errors)
    assert any("`verify` is 'nightly'" in x for x in errors)
    assert any("unknown field `featured`" in x for x in errors)


def test_duplicate_slug_in_section(repo):
    a = page_entry()
    b = page_entry(notebook="feat/two.ipynb")
    errors = validate({"recipe": [a, b]}, repo)
    assert any("already used in section" in x for x in errors)


def test_same_slug_in_other_section_is_fine(repo):
    a = page_entry()
    b = page_entry(notebook="feat/two.ipynb", section="query-agent")
    assert validate({"recipe": [a, b]}, repo) == []


def test_missing_notebook_and_missing_entry(repo):
    errors = validate({"recipe": [page_entry(notebook="feat/gone.ipynb"), page_entry(slug="x")]}, repo)
    assert any("notebook file not found: feat/gone.ipynb" in x for x in errors)
    assert any(x.startswith("feat/two.ipynb: notebook has no entry") for x in errors)


def test_ci_keys_must_be_ci_secrets(repo):
    e = page_entry(keys=["OPENAI_API_KEY", "MISTRAL_API_KEY"])
    errors = validate({"recipe": [e, repo_only("feat/two.ipynb")]}, repo)
    assert any("MISTRAL_API_KEY are not available in CI" in x for x in errors)
    manual = page_entry(keys=["MISTRAL_API_KEY"], verify="manual")
    assert validate({"recipe": [manual, repo_only("feat/two.ipynb")]}, repo) == []


def test_unknown_top_level_table(repo):
    errors = validate({"config": {}, "recipe": [page_entry(), repo_only("feat/two.ipynb")]}, repo)
    assert any("unknown table [config]" in x for x in errors)


def test_slug_rules(repo):
    for slug, msg in (("One", "lowercase"), ("a.b", "lowercase"), ("-a", "lowercase"), ("index", "reserved")):
        errors = validate({"recipe": [page_entry(slug=slug), repo_only("feat/two.ipynb")]}, repo)
        assert any(f"`slug` {slug!r}" in x and msg in x for x in errors), (slug, errors)
    for slug in ("weaviate_embeddings_service", "rag-2", "0x"):
        assert validate({"recipe": [page_entry(slug=slug), repo_only("feat/two.ipynb")]}, repo) == []

from conftest import page_entry, write_nb

from validate_index import validate


def link_ready(nb):
    return {"notebook": nb, "title": nb, "docs": "link-ready"}


def test_valid_index_passes(repo):
    index = {"recipe": [page_entry(), link_ready("feat/two.ipynb")]}
    assert validate(index, repo) == []


def test_notebooks_without_an_entry_are_fine(repo):
    assert validate({"recipe": [page_entry()]}, repo) == []


def test_docs_is_required_and_repo_only_is_gone(repo):
    for docs in (None, "repo-only"):
        e = {"notebook": "feat/two.ipynb", "title": "Two"} | ({"docs": docs} if docs else {})
        assert any("`docs` is" in x for x in validate({"recipe": [e]}, repo)), docs


def test_ci_only_on_pages(repo):
    e = link_ready("feat/two.ipynb") | {"verify": "ci"}
    assert any('only valid on docs = "page"' in x for x in validate({"recipe": [e]}, repo))


def test_page_needs_page_fields(repo):
    e = page_entry()
    del e["slug"], e["group"]
    errors = validate({"recipe": [e]}, repo)
    assert any("`slug` is required" in x for x in errors)
    assert any("`group` is required" in x for x in errors)


def test_bad_values_and_unknown_fields(repo):
    e = page_entry(docs="featured", group="misc", verify="nightly", featured=True, min_weaviate="1.41.0")
    errors = validate({"recipe": [e]}, repo)
    assert any("`docs` is 'featured'" in x for x in errors)
    assert any("`group` is 'misc'" in x for x in errors)
    assert any("`verify` is 'nightly'" in x for x in errors)
    assert any("unknown field `featured`" in x for x in errors)
    assert any("unknown field `min_weaviate`" in x for x in errors)


def test_colab_must_be_a_boolean(repo):
    assert validate({"recipe": [page_entry(colab=False), link_ready("feat/two.ipynb") | {"colab": True}]}, repo) == []
    for bad in ("false", 0, 1):
        errors = validate({"recipe": [page_entry(colab=bad)]}, repo)
        assert any("`colab` must be true or false" in x for x in errors), bad


def test_duplicate_slug_in_section(repo):
    errors = validate({"recipe": [page_entry(), page_entry(notebook="feat/two.ipynb")]}, repo)
    assert any("already used in section" in x for x in errors)


def test_same_slug_in_other_section_is_fine(repo):
    b = page_entry(notebook="feat/two.ipynb", section="query-agent")
    assert validate({"recipe": [page_entry(), b]}, repo) == []


def test_missing_notebook(repo):
    errors = validate({"recipe": [page_entry(notebook="feat/gone.ipynb")]}, repo)
    assert any("notebook file not found: feat/gone.ipynb" in x for x in errors)


def test_ci_keys_must_be_ci_secrets(repo):
    errors = validate({"recipe": [page_entry(keys=["OPENAI_API_KEY", "MISTRAL_API_KEY"])]}, repo)
    assert any("MISTRAL_API_KEY are not available in CI" in x for x in errors)
    assert validate({"recipe": [page_entry(keys=["MISTRAL_API_KEY"], verify="manual")]}, repo) == []


def test_unknown_top_level_table(repo):
    errors = validate({"config": {}, "recipe": [page_entry()]}, repo)
    assert any("unknown table [config]" in x for x in errors)


def test_slug_rules(repo):
    for slug, msg in (("One", "lowercase"), ("a.b", "lowercase"), ("-a", "lowercase"), ("index", "reserved")):
        errors = validate({"recipe": [page_entry(slug=slug)]}, repo)
        assert any(f"`slug` {slug!r}" in x and msg in x for x in errors), (slug, errors)
    for slug in ("weaviate_embeddings_service", "rag-2", "0x"):
        assert validate({"recipe": [page_entry(slug=slug)]}, repo) == []


def test_page_notebook_path_without_whitespace(repo):
    write_nb(repo / "feat" / "my recipe.ipynb", [])
    page = page_entry(notebook="feat/my recipe.ipynb")
    assert any("contains whitespace" in x for x in validate({"recipe": [page]}, repo))
    assert validate({"recipe": [link_ready("feat/my recipe.ipynb")]}, repo) == []


def test_notebook_path_must_be_normalized_and_inside_the_repo(repo):
    for nb in ("/etc/feat/one.ipynb", "../recipes/feat/one.ipynb", "./feat/one.ipynb", "feat//one.ipynb",
               "feat/../feat/one.ipynb"):
        errors = validate({"recipe": [page_entry(notebook=nb)]}, repo)
        assert any("normalized path inside the repo" in x for x in errors), nb


def test_non_table_entry_is_an_error(repo):
    errors = validate({"recipe": ["feat/one.ipynb", page_entry()]}, repo)
    assert errors == ["entry 1: must be a table ([[recipe]]), got 'feat/one.ipynb'"]

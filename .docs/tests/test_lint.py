from conftest import code, page_entry, write_nb

from lint_notebooks import lint


def findings(repo, cells, entry):
    write_nb(repo / "feat" / "lint.ipynb", cells)
    return lint("feat/lint.ipynb", entry, repo).findings


def levels(fs, check):
    return sorted(f.level for f in fs if f.check == check)


def test_banned_is_error_for_pages_and_info_elsewhere(repo):
    cells = [code("client = weaviate.Client('http://x')\nwc.Configure.Vectorizer.none()\nmodel='gpt-3.5-turbo'")]
    assert levels(findings(repo, cells, page_entry(notebook="feat/lint.ipynb")), "banned") == ["error"] * 3
    assert levels(findings(repo, cells, None), "banned") == ["info"] * 3


def test_every_claude_3_model_is_retired(repo):
    entry = page_entry(notebook="feat/lint.ipynb", verify="manual")
    for model in ("claude-3-haiku-20240307", "claude-3-5-sonnet-latest", "claude-3-7-sonnet-20250219"):
        assert levels(findings(repo, [code(f"m = '{model}'")], entry), "banned") == ["error"], model
    assert levels(findings(repo, [code("m = 'claude-sonnet-4-5'")], entry), "banned") == []


def test_commented_code_is_not_banned(repo):
    cells = [code("# client = weaviate.Client('http://x')")]
    assert findings(repo, cells, page_entry(notebook="feat/lint.ipynb", verify="manual")) == []


def test_trailing_comments_are_not_banned(repo):
    entry = page_entry(notebook="feat/lint.ipynb", verify="manual")
    cells = [code('model = "gpt-4o-mini"  # cheaper than gpt-3.5-turbo\n%pip install -q x  # claude-2')]
    assert levels(findings(repo, cells, entry), "banned") == []
    # A `#` inside a string is not a comment.
    assert levels(findings(repo, [code('m = "x#gpt-3.5-turbo"')], entry), "banned") == ["error"]


def test_secrets_in_code_and_outputs_are_errors_everywhere(repo):
    key = "sk-proj-" + "a1B2c3D4e5" * 4
    cells = [code(
        f'openai_api_key = "{key}"',
        [{"output_type": "stream", "name": "stdout", "text": "Authorization: Bearer " + "z" * 40 + "\n"}],
    )]
    fs = findings(repo, cells, None)
    assert levels(fs, "secret") == ["error"] * 3  # sk- pattern, assignment, bearer
    assert any("saved output" in f.message for f in fs)


def test_placeholders_are_not_secrets(repo):
    cells = [code('api_key = "YOUR_OPENAI_API_KEY_GOES_HERE"\nos.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")')]
    assert levels(findings(repo, cells, None), "secret") == []


def test_ci_budget(repo):
    entry = page_entry(notebook="feat/lint.ipynb")
    third_party = [code("Configure.Vectors.text2vec_openai()\nConfigure.Vectors.text2vec_weaviate()\nConfigure.Vectors.text2vec_transformers()")]
    fs = findings(repo, third_party, entry)
    assert [f.message.split("`")[1] for f in fs if f.check == "budget"] == ["Configure.Vectors.text2vec_openai"]

    many = [code("\n".join(["c.generate.near_text(query='q')"] * 6))]
    fs = findings(repo, many, entry)
    assert levels(fs, "budget") == ["error"]

    manual = page_entry(notebook="feat/lint.ipynb", verify="manual")
    assert levels(findings(repo, third_party, manual), "budget") == []


def test_more_than_five_generative_call_sites_is_an_error(repo):
    entry = page_entry(notebook="feat/lint.ipynb")
    fs = findings(repo, [code("\n".join(["c.generate.near_text(query='q', limit=1)"] * 6))], entry)
    assert levels(fs, "budget") == ["error"]
    fs = findings(repo, [code("\n".join(["c.generate.near_text(query='q', limit=1)"] * 5))], entry)
    assert levels(fs, "budget") == []


def test_single_prompt_fan_out(repo):
    entry = page_entry(notebook="feat/lint.ipynb")

    def budget(src):
        return [f.message for f in findings(repo, [code(src)], entry) if f.check == "budget"]

    assert budget("c.generate.near_text(query='q', single_prompt='Sum {x}', limit=3)") == []
    assert budget("c.generate.near_text(query='q', grouped_task='Sum', limit=50)") == []
    assert "limit=10" in budget("c.generate.hybrid(\n  query='q',\n  single_prompt='S {x}',\n  limit=10,\n)")[0]
    assert "no literal limit" in budget("c.generate.bm25(query='q', single_prompt='S {x}')")[0]
    assert "no literal limit" in budget("c.generate.near_text(query='q', single_prompt='S', limit=k)")[0]
    # manual recipes are not held to the CI budget
    manual = page_entry(notebook="feat/lint.ipynb", verify="manual")
    assert levels(findings(repo, [code("c.generate.bm25(query='q', single_prompt='S')")], manual), "budget") == []


def test_affected_notebooks(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks

    base = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    index = git_repo / ".docs" / "index.toml"
    original = index.read_text()
    # A notebook file change counts, an unchanged entry does not.
    assert affected_notebooks(base, git_repo) == ["feat/two.ipynb"]
    # A promotion without a notebook change counts: a changed docs or verify value, or a new entry.
    index.write_text(original.replace('"link-ready"', '"page"'))
    assert affected_notebooks(base, git_repo) == ["feat/one.ipynb", "feat/two.ipynb"]
    index.write_text(original + 'verify = "manual"\n')  # the default, so no change
    assert affected_notebooks(base, git_repo) == ["feat/two.ipynb"]
    index.write_text(original.replace("feat/one", "feat/three"))
    (git_repo / "feat" / "three.ipynb").write_text((git_repo / "feat" / "one.ipynb").read_text())
    assert affected_notebooks(base, git_repo) == ["feat/three.ipynb", "feat/two.ipynb"]


def test_affected_notebooks_with_no_or_an_old_index_at_ref(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks

    head = git(git_repo, "rev-parse", "HEAD")
    for old in (None, '[config]\nlayout = "recipes"\n', '[[recipe]]\nnotebook = "feat/one.ipynb"\ntitle = "One"\n'):
        if old is None:
            git(git_repo, "rm", "-q", ".docs/index.toml")
        else:
            (git_repo / ".docs" / "index.toml").write_text(old)
            git(git_repo, "add", "-A")
        git(git_repo, "commit", "-q", "-m", "old index")
        git(git_repo, "checkout", "-q", head, "--", ".docs/index.toml")
        git(git_repo, "commit", "-q", "-m", "new index")
        assert affected_notebooks("HEAD~1", git_repo) == ["feat/one.ipynb"], old


def test_notebook_paths_are_repo_relative(repo):
    from recipes_index import repo_path

    for p in ("feat/one.ipynb", "./feat/one.ipynb", "feat/../feat/one.ipynb", str(repo / "feat" / "one.ipynb")):
        assert repo_path(p, repo) == "feat/one.ipynb", p


# Fake tokens, built by concatenation so this file is not itself a secret-scan hit.
FAKE_TOKENS = {
    "AWS access key": "AKIA" + "Q7ZJ4M2XW9PL3KD8",
    "Hugging Face token": "hf_" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345",
    "GitHub token": "ghp_" + "aBcDeFgHiJkLmNoPqRsT" + "uVwXyZ0123456789",
    "hard-coded key": "AbCdEfGhIjKlMnOp" + "QrStUv123456",
}


def test_provider_tokens_are_found_whatever_their_case():
    from lint_notebooks import find_secrets

    for name, token in FAKE_TOKENS.items():
        hits = find_secrets(f'credential = "{token}"\napi_key = "{token}"')
        assert any(h.startswith(name) for h in hits), (name, hits)


def test_env_var_names_and_placeholders_stay_exempt():
    from lint_notebooks import find_secrets

    for val in ("OPENAI_API_KEY_FOR_THE_DEMO", "WEAVIATE_CLUSTER_API_KEY_V2", "your-openai-api-key-goes-here",
                "<paste-your-api-key-here-please>", "replace-me-with-a-real-api-key"):
        assert find_secrets(f'api_key = "{val}"') == [], val
    # A mixed-case random value is not an env var name.
    assert find_secrets('api_key = "' + "AbCdEfGhIjKlMnOp" + 'QrStUv123456"')


def test_python_in_a_markdown_cell_is_a_warning(repo):
    from conftest import md

    entry = None
    stray = md('import weaviate\nclient = weaviate.connect_to_local()\nclient.collections.delete("x")')
    assert levels(findings(repo, [stray], entry), "markdown") == ["warning"]
    fenced = md('Run this:\n\n```python\nimport weaviate\nclient = weaviate.connect_to_local()\n```')
    prose = md("This is a sentence.\nprint it, then run it.\n- a = 1\n# Title")
    # `Label: text` parses as a bare annotation, which is prose.
    labels = md("Note: important\nTip: Weaviate")
    assert levels(findings(repo, [fenced, prose, labels], entry), "markdown") == []
    # An annotated assignment with a value is code.
    annotated = md("limit: int = 5\nname: str = 'x'")
    assert levels(findings(repo, [annotated], entry), "markdown") == ["warning"]

from conftest import code, md, page_entry, write_nb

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


def test_secrets_in_markdown_raw_cells_and_tracebacks(repo):
    key = "sk-proj-" + "a1B2c3D4e5" * 4
    raw = {"cell_type": "raw", "metadata": {}, "source": f"OPENAI_API_KEY={key}"}
    traceback = {"output_type": "error", "ename": "AuthError", "evalue": "bad key",
                 "traceback": ["\x1b[0;31m----> 1\x1b[0m client \x1b[38;5;241m=\x1b[39m connect(",
                               f"\x1b[0;32m      2\x1b[0m     api_key\x1b[38;5;241m=\x1b[39m\x1b[38;5;124m\"{key}\x1b[39m\")"]}
    fs = findings(repo, [md(f"Use `{key}` as the key."), raw, code("connect()", [traceback])], None)
    cells = sorted({f.cell for f in fs if f.check == "secret"})
    assert cells == [0, 1, 2], fs
    assert any("markdown cell" in f.message for f in fs) and any("saved output" in f.message for f in fs)


def test_weaviate_keys_env_assignments_and_base64_values():
    from lint_notebooks import find_secrets

    val = "AbCdEfGhIjKlMnOp" + "QrStUv123456"
    for src in (f'auth_credentials=Auth.api_key("{val}")', f"weaviate.AuthApiKey('{val}')", f"AuthApiKey(api_key='{val}')",
                f'os.environ["OPENAI_API_KEY"] = "{val}"', f'api_key = "{val}=="'):
        assert find_secrets(src), src
    for src in ('Auth.api_key("<your-api-key>")', 'Auth.api_key("WEAVIATE_API_KEY")',
                'Auth.api_key(os.environ["WEAVIATE_API_KEY"])', 'Auth.api_key(os.getenv("WCD_API_KEY"))',
                'os.environ["OPENAI_API_KEY"] = "<your-api-key>"', 'os.environ["WEAVIATE_URL"] = "http://localhost:8080/v1/objects"'):
        assert find_secrets(src) == [], src


def test_resource_names_are_not_secrets():
    from lint_notebooks import find_secrets

    for src in ('tokenizer_name = "sentence-transformers/all-MiniLM-L6-v2"', 'secret_name = "projects/x/secrets/y"',
                'token_file = "/home/u/tokens.json"', 'tokenizer = "sentence-transformers/all-MiniLM-L6-v2"',
                'tokeniser = "sentence-transformers/all-MiniLM-L6-v2"'):
        assert find_secrets(src) == [], src
    # A tokenizer word inside a credential name does not exempt it.
    val = "AbCdEfGhIjKlMnOp" + "QrStUv123456"
    for src in (f'HF_TOKENIZER_TOKEN = "{val}"', f'tokenizer_api_key = "{val}"', f'tokeniser_secret = "{val}"'):
        assert find_secrets(src), src


def test_non_ascii_notebook_paths_are_not_quoted(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks, list_notebooks

    base = git(git_repo, "rev-parse", "HEAD")
    write_nb(git_repo / "feat" / "búsqueda.ipynb", [code("print('hola')")])
    git(git_repo, "add", "-A")
    git(git_repo, "commit", "-q", "-m", "búsqueda")
    assert "feat/búsqueda.ipynb" in list_notebooks(git_repo)
    assert affected_notebooks(base, git_repo) == ["feat/búsqueda.ipynb"]
    assert lint("feat/búsqueda.ipynb", None, git_repo).findings == []

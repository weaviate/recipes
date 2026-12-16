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
    assert levels(findings(repo, cells, {"docs": "repo-only"}), "banned") == ["info"] * 3


def test_commented_code_is_not_banned(repo):
    cells = [code("# client = weaviate.Client('http://x')")]
    assert findings(repo, cells, page_entry(notebook="feat/lint.ipynb", verify="manual")) == []


def test_secrets_in_code_and_outputs_are_errors_everywhere(repo):
    key = "sk-proj-" + "a1B2c3D4e5" * 4
    cells = [code(
        f'openai_api_key = "{key}"',
        [{"output_type": "stream", "name": "stdout", "text": "Authorization: Bearer " + "z" * 40 + "\n"}],
    )]
    fs = findings(repo, cells, {"docs": "repo-only"})
    assert levels(fs, "secret") == ["error"] * 3  # sk- pattern, assignment, bearer
    assert any("saved output" in f.message for f in fs)


def test_placeholders_are_not_secrets(repo):
    cells = [code('api_key = "YOUR_OPENAI_API_KEY_GOES_HERE"\nos.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")')]
    assert levels(findings(repo, cells, {"docs": "repo-only"}), "secret") == []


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


def test_changed_means_the_notebook_file(git_repo):
    from conftest import git
    from lint_notebooks import changed_notebooks, entry_changed_notebooks

    base = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    assert changed_notebooks(base, git_repo) == ["feat/two.ipynb"]
    assert entry_changed_notebooks(base, git_repo) == []
    # An index-only change (here a promotion to ci) is reported, not linted strictly.
    index = git_repo / ".docs" / "index.toml"
    index.write_text(index.read_text().replace('title = "One"', 'title = "One"\nverify = "ci"'))
    assert changed_notebooks(base, git_repo) == ["feat/two.ipynb"]
    assert entry_changed_notebooks(base, git_repo) == ["feat/one.ipynb"]

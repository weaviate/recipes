import pytest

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


def test_models_retired_in_2026(repo):
    entry = page_entry(notebook="feat/lint.ipynb", verify="manual")
    for model in ("gpt-4", "gpt-4-turbo-2024-04-09", "gpt-4.1-nano", "openai/gpt-5-mini", "gpt-5-2025-08-07", "o1", "openai:o3-mini", "claude-sonnet-4-5", "claude-opus-4-1-20250805"):
        assert levels(findings(repo, [code(f"m = '{model}'")], entry), "banned") == ["error"], model
    for ok in ("gpt-4o", "gpt-4.1", "gpt-5.1", "gpt-6-luna", "claude-haiku-4-5", "claude-sonnet-5-6", "us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5@20250929"):
        assert levels(findings(repo, [code(f"m = '{ok}'")], entry), "banned") == [], ok
    assert levels(findings(repo, [code("o1 = o3 = 1")], entry), "banned") == []


def test_commented_code_is_not_banned(repo):
    cells = [code("# client = weaviate.Client('http://x')")]
    assert levels(findings(repo, cells, page_entry(notebook="feat/lint.ipynb", verify="manual")), "banned") == []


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


# --- Shape of a docs page -------------------------------------------------

SHAPE_CHECKS = {"title", "docs-link", "lead-in", "headings", "next-steps", "output", "index", "style"}
DOCS_LINE = "Read this recipe in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes/one)."
NEXT_STEPS = ("## Next steps\n\n- [How-to](https://docs.weaviate.io/weaviate/manage-collections)\n"
              "- [Concept](https://docs.weaviate.io/weaviate/concepts)\n- [Recipe](https://docs.weaviate.io/weaviate/recipes/rbac)")


def shape_entry(**kw):
    kw.setdefault("title", "Do one thing with a feature")
    kw.setdefault("description", "D" * 150)
    return page_entry(notebook="feat/lint.ipynb", verify="manual", **kw)


def skeleton():
    return [
        md(f"# Do one thing with a feature\n\nThe feature does one thing. You build one thing.\n\n{DOCS_LINE}"),
        md("## Prerequisites\n\n- Weaviate 1.41 or newer"),
        md("## Set up\n\nInstall the client."),
        code('%pip install -q "weaviate-client>=4.18,<5"'),
        md("Connect to Weaviate."),
        code("client = weaviate.connect_to_local()"),
        md("## Run the query\n\nRun the query.\n\n### Read the result"),
        md("Print the result."),
        code("print(1)", [{"output_type": "stream", "name": "stdout", "text": "1\n"}]),
        md("## Clean up\n\nClose the client."),
        code("client.close()"),
        md(NEXT_STEPS),
    ]


def shape(repo, cells, entry=None):
    return [f for f in findings(repo, cells, entry or shape_entry()) if f.check in SHAPE_CHECKS]


def errors(fs, check):
    return [f for f in fs if f.check == check and f.level == "error"]


def with_cell(i, cell):
    cells = skeleton()
    cells[i] = cell
    return cells


def test_skeleton_passes_the_shape_checks(repo):
    assert shape(repo, skeleton()) == []


def test_template_passes_the_docs_page_lint():
    import recipes_index as ri

    entry = {"notebook": "templates/recipe-template.ipynb", "title": "<Verb-first outcome with the feature name>",
             "description": "D" * 150, "docs": "page", "section": "weaviate", "slug": "your-recipe-slug",
             "group": "search", "tags": [], "verify": "ci", "keys": [], "colab": True}
    assert lint(entry["notebook"], entry, ri.REPO_ROOT).findings == []


def test_shape_checks_apply_to_docs_pages_only(repo):
    cells = [code("print(1)"), md("# A\n\n# B")]
    assert shape(repo, cells, page_entry(notebook="feat/lint.ipynb", docs="link-ready")) == []
    assert [f for f in findings(repo, cells, None) if f.check in SHAPE_CHECKS] == []


def test_title_must_be_the_first_line_and_match_the_index(repo):
    badge = "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/feat/lint.ipynb)"
    first = skeleton()[0]["source"]
    assert errors(shape(repo, with_cell(0, md(f"{badge}\n\n{first}"))), "title") == []
    assert errors(shape(repo, with_cell(0, md(f"Intro first.\n\n{first}"))), "title")
    assert errors(shape(repo, [md(badge)] + skeleton()), "title")
    fs = errors(shape(repo, with_cell(0, md(first.replace("# Do one", "# Doing one")))), "title")
    assert len(fs) == 1 and "differs from the index title" in fs[0].message


def test_only_one_h1(repo):
    fs = errors(shape(repo, with_cell(6, md("# Run the query\n\nRun it."))), "title")
    assert [(f.cell, f.message) for f in fs] == [(6, 'more than one H1: "# Run the query". Use H2 for sections')]


def test_every_code_cell_needs_a_text_lead_in(repo):
    def lead_ins(cells):
        return [(f.cell, f.message) for f in errors(shape(repo, cells), "lead-in")]

    cells = skeleton()
    del cells[4]  # two code cells in a row
    assert lead_ins(cells) == [(4, "code cell `client = weaviate.connect_to_local()` needs a lead-in: the cell before "
                                   "it is a code cell. Say what the cell does and why in 1 to 3 sentences")]
    # A heading or an image is not a lead-in.
    assert [c for c, _ in lead_ins(with_cell(4, md("## Connect\n\n![Diagram](./figures/diagram.png)")))] == [5]
    assert [c for c, _ in lead_ins([code("x = 1")] + skeleton())] == [0]
    # Blank code cells are skipped.
    assert lead_ins(skeleton()[:9] + [code("\n")] + skeleton()[9:]) == []


def test_required_h2s(repo):
    cells = skeleton()
    cells[2] = md("## Setup\n\nInstall the client.")
    del cells[1]
    msgs = [f.message for f in errors(shape(repo, cells), "headings")]
    assert msgs == ['missing the H2 "## Prerequisites"', 'missing the H2 "## Set up" (found "## Setup": write it exactly)']


def test_clean_up_and_next_steps_come_last(repo):
    cells = skeleton() + [md("## Run another query\n\nMore.")]
    fs = errors(shape(repo, cells), "headings")
    assert [f.message for f in fs] == ['the last two H2s must be "Clean up" then "Next steps", found "Next steps then Run another query"']


def test_numbered_h2s(repo):
    for heading in ("1. Run the query", "2) Run the query", "Step 3: Run the query", "step 4 Run the query", "10. Clean"):
        fs = errors(shape(repo, with_cell(6, md(f"## {heading}\n\nRun it."))), "headings")
        assert [f.cell for f in fs if "numbered" in f.message] == [6], heading
    for heading in ("4-bit RQ in a query", "Run 2 queries"):
        assert errors(shape(repo, with_cell(6, md(f"## {heading}\n\nRun it."))), "headings") == [], heading


def test_skipped_heading_level(repo):
    fs = errors(shape(repo, with_cell(6, md("## Run the query\n\nRun it.\n\n#### Read the result"))), "headings")
    assert [(f.cell, f.message) for f in fs] == [(6, 'heading skips a level, H2 to H4: "#### Read the result"')]
    # A heading inside a code fence is not a heading.
    assert errors(shape(repo, with_cell(7, md("Print it.\n\n```\n#### not a heading\n```"))), "headings") == []


def test_next_steps_needs_three_docs_links(repo):
    two = ("## Next steps\n\n- [How-to](https://docs.weaviate.io/weaviate/manage-collections)\n"
           "- [Again](https://docs.weaviate.io/weaviate/manage-collections)\n- [Blog](https://weaviate.io/blog)\n"
           "- [Concept](https://docs.weaviate.io/weaviate/concepts)")
    fs = errors(shape(repo, with_cell(11, md(two))), "next-steps")
    assert [(f.cell, f.message) for f in fs] == [(11, '"Next steps" links to 2 different pages on https://docs.weaviate.io/, it needs at least 3')]
    # Links in the next H2 do not count, links in a following markdown cell under Next steps do.
    split = skeleton()[:11] + [md(two), md('<a href="https://docs.weaviate.io/weaviate/search">Search</a>'), md("## Other\n\n" + NEXT_STEPS)]
    assert errors(shape(repo, split), "next-steps") == []


def test_long_outputs(repo):
    def output(text, name="stdout"):
        return {"output_type": "stream", "name": name, "text": text}

    def out_errors(outputs):
        return [(f.cell, f.message) for f in errors(shape(repo, with_cell(8, code("print(x)", outputs))), "output")]

    assert out_errors([output("x\n" * 40)]) == []
    assert out_errors([output("x\n" * 20), output("x\n" * 21)]) == [(8, "stdout output is 41 lines, keep it to 40 or fewer")]
    # The page does not show stderr, so it is not counted.
    assert out_errors([output("x\n" * 41, "stderr")]) == []
    result = {"output_type": "execute_result", "execution_count": 1, "metadata": {}, "data": {"text/plain": "y\n" * 50}}
    assert out_errors([result]) == [(8, "text result output is 50 lines, keep it to 40 or fewer")]
    # display(Markdown(...)) renders as one more box on the page.
    markdown = {"output_type": "display_data", "metadata": {}, "data": {"text/markdown": "| a |\n" * 41, "text/plain": "<Markdown>"}}
    assert out_errors([markdown]) == [(8, "markdown output is 41 lines, keep it to 40 or fewer")]
    # Carriage-return progress updates render as one line.
    assert out_errors([output("".join(f"\r{i}%" for i in range(100)) + "\n")]) == []


def test_docs_link_line(repo):
    first = skeleton()[0]["source"]
    fs = errors(shape(repo, with_cell(0, md(first.replace(DOCS_LINE, "")))), "docs-link")
    assert [f.message for f in fs] == ["the first cell needs the line `Read this recipe in the [Weaviate docs]"
                                       "(https://docs.weaviate.io/weaviate/recipes/one).` under the intro"]
    fs = errors(shape(repo, skeleton(), shape_entry(section="query-agent", slug="get-started")), "docs-link")
    assert [f.message for f in fs] == ["the docs link points at https://docs.weaviate.io/weaviate/recipes/one, "
                                       "the page is https://docs.weaviate.io/query-agent/recipes/get-started"]
    # The line must be in the first cell.
    assert errors(shape(repo, with_cell(0, md(first.replace(DOCS_LINE, ""))) + [md(DOCS_LINE)]), "docs-link")


def test_docs_link_line_must_be_visible(repo):
    first = skeleton()[0]["source"]
    hidden = {
        "fence": first.replace(DOCS_LINE, f"```\n{DOCS_LINE}\n```"),
        "comment": first.replace(DOCS_LINE, f"<!--\n{DOCS_LINE}\n-->"),
    }
    for name, source in hidden.items():
        assert errors(shape(repo, with_cell(0, md(source))), "docs-link"), name
    assert errors(shape(repo, skeleton()), "docs-link") == []


def test_index_title_and_description_lengths_warn(repo):
    entry = shape_entry(description="D" * 139)
    entry["title"] = "T" * 46
    cells = with_cell(0, md(skeleton()[0]["source"].replace("Do one thing with a feature", "T" * 46)))
    fs = [(f.level, f.message) for f in shape(repo, cells, entry)]
    assert fs == [("warning", "the title is 46 characters, keep it to 45 or fewer"),
                  ("warning", "the description is 139 characters, write 140 to 160")]
    assert shape(repo, skeleton(), shape_entry(description="D" * 160)) == []
    assert shape(repo, skeleton(), shape_entry(description="D" * 161))[0].level == "warning"


def test_emoji_and_byline_warn(repo):
    fs = shape(repo, with_cell(7, md("Print the result 🚀.")))
    assert [(f.level, f.check, f.cell) for f in fs] == [("warning", "style", 7)]
    for byline in ("By Jane Doe", "*By Jane Doe*", "Author: Jane Doe", "**Authors:** Jane, Joe"):
        first = md(f"# Do one thing with a feature\n\n{byline}\n\nThe feature does one thing.\n\n{DOCS_LINE}")
        fs = shape(repo, with_cell(0, first))
        assert [(f.level, f.check) for f in fs] == [("warning", "style")], byline
    first = md(f"# Do one thing with a feature\n\nBy default the feature does one thing.\n\n{DOCS_LINE}")
    assert shape(repo, with_cell(0, first)) == []


def test_title_case_headings_warn(repo):
    def warned(heading, level=2):
        cells = with_cell(6, md(f"{'#' * level} {heading}\n\nRun it."))
        return [f.message for f in shape(repo, cells) if f.check == "style"]

    assert warned("Create The Collection") == ['"## Create The Collection" is in Title Case, use sentence case (The, Collection)']
    assert warned("Install Dependencies and Libraries", 3)
    for ok in ("Create the collection", "Search with the Weaviate Query Agent", "Connect to Weaviate Cloud",
               "Answer questions with Claude and Cohere", "Step: Run the query", "Use the `Configure.Vectors` API",
               "Compare HNSW and ACORN"):
        assert warned(ok) == [], ok


def test_index_fields_the_lint_reads_select_the_notebook(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks

    base = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    index = git_repo / ".docs" / "index.toml"
    original = index.read_text()
    index.write_text(original.replace('title = "One"', 'title = "One, renamed"'))
    assert affected_notebooks(base, git_repo) == ["feat/one.ipynb", "feat/two.ipynb"]
    index.write_text(original + 'description = "New."\n')
    assert affected_notebooks(base, git_repo) == ["feat/one.ipynb", "feat/two.ipynb"]
    index.write_text(original + 'tags = ["New"]\n')  # the lint does not read tags
    assert affected_notebooks(base, git_repo) == ["feat/two.ipynb"]


# --- Precision of the shape checks ------------------------------------------


def test_output_blocks_are_counted_as_the_page_renders_them(repo):
    def output(text, name="stdout"):
        return {"output_type": "stream", "name": name, "text": text}

    def out_errors(outputs):
        return [(f.cell, f.message) for f in errors(shape(repo, with_cell(8, code("print(x)", outputs))), "output")]

    # stderr between stdout chunks does not split the stdout block on the page.
    assert out_errors([output("x\n" * 30), output("warning\n", "stderr"), output("x\n" * 30)]) == [
        (8, "stdout output is 60 lines, keep it to 40 or fewer")]
    # Another output does split it: two blocks of 30 lines.
    shown = {"output_type": "display_data", "metadata": {}, "data": {"text/plain": "shown"}}
    assert out_errors([output("x\n" * 30), shown, output("x\n" * 30)]) == []
    # A rich output renders its markdown, an image or a widget, not its long text/plain.
    for data in ({"text/markdown": "**y**"}, {"image/png": "iVBORw0KGgo="},
                 {"application/vnd.jupyter.widget-view+json": {"model_id": "m"}}):
        result = {"output_type": "execute_result", "execution_count": 1, "metadata": {}, "data": {**data, "text/plain": "y\n" * 50}}
        assert out_errors([result]) == [], data


def test_output_count_shares_the_converter_grouping():
    import lint_notebooks
    import notebook_converter

    assert lint_notebooks.output_blocks is notebook_converter.output_blocks
    assert lint_notebooks.output_lines is notebook_converter.output_lines


def test_next_steps_counts_pages_not_urls(repo):
    same = ("## Next steps\n\n- [A](https://docs.weaviate.io/weaviate/search)\n- [B](https://docs.weaviate.io/weaviate/search/)\n"
            "- [C](https://docs.weaviate.io/weaviate/search#hybrid)\n- [D](https://docs.weaviate.io/weaviate/search?x=1)\n"
            "- [Home](https://docs.weaviate.io/)\n- [Home](https://docs.weaviate.io/?)\n- [Home](https://docs.weaviate.io/#)")
    fs = errors(shape(repo, with_cell(11, md(same))), "next-steps")
    assert [f.message for f in fs] == ['"Next steps" links to 1 different pages on https://docs.weaviate.io/, it needs at least 3']
    # Reference-style links count, with the definitions under Next steps or elsewhere.
    refs = ("## Next steps\n\n- [How-to][howto]\n- [Concept][]\n- [Recipe][3]\n\n"
            "[howto]: https://docs.weaviate.io/weaviate/manage-collections\n[concept]: <https://docs.weaviate.io/weaviate/concepts>")
    cells = with_cell(11, md(refs))
    cells[7] = md("Print the result.\n\n[3]: https://docs.weaviate.io/weaviate/recipes/rbac")
    assert errors(shape(repo, cells), "next-steps") == []


def test_next_steps_skips_unused_reference_definitions(repo):
    unused = ("## Next steps\n\nRead more.\n\n[a]: https://docs.weaviate.io/weaviate/manage-collections\n"
              "[b]: https://docs.weaviate.io/weaviate/concepts\n[c]: https://docs.weaviate.io/weaviate/recipes/rbac")
    fs = errors(shape(repo, with_cell(11, md(unused))), "next-steps")
    assert [f.message for f in fs] == ['"Next steps" links to 0 different pages on https://docs.weaviate.io/, it needs at least 3']
    used = unused.replace("Read more.", "- [How-to][a]\n- [Concept][b]\n- [Recipe][c]")
    assert errors(shape(repo, with_cell(11, md(used))), "next-steps") == []


def test_required_h2s_match_on_plain_text(repo):
    for clean_up in ("## **Clean up**", '## Clean up <a id="clean"></a>', "Clean up\n--------", "## Clean up ##", "## Clean up {#clean}"):
        cells = with_cell(9, md(f"{clean_up}\n\nClose the client."))
        assert errors(shape(repo, cells), "headings") == [], clean_up


def test_a_required_h2_appears_once(repo):
    cells = skeleton()
    cells.insert(9, md("## Clean up\n\nDelete the data."))
    fs = errors(shape(repo, cells), "headings")
    assert [(f.cell, f.message) for f in fs] == [(10, 'the H2 "## Clean up" appears 2 times, keep one')]


def test_numbers_that_are_not_step_numbers(repo):
    for heading in ("3 ways to search", "2026 release notes", "1.5 million vectors in one query"):
        assert errors(shape(repo, with_cell(6, md(f"## {heading}\n\nRun it."))), "headings") == [], heading
    for heading in ("3: Run the query", "Step 2 - Run the query"):
        assert errors(shape(repo, with_cell(6, md(f"## {heading}\n\nRun it."))), "headings"), heading


def test_lead_in_needs_visible_text(repo):
    def lead_in_cells(lead):
        return [f.cell for f in errors(shape(repo, with_cell(4, md(lead))), "lead-in")]

    for lead in ("<!--\nConnect to Weaviate.\n-->", "<!-- Connect to Weaviate. -->", "---", "* * *", "<details>",
                 "</div>", "Connect\n---", "## Connect\n\n<!-- TODO: write this -->"):
        assert lead_in_cells(lead) == [5], lead
    for lead in ("Connect to Weaviate.\n\n---", "<!-- note -->\nConnect to Weaviate.", "Connect to <your-cluster>.",
                 "<b>Connect</b> to Weaviate."):
        assert lead_in_cells(lead) == [], lead


def test_lead_in_skips_empty_code_cells(repo):
    cells = skeleton()
    cells.insert(5, code("   \n"))
    assert errors(shape(repo, cells), "lead-in") == []
    cells = skeleton()
    cells[4] = md("## Connect")
    cells.insert(5, code(""))
    fs = errors(shape(repo, cells), "lead-in")
    assert [f.cell for f in fs] == [6] and "the markdown cell before it has no visible text" in fs[0].message


def test_byline_precision(repo):
    def styled(line):
        first = md(f"# Do one thing with a feature\n\n{line}\n\nThe feature does one thing.\n\n{DOCS_LINE}")
        return [f for f in shape(repo, with_cell(0, first)) if f.check == "style"]

    for line in ("Authored by Jane", "*Written by Jane*", "Written By Jane Doe", "Notebook author: Jane",
                 "**By** Jane Doe", "By [Jane](https://example.com)", "By @jane"):
        assert len(styled(line)) == 1, line
    for line in ("Authors and roles are covered here.", "By Weaviate, a vector DB.", "By default it is off.",
                 "Authorization uses API keys."):
        assert styled(line) == [], line


def test_a_tooling_change_lints_every_docs_page(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks, strict_lint_notebooks

    index = git_repo / ".docs" / "index.toml"
    index.write_text(index.read_text().replace('"link-ready"', '"page"'))
    git(git_repo, "commit", "-q", "-am", "promote one")
    base = git(git_repo, "rev-parse", "HEAD")
    assert strict_lint_notebooks(base, git_repo) == []
    for script in (".docs/scripts/lint_notebooks.py", ".docs/scripts/notebook_converter.py", ".docs/scripts/recipes_index.py"):
        (git_repo / script).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / script).write_text(f"# {script}\n")
        git(git_repo, "add", "-A")
        git(git_repo, "commit", "-q", "-m", script)
        assert strict_lint_notebooks(base, git_repo) == ["feat/one.ipynb"], script
        # The notebook run plan reads affected_notebooks, which does not widen.
        assert affected_notebooks(base, git_repo) == [], script
        base = git(git_repo, "rev-parse", "HEAD")
    (git_repo / ".docs" / "scripts" / "sync_docs.py").write_text("# sync\n")
    git(git_repo, "add", "-A")
    git(git_repo, "commit", "-q", "-m", "sync")
    assert strict_lint_notebooks(base, git_repo) == []


# --- Exact pins for keyed ci recipes ------------------------------------------


def pin_errors(repo, src, **kw):
    entry = page_entry(notebook="feat/lint.ipynb", **kw)
    return [f for f in findings(repo, [code(src)], entry) if f.check == "pin"]


def test_keyed_ci_recipes_need_exact_pins(repo):
    keyed = {"keys": ["OPENAI_API_KEY"]}
    ok = ('%pip install -q -U "weaviate-client[agents]==4.18.3" openai==1.99.0 \\\n'
          '    pandas==2.2.3  # data\n'
          "!pip install --target /tmp/x 'numpy==2.1.0'\n"
          "!python -m pip install --upgrade-strategy=eager datasets==3.0.0\n"
          "# !pip install anything\n"
          "!pip show openai\n"
          "import subprocess\nsubprocess.run(['ls'])\nprint('pip install x')\n")
    assert pin_errors(repo, ok, **keyed) == []

    bad = ('%pip install -q "weaviate-client>=4.16,<5" requests\n'
           "!pip install -r requirements.txt --constraint=c.txt git+https://github.com/x/y.git\n"
           "!pip3 install numpy~=2.1 pandas==2.* torch===2.0\n")
    fs = pin_errors(repo, bad, **keyed)
    assert {f.level for f in fs} == {"error"}
    assert [f.message.split("`")[1] for f in fs] == [
        "weaviate-client>=4.16,<5", "requests", "-r", "--constraint=c.txt",
        "git+https://github.com/x/y.git", "numpy~=2.1", "pandas==2.*", "torch===2.0"]
    assert "receives API keys in CI" in fs[0].message


KEYED = {"keys": ["OPENAI_API_KEY"]}


@pytest.mark.parametrize("src", [
    "!pip -q install openai",
    "!pip --disable-pip-version-check install openai",
    "!pip3.12 install openai",
    "!python3.12 -m pip install openai",
    "!{sys.executable} -m pip install openai",
    "!\"{sys.executable}\" -m pip install openai",
    "!/usr/bin/pip install openai",
    "!/opt/venv/bin/python -m pip install openai",
    "!sudo pip install openai",
    "!uv pip install openai",
    "!uv add openai",
    "%%bash\necho start\npip install openai",
    "%%sh\npip3 -q install openai",
    "%%shell\npip install openai",
    "out = !pip install openai",
    "out = %pip install openai",
])
def test_every_pip_form_needs_exact_pins(repo, src):
    fs = pin_errors(repo, src, **KEYED)
    assert [f.message.split("`")[1] for f in fs] == ["openai"]
    assert pin_errors(repo, src.replace("openai", "openai==1.99.0"), **KEYED) == []


@pytest.mark.parametrize("src, option", [
    ("!pip install --index-url https://example.com/simple a==1", "--index-url"),
    ("!pip install --index-url=https://example.com/simple a==1", "--index-url=https://example.com/simple"),
    ("!pip install --extra-index-url https://example.com/simple a==1", "--extra-index-url"),
    ("!pip install -i https://example.com/simple a==1", "-i"),
    ("!pip install -ihttps://example.com/simple a==1", "-ihttps://example.com/simple"),
    ("!pip install -qUi https://example.com/simple a==1", "-qUi"),
    ("!pip install -f ./wheels a==1", "-f"),
    ("!pip install --find-links=./wheels a==1", "--find-links=./wheels"),
    ("!pip --index-url https://example.com/simple install a==1", "--index-url"),
    ("!uv add --index https://example.com/simple a==1", "--index"),
    ("!pip install --trusted-host evil.example a==1", "--trusted-host"),
    ("!pip install --trusted-host=evil.example a==1", "--trusted-host=evil.example"),
    ("%env PIP_INDEX_URL=https://example.com/simple", "PIP_INDEX_URL"),
    ("!PIP_EXTRA_INDEX_URL=https://example.com/simple pip install a==1", "PIP_EXTRA_INDEX_URL"),
    ("import os\nos.environ['UV_INDEX_URL'] = 'https://example.com/simple'", "UV_INDEX_URL"),
])
def test_keyed_ci_recipes_install_from_the_default_index(repo, src, option):
    fs = pin_errors(repo, src, **KEYED)
    assert [f.message.split("`")[1] for f in fs] == [option]
    assert "packages must come from the default index" in fs[0].message


@pytest.mark.parametrize("src, needle", [
    ("%conda install numpy=2.1.0", "installs with conda or mamba"),
    ("!conda install -y numpy", "installs with conda or mamba"),
    ("!mamba install numpy", "installs with conda or mamba"),
    ("%%bash\nconda install numpy", "installs with conda or mamba"),
    ("%%shell\nconda install numpy", "installs with conda or mamba"),
    ("out = !conda install -y numpy", "installs with conda or mamba"),
    ("!echo $(pip install openai==1.99.0)", "a form the lint cannot check"),
    ("!cd sub && pip install openai==1.99.0", "a form the lint cannot check"),
    ("import subprocess\nsubprocess.run(['pip', 'install', 'openai==1.99.0'])", "`subprocess.run(` runs an installer"),
    ("import subprocess, sys\nsubprocess.check_call([sys.executable, '-m', 'pip', 'install', 'x==1'])",
     "`subprocess.check_call(` runs an installer"),
    ("import os\nos.system('pip install openai')", "`os.system(` runs an installer"),
    ("get_ipython().run_line_magic('pip', 'install openai')", "`get_ipython().run_line_magic(` runs an installer"),
])
def test_installs_the_lint_cannot_check_are_errors(repo, src, needle):
    fs = pin_errors(repo, src, **KEYED)
    assert len(fs) == 1 and needle in fs[0].message and fs[0].level == "error"


@pytest.mark.parametrize("option", [
    "--timeout", "--retries", "--cache-dir", "--log", "--config-settings", "-C", "--proxy", "--cert",
])
def test_option_values_are_not_read_as_packages(repo, option):
    value = "k=v" if option in ("--config-settings", "-C") else "60"
    for src in (f"!pip install {option} {value} openai==1.99.0", f"!pip install {option}={value} openai==1.99.0"):
        assert pin_errors(repo, src, **KEYED) == [], src
    fs = pin_errors(repo, f"!pip install {option} {value} openai", **KEYED)
    assert [f.message.split("`")[1] for f in fs] == ["openai"]


def test_the_call_check_misses_aliases(repo):
    # Documented limit: the check reads the call's own arguments, not aliases or variables.
    src = "from subprocess import run\nrun(['pip', 'install', 'openai'])"
    assert pin_errors(repo, src, **KEYED) == []


def test_install_forms_are_checked_only_for_keyed_ci_recipes(repo):
    src = "!pip install -i https://example.com/simple openai\nimport os\nos.system('pip install x')"
    for kw in ({}, {"verify": "manual", "keys": ["OPENAI_API_KEY"]}):
        assert pin_errors(repo, src, **kw) == []


def test_other_notebooks_keep_the_weaviate_client_bound_warning(repo):
    src = '%pip install "weaviate-client>=4.16" requests'
    for kw in ({}, {"verify": "manual", "keys": ["OPENAI_API_KEY"]}):
        fs = pin_errors(repo, src, **kw)
        assert [(f.level, f.message.split(",")[0]) for f in fs] == [("warning", "pin weaviate-client with a lower and upper bound")]
    assert pin_errors(repo, '%pip install "weaviate-client>=4.16,<5" requests') == []


def test_a_keys_change_selects_the_notebook(git_repo):
    from conftest import git
    from recipes_index import affected_notebooks

    base = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    index = git_repo / ".docs" / "index.toml"
    original = index.read_text()
    index.write_text(original + "keys = []\n")  # the default, no change
    assert affected_notebooks(base, git_repo) == ["feat/two.ipynb"]
    index.write_text(original + 'keys = ["OPENAI_API_KEY"]\n')
    assert affected_notebooks(base, git_repo) == ["feat/one.ipynb", "feat/two.ipynb"]

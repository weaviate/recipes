import base64

from conftest import PNG, code, md, page_entry, write_nb

from notebook_converter import MARKER_PREFIX, convert_notebook, escape_text

SHA = "a" * 40


def render(repo, cells, **kw):
    write_nb(repo / "feat" / "case.ipynb", cells)
    return convert_notebook(page_entry(notebook="feat/case.ipynb", slug="case", **kw), repo, SHA)


def test_header_layout(repo):
    page = convert_notebook(page_entry(), repo, SHA)
    lines = page.mdx.split("\n")
    assert lines[0] == "---"
    assert 'title: "One recipe"' in lines
    assert 'sidebar_label: "One recipe"' in lines
    assert "displayed_sidebar: othersSidebar" in lines
    assert 'custom_edit_url: "https://github.com/weaviate/recipes/blob/main/feat/one.ipynb"' in lines
    assert 'keywords: ["Search"]' in lines
    end = lines.index("---", 1)
    assert lines[end + 2] == (
        "{/* " + MARKER_PREFIX + SHA + " feat/one.ipynb. Do not edit here: edit the notebook. */}"
    )
    assert lines[end + 4] == "import RecipeHeader from '@site/src/components/RecipeHeader';"
    assert lines[end + 6] == '<RecipeHeader slug="one" section="weaviate" />'


def test_badge_and_first_h1_removed(repo):
    page = convert_notebook(page_entry(), repo, SHA)
    assert "colab-badge" not in page.mdx
    assert "# One recipe" not in page.mdx
    assert "Intro text." in page.mdx


def test_raw_output_is_fenced(repo):
    page = convert_notebook(page_entry(), repo, SHA)
    assert '```text title="Output"\n<sqlite3.Connection object at 0x7f00>\n```' in page.mdx


def test_prose_escaping():
    assert escape_text("a {b} <c.D object> $5") == "a \\{b\\} &lt;c.D object> &#36;5"


def test_markdown_cell_escaping(repo):
    page = render(repo, [md(
        "Returns <sqlite3.Connection object at 0x1> and {'a': 1}.\n\n"
        "Inline `code {x} <y>` stays.\n\n"
        "<!-- a comment -->\n"
        "<p>open paragraph with no close\n\n"
        "<div align=\"center\" style=\"color: red; font-size: 12px\">\n\n**ok**\n\n</div>\n\n"
        "<br>\n\n"
        "import os\n\n"
        "See <https://weaviate.io>."
    )])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    assert "&lt;sqlite3.Connection object at 0x1>" in body
    assert "\\{'a': 1\\}" in body
    assert "`code {x} <y>`" in body
    assert "a comment" not in body
    assert "&lt;p>open paragraph" in body
    assert '<div align="center" style={{color: "red", fontSize: "12px"}}>' in body
    assert "</div>" in body
    assert "<br />" in body
    assert "&#105;mport os" in body
    assert "[https://weaviate.io](https://weaviate.io)" in body


def test_code_fence_longer_than_content(repo):
    page = render(repo, [code("s = '''\n```python\nx\n```\n'''")])
    assert "````python\n" in page.mdx


def test_images_copied_and_decoded(repo):
    b64 = base64.b64encode(PNG).decode()
    page = render(repo, [
        md("![Diagram](figures/diagram.png)\n\n<img src=\"https://github.com/weaviate/recipes/blob/main/feat/figures/diagram.png?raw=true\" width=\"300\">"),
        code("show()", [{"output_type": "display_data", "metadata": {}, "data": {"image/png": b64, "text/plain": "<Figure>"}}]),
    ])
    assert "![Diagram](/img/recipes/weaviate/case/diagram.png)" in page.mdx
    assert '<img src="/img/recipes/weaviate/case/diagram.png" width="300" />' in page.mdx
    outputs = [n for n in page.images if n.startswith("output-")]
    assert len(outputs) == 1 and page.images[outputs[0]] == PNG
    assert f"![Output image](/img/recipes/weaviate/case/{outputs[0]})" in page.mdx
    assert "<Figure>" not in page.mdx
    assert page.images["diagram.png"] == PNG


def test_links_pinned_to_source_sha(repo):
    page = render(repo, [md(
        "[two](two.ipynb), [main](https://github.com/weaviate/recipes/blob/main/feat/two.ipynb), "
        "[folder](./figures), [docs](https://docs.weaviate.io/weaviate)"
    )])
    assert f"[two](https://github.com/weaviate/recipes/blob/{SHA}/feat/two.ipynb)" in page.mdx
    assert f"[main](https://github.com/weaviate/recipes/blob/{SHA}/feat/two.ipynb)" in page.mdx
    assert f"[folder](https://github.com/weaviate/recipes/tree/{SHA}/feat/figures)" in page.mdx
    assert "[docs](https://docs.weaviate.io/weaviate)" in page.mdx


def test_outputs_cleaned(repo):
    page = render(repo, [code("run()", [
        {"output_type": "stream", "name": "stderr", "text": "DeprecationWarning: noise\n"},
        {"output_type": "stream", "name": "stdout", "text": "\x1b[32mgreen\x1b[0m\n"},
        {"output_type": "stream", "name": "stdout", "text": "10%\r50%\r100%\n"},
        {"output_type": "display_data", "metadata": {}, "data": {
            "application/vnd.jupyter.widget-view+json": {}, "text/plain": "HBox(children=...)"}},
    ])])
    assert "noise" not in page.mdx
    assert "HBox" not in page.mdx
    assert "green\n100%" in page.mdx
    assert "\x1b" not in page.mdx


def test_deterministic(repo):
    a = convert_notebook(page_entry(), repo, SHA)
    b = convert_notebook(page_entry(), repo, SHA)
    assert a.mdx.encode() == b.mdx.encode()
    assert a.images == b.images


def test_backslash_before_brace_keeps_the_brace_escaped():
    # An existing backslash escape is kept; a bare brace is escaped; a backslash pair stays a pair.
    assert escape_text("\\{a\\}") == "\\{a\\}"
    assert escape_text("\\\\{x}") == "\\\\\\{x\\}"
    assert escape_text("C:\\path {y}") == "C:\\path \\{y\\}"
    assert escape_text("\\$5 and $6") == "\\$5 and &#36;6"


def test_colab_scroll_to_links_keep_their_text(repo):
    page = render(repo, [md(
        "[Setup](#scrollTo=abc123) and [docs](https://docs.weaviate.io)\n\n"
        "<a href=\"#scrollTo=xyz\">Step 2</a>"
    )])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    assert "scrollTo" not in body
    assert "Setup and [docs](https://docs.weaviate.io)" in body
    assert "<a>Step 2</a>" in body


def test_image_inside_a_link(repo):
    page = render(repo, [md("[![Diagram](figures/diagram.png)](https://weaviate.io/blog)")])
    assert "[![Diagram](/img/recipes/weaviate/case/diagram.png)](https://weaviate.io/blog)" in page.mdx
    assert page.images["diagram.png"] == PNG


def test_code_span_masking_stops_at_blank_lines(repo):
    page = render(repo, [md("A lone ` backtick and {x}.\n\nNext paragraph ` with {y}.")])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    assert "\\{x\\}" in body and "\\{y\\}" in body


def test_image_paths_that_leave_the_repo_are_dropped(repo, tmp_path):
    (tmp_path / "secret.png").write_bytes(PNG)
    page = render(repo, [md("![Outside](../../secret.png)\n\n<img src=\"../../secret.png\" alt=\"x\">")])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    assert "secret" not in body
    assert "Outside" in body
    assert page.images == {}
    assert any("leaves the repo" in w for w in page.warnings)


def test_first_h1_only_removed_before_the_first_code_cell(repo):
    page = render(repo, [md("Intro without a title."), code("x = 1"), md("# A later H1")])
    assert "# A later H1" in page.mdx


def test_css_vendor_prefixes():
    from notebook_converter import css_to_jsx

    assert css_to_jsx("-webkit-filter: blur(2px); -ms-transform: none; --x: 1; color: red") == (
        '{{WebkitFilter: "blur(2px)", msTransform: "none", color: "red"}}'
    )


def test_default_sha_is_the_notebooks_last_commit(git_repo):
    from conftest import git

    first = git(git_repo, "rev-list", "--max-parents=0", "HEAD")
    head = git(git_repo, "rev-parse", "HEAD")
    assert first != head and len(first) == 40
    page = convert_notebook(page_entry(), git_repo)
    assert f"weaviate/recipes@{first} feat/one.ipynb" in page.mdx


def test_blank_lines_inside_fences_are_kept(repo):
    src = 'PROMPT = """first\n\n\nlast"""\nprint(PROMPT)'
    page = render(repo, [
        md("Intro.\n\n\n\nMore prose."),
        code(src, [{"output_type": "stream", "name": "stdout", "text": "first\n\n\nlast\n"}]),
    ])
    assert "```python\n" + src + "\n```" in page.mdx
    assert '```text title="Output"\nfirst\n\n\nlast\n```' in page.mdx
    # Prose outside fences still collapses to one blank line.
    assert "Intro.\n\nMore prose." in page.mdx


def test_preview_slug_is_a_valid_slug():
    from generate_markdown import preview_slug
    from recipes_index import slug_problem

    for nb, slug in (("a/RetrievalAugmentedGeneration_Weaviate (1).ipynb", "retrievalaugmentedgeneration_weaviate-1"),
                     ("a/rag_deepseek_r1:1.5b.ipynb", "rag_deepseek_r1-1-5b"),
                     ("a/index.ipynb", "preview-index")):
        assert preview_slug(nb) == slug
        assert slug_problem(slug) is None

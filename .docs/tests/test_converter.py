import base64
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import PNG, code, md, page_entry, write_nb

from notebook_converter import MARKER_PREFIX, convert_notebook, escape_text

SHA = "a" * 40
CHECK_MDX = Path(__file__).resolve().parents[1] / "scripts" / "check_mdx.mjs"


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


def test_error_outputs(repo):
    page = render(repo, [
        code("query = 'x'", [{"output_type": "error", "ename": "", "evalue": "", "traceback": ["requires the ipykernel package"]}]),
        code("1 / 0", [{"output_type": "error", "ename": "ZeroDivisionError", "evalue": "division by zero", "traceback": []}]),
        code("fail_a()", [{"output_type": "error", "ename": "", "evalue": "only the value", "traceback": []}]),
        code("fail_b()", [{"output_type": "error", "ename": "KeyboardInterrupt", "evalue": "", "traceback": []}]),
    ])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    # The nameless error renders no block, so the first code block is followed by the second one.
    assert "```python\nquery = 'x'\n```\n\n```python\n1 / 0\n```" in body
    assert '```text title="Output"\nZeroDivisionError: division by zero\n```' in body
    assert "ipykernel" not in body
    # With only one part set, that part renders alone, with no stray colon.
    assert '```text title="Output"\nonly the value\n```' in body
    assert '```text title="Output"\nKeyboardInterrupt\n```' in body
    assert ": only the value" not in body and "KeyboardInterrupt:" not in body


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


def test_attribute_values_are_jsx_strings(repo):
    page = render(repo, [md(
        "<a title='Say \"hello\"' href=\"https://weaviate.io\">hi</a>\n\n"
        "<div title=\"C:\\path\\to\">x</div>"
    )])
    body = page.mdx.split("<RecipeHeader", 1)[1]
    assert '<a title="Say &quot;hello&quot;" href="https://weaviate.io">hi</a>' in body
    assert '<div title="C:\\path\\to">x</div>' in body


MDX_CASES = {
    "void-closing-tags": '<img src="https://example.com/a.png"></img>\n\n<video controls><source src="https://example.com/a.mp4"></source></video>'
                         '\n\nline one</br>line two',
    "inline-pair-across-blank-line": "<b>bold\n\nstill bold?</b> and {x}",
    "inline-pair-across-list-items": "- <b>first\n- second</b>",
    "flow-open-inline-close": "<div>\ntext</div> and {x}",
    "inline-open-flow-close": "<div>text and {x}\n</div>",
    "details-around-a-fence": "<details>\n  <summary>Show the code</summary>\n\n```python\nx = {'a': 1}\n```\n\n</details>",
    "backticks-with-backtick-info-string": "```inline``` is code, and {x} is not",
    "comment-markers-in-code-spans-around-a-fence":
        "Use `<!--` to open a comment.\n\n```html\n<p>{x}</p>\n```\n\nand `-->` to close it.",
    "comment-in-one-code-span": "Write `<!-- x -->` for a comment.",
    "comment-around-a-fence": "<!-- start\n\n```python\nx = {'a': 1}\n```\n\nend -->",
}


@pytest.mark.parametrize("case", MDX_CASES)
def test_markdown_compiles_with_mdx(repo, tmp_path, case):
    if shutil.which("node") is None or not (CHECK_MDX.parent.parent / "node_modules" / "@mdx-js" / "mdx").is_dir():
        pytest.skip("node or the .docs node_modules (make node-deps) are missing")
    page = render(repo, [md(MDX_CASES[case])])
    (tmp_path / f"{case}.mdx").write_text(page.mdx, encoding="utf-8")
    proc = subprocess.run(["node", str(CHECK_MDX), str(tmp_path / f"{case}.mdx")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if case == "void-closing-tags":
        assert "line one<br />line two" in page.mdx and "</img>" not in page.mdx and "</source>" not in page.mdx
    if case == "details-around-a-fence":
        assert "<details>" in page.mdx and "&lt;details" not in page.mdx
    if case == "backticks-with-backtick-info-string":
        assert "```inline``` is code, and \\{x\\} is not" in page.mdx
    if case == "comment-markers-in-code-spans-around-a-fence":
        assert "Use `<!--` to open a comment.\n\n```html\n<p>{x}</p>\n```\n\nand `-->` to close it." in page.mdx
    if case == "comment-in-one-code-span":
        assert "Write `<!-- x -->` for a comment." in page.mdx
    if case == "comment-around-a-fence":
        assert "```python\nx = {'a': 1}\n```" in page.mdx


def test_no_last_update_front_matter(git_repo):
    # The docs site ignores it. The date lives in recipes.json.
    assert "last_update" not in convert_notebook(page_entry(), git_repo).mdx


def test_docs_link_line_is_dropped(repo):
    line = "Read this recipe in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes/case)."
    page = render(repo, [md(f"# Case\n\nIntro text.\n\n{line}\n\n## Prerequisites\n\nMore."),
                         md(f"```text\n{line}\n```")])
    assert "Intro text.\n\n## Prerequisites" in page.mdx
    # A line inside a code fence is code, so it stays.
    assert f"```text\n{line}\n```" in page.mdx
    assert page.mdx.count("Read this recipe") == 1


def test_docs_link_line_is_dropped_from_the_first_markdown_cell_only(repo):
    line = "Read this recipe in the [Weaviate docs](https://docs.weaviate.io/weaviate/recipes/other)."
    page = render(repo, [md(f"# Case\n\n{line}"), md(f"See the other recipe.\n\n{line}")])
    assert page.mdx.count("Read this recipe") == 1
    assert "See the other recipe.\n\nRead this recipe in the [Weaviate docs]" in page.mdx


def test_stdout_is_one_block_across_stderr(repo):
    def out(name, text):
        return {"output_type": "stream", "name": name, "text": text}

    shown = {"output_type": "display_data", "metadata": {}, "data": {"text/plain": "shown"}}
    page = render(repo, [md("# Case"), code("run()", [out("stdout", "a\n"), out("stderr", "warn\n"), out("stdout", "b\n"),
                                                     shown, out("stdout", "c\n")])])
    assert '```text title="Output"\na\nb\n```' in page.mdx
    assert "warn" not in page.mdx
    # Any other output ends the block.
    assert '```text title="Output"\nshown\n```\n\n```text title="Output"\nc\n```' in page.mdx

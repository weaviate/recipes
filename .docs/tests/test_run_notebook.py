import json
from pathlib import Path

import pytest
from conftest import code, write_nb

import run_notebook
from ci_plan import skip_keyed


def test_redact_replaces_secret_values(tmp_path, monkeypatch):
    secret = "abc123-not-a-pattern-just-a-value"
    monkeypatch.setenv("WEAVIATE_API_KEY", secret)
    out = tmp_path / "run"
    write_nb(out / "executed.ipynb", [code("print(key)", [{"output_type": "stream", "name": "stdout", "text": f"key={secret}\n"}])])
    assert run_notebook.redact(out) is True
    text = (out / "executed.ipynb").read_text()
    assert secret not in text and "[REDACTED]" in text


def test_redact_removes_a_notebook_that_still_has_secrets(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = tmp_path / "run"
    leaked = "sk-proj-" + "a1B2c3D4e5" * 4  # not a value CI passed in, so only the scan finds it
    write_nb(out / "executed.ipynb", [code(f'k = "{leaked}"')])
    (out / "result.json").write_text("{}")
    assert run_notebook.redact(out) is False
    assert not (out / "executed.ipynb").exists()
    assert (out / "result.json").exists()


def test_redact_removes_a_notebook_with_a_leaked_hf_token(tmp_path):
    out = tmp_path / "run"
    leaked = "hf_" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"  # mixed case, so not an env var name
    write_nb(out / "executed.ipynb", [code("login()", [{"output_type": "stream", "name": "stdout", "text": leaked + "\n"}])])
    assert run_notebook.redact(out) is False
    assert not (out / "executed.ipynb").exists()


def test_redact_replaces_the_unescaped_non_ascii_form(tmp_path, monkeypatch):
    secret = "pässwörd-\"quoted\"-value"
    monkeypatch.setenv("WEAVIATE_API_KEY", secret)
    out = tmp_path / "run"
    out.mkdir()
    # A writer that keeps non-ASCII as is but escapes the quotes: neither the raw value nor
    # json.dumps(value) (ASCII-escaped) appears in the file.
    output = {"output_type": "stream", "name": "stdout", "text": f"key={secret}\n"}
    nb = {"cells": [code("print(key)", [output])], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (out / "executed.ipynb").write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    assert run_notebook.redact(out) is True
    text = (out / "executed.ipynb").read_text(encoding="utf-8")
    assert "pässwörd" not in text and "[REDACTED]" in text
    json.loads(text)


def test_redact_deletes_a_notebook_that_is_not_json(tmp_path, monkeypatch):
    secret = "abc123-not-a-pattern-just-a-value"
    monkeypatch.setenv("WEAVIATE_API_KEY", secret)
    out = tmp_path / "run"
    out.mkdir()
    (out / "executed.ipynb").write_text('{"cells": [{"outputs": [{"text": "key=' + secret[:10])
    assert run_notebook.redact(out) is False
    assert not (out / "executed.ipynb").exists()


CONNECTED = "Connected: True, Weaviate 1.41.3\n"


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Runs main() on a page entry with papermill faked to print `printed` from one cell."""
    import sys
    import types

    def run(printed):
        def execute_notebook(_src, dst, **_kw):
            write_nb(Path(dst), [code("connect()", [{"output_type": "stream", "name": "stdout", "text": printed}])])

        monkeypatch.setitem(sys.modules, "papermill", types.SimpleNamespace(execute_notebook=execute_notebook))
        entry = {"notebook": "feat/x.ipynb", "title": "X", "docs": "page", "section": "weaviate", "slug": "x"}
        monkeypatch.setattr(run_notebook.ri, "load_index", lambda: {"recipe": [entry]})
        monkeypatch.setattr(sys, "argv", ["run_notebook.py", "./feat/x.ipynb", "--out", str(tmp_path / "run")])
        return run_notebook.main()

    return run


def test_version_comes_from_the_connection_line(run_main, tmp_path, capsys):
    assert run_main("Loading...\n" + CONNECTED) == 0
    result = json.loads((tmp_path / "run" / "result.json").read_text())
    assert result["weaviate/x"]["weaviate"] == "1.41.3"


@pytest.mark.parametrize("printed", ["Weaviate 1.41.3\n", "Connected: False, Weaviate 1.41.3\n",
                                     "Connected: True, Weaviate 1.41.3,\n", "Connected: True, Weaviate v1.41.3\n"])
def test_a_run_without_the_connection_line_fails(run_main, tmp_path, capsys, printed):
    assert run_main(printed) == 1
    assert not (tmp_path / "run" / "result.json").exists()
    assert "client.get_meta()['version']" in capsys.readouterr().err


def test_every_ci_notebook_prints_the_connection_line():
    from recipes_index import REPO_ROOT, load_index, page_entries, read_notebook

    for e in page_entries(load_index()):
        if e["verify"] == "ci":
            sources = [c["source"] for c in read_notebook(REPO_ROOT / e["notebook"])["cells"]]
            assert any(run_notebook.CONNECTED_LINE in "".join(s) for s in sources), e["notebook"]


def test_client_version_is_unknown_without_the_package(monkeypatch):
    def missing(_):
        raise run_notebook.metadata.PackageNotFoundError("weaviate-client")

    monkeypatch.setattr(run_notebook.metadata, "version", missing)
    assert run_notebook.client_version() == "unknown"


def test_fork_prs_skip_items_with_keys():
    items = [{"notebook": "a.ipynb", "keys": []}, {"notebook": "b.ipynb", "keys": ["OPENAI_API_KEY"]}]
    kept, notices = skip_keyed(items)
    assert kept == [items[0]]
    assert len(notices) == 1 and "b.ipynb" in notices[0] and "OPENAI_API_KEY" in notices[0]
    assert json.dumps(kept)

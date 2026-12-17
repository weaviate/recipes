import json
from pathlib import Path

import pytest
from conftest import code, write_nb

import run_notebook
from ci_plan import skip_keyed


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

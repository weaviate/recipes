import json
from pathlib import Path

import pytest
from conftest import code, write_nb

import run_notebook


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


# --- Redaction of key values in printed output --------------------------------

FAKE_KEYS = {
    "ANTHROPIC_API_KEY": "sk-ant-fake-anthropic-0123456789",
    "OPENAI_API_KEY": "sk-proj-fake-openai-0123456789",
    "COHERE_API_KEY": "fake-cohere-0123456789",
    "JINAAI_API_KEY": "jina_fake_0123456789",
    "WEAVIATE_URL": "https://abc123.c0.europe-west3.gcp.weaviate.cloud",
    "WEAVIATE_API_KEY": "fake-weaviate-key-0123456789",
}


@pytest.fixture
def fake_keys(monkeypatch):
    for name, value in FAKE_KEYS.items():
        monkeypatch.setenv(name, value)
    return FAKE_KEYS


def test_redact_replaces_every_key_and_the_weaviate_host(fake_keys):
    text = " ".join(fake_keys.values()) + " connecting to abc123.c0.europe-west3.gcp.weaviate.cloud:443"
    out = run_notebook.redact(text)
    for value in fake_keys.values():
        assert value not in out
    assert "abc123" not in out
    assert out.count("***") == 7


def test_redact_skips_empty_and_missing_values(monkeypatch):
    for name in run_notebook.KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert run_notebook.redact("nothing to hide") == "nothing to hide"


def test_redact_finds_the_host_of_a_url_without_a_scheme(monkeypatch):
    for name in run_notebook.KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WEAVIATE_URL", "abc123.c0.europe-west3.gcp.weaviate.cloud")
    assert run_notebook.redact("host abc123.c0.europe-west3.gcp.weaviate.cloud") == "host ***"


def test_redact_survives_a_malformed_weaviate_url(monkeypatch):
    for name in run_notebook.KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WEAVIATE_URL", "https://[invalid-host")
    assert run_notebook.redact("url https://[invalid-host failed") == "url *** failed"


@pytest.fixture
def failing_main(tmp_path, monkeypatch):
    """Runs main() with papermill faked to raise an error whose message is `message`."""
    import sys
    import types

    def run(message):
        def execute_notebook(*_a, **_kw):
            raise RuntimeError(message)

        monkeypatch.setitem(sys.modules, "papermill", types.SimpleNamespace(execute_notebook=execute_notebook))
        entry = {"notebook": "feat/x.ipynb", "title": "X", "docs": "page", "section": "weaviate", "slug": "x"}
        monkeypatch.setattr(run_notebook.ri, "load_index", lambda: {"recipe": [entry]})
        monkeypatch.setattr(sys, "argv", ["run_notebook.py", "./feat/x.ipynb", "--out", str(tmp_path / "run")])
        return run_notebook.main()

    return run


def test_a_failure_prints_no_key(failing_main, fake_keys, capsys):
    message = "Traceback\n" + "\n".join(f"{k}={v}" for k, v in fake_keys.items())
    assert failing_main(message) == 1
    err = capsys.readouterr().err
    assert err.startswith("FAILED feat/x.ipynb: RuntimeError: Traceback")
    for value in fake_keys.values():
        assert value not in err
    assert "weaviate.cloud" not in err


def test_redact_matches_the_host_in_any_case(monkeypatch):
    for name in run_notebook.KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WEAVIATE_URL", "https://ABC123.c0.Europe-West3.gcp.weaviate.cloud")
    text = "url https://ABC123.c0.Europe-West3.gcp.weaviate.cloud, host abc123.c0.europe-west3.gcp.weaviate.cloud"
    assert run_notebook.redact(text) == "url ***, host ***"


def test_redaction_comes_before_the_cut(failing_main, fake_keys, capsys):
    key = fake_keys["OPENAI_API_KEY"]
    # The key ends 10 characters after the cut, so cutting first would print its last 10 characters.
    cut = run_notebook.MAX_ERROR_CHARS
    message = key + "x" * (cut - 10)
    assert failing_main(message) == 1
    err = capsys.readouterr().err
    assert key[-10:] not in err
    assert "***" + "x" * (cut - 10) in err


def test_a_failure_keeps_the_end_of_the_message(failing_main, capsys):
    message = "start of the log\n" + "x" * (2 * run_notebook.MAX_ERROR_CHARS) + "\nValueError: the real error"
    assert failing_main(message) == 1
    err = capsys.readouterr().err
    assert err.rstrip().endswith("ValueError: the real error")
    assert "start of the log" not in err
    assert ": ..." in err


def test_the_passed_line_is_redacted(run_main, monkeypatch, capsys):
    monkeypatch.setenv("WEAVIATE_API_KEY", "1.41.3")  # a value that appears in the PASSED line
    assert run_main(CONNECTED) == 0
    out = capsys.readouterr().out
    assert out.startswith("PASSED feat/x.ipynb:")
    assert "1.41.3" not in out

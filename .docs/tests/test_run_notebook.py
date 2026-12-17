import json
import re
from pathlib import Path

import pytest
from conftest import code, write_nb

import run_notebook
from ci_plan import artifact_name, skip_keyed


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


def test_result_is_written_after_redaction_and_rejects_odd_versions(tmp_path, monkeypatch):
    import sys
    import types

    secret = "s3cretvalue123"
    monkeypatch.setenv("WEAVIATE_API_KEY", secret)
    for alias in run_notebook.ri.KEY_ALIASES:
        monkeypatch.setenv(alias, "")  # main() exports the aliases; this undoes that afterwards

    def execute_notebook(_src, dst, **_kw):
        # A version line that carries the secret: result.json must never see it.
        line = f"Connected: True, Weaviate 1.41.3-{secret}\n"
        write_nb(Path(dst), [code("connect()", [{"output_type": "stream", "name": "stdout", "text": line}])])

    monkeypatch.setitem(sys.modules, "papermill", types.SimpleNamespace(execute_notebook=execute_notebook))
    monkeypatch.setattr(run_notebook, "version_from_server", lambda: None)
    monkeypatch.setattr(run_notebook.ri, "load_index", lambda: {"recipe": []})
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run_notebook.py", "feat/x.ipynb", "--out", str(out)])
    assert run_notebook.main() == 0
    result = (out / "result.json").read_text()
    assert secret not in result
    assert json.loads(result)["/x"]["weaviate"] == "unknown"


@pytest.mark.parametrize("version, expected", [
    ("1.41.3", "1.41.3"),
    ("1.42.0-rc.1", "1.42.0-rc.1"),
    ("1.41.3,", "unknown"),
    ("1.41.3-<b>x</b>", "unknown"),
    ("v1.41.3", "unknown"),
    ("1.41.3\n", "unknown"),
    (None, "unknown"),
])
def test_clean_version(version, expected):
    assert run_notebook.clean_version(version) == expected


def test_versions_never_fall_back_to_a_fixed_value(tmp_path, monkeypatch):
    executed = tmp_path / "executed.ipynb"
    write_nb(executed, [code("print(...)", [{"output_type": "stream", "name": "stdout", "text": "Connected: True, Weaviate 1.41.3\n"}])])
    assert run_notebook.version_from_outputs(executed) == "1.41.3"
    write_nb(executed, [code("x = 1")])
    assert run_notebook.version_from_outputs(executed) is None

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


def test_artifact_names_are_unique_and_safe():
    page = {"notebook": "a/x.ipynb", "docs": "page", "section": "query-agent", "slug": "x"}
    assert artifact_name(page) == "query-agent-x"
    # Two notebooks with the same file name, and two paths that clean up to the same text.
    others = [{"notebook": n, "docs": "repo-only"} for n in ("a/x.ipynb", "b/x.ipynb", "c/y z.ipynb", "c/y-z.ipynb")]
    names = [artifact_name(e) for e in others]
    assert len(set(names) | {"query-agent-x"}) == 5
    assert all(re.fullmatch(r"repo-[A-Za-z0-9._-]+-[0-9a-f]{8}", n) for n in names)
    assert names[0] == artifact_name({"notebook": "a/x.ipynb", "docs": "repo-only"})

"""Execute one notebook in CI with papermill and record a tested-with result.

Usage:
  python .docs/scripts/run_notebook.py NOTEBOOK --out DIR [--timeout 1200]
  python .docs/scripts/run_notebook.py --redact DIR

Runs from the notebook's folder, so relative paths in the notebook work. Exports the legacy
aliases of the Weaviate Cloud credentials (WCD_URL and friends) so older notebooks find them.
The executed notebook is saved as DIR/executed.ipynb.

The Weaviate version comes from the line the template's connection cell prints:
  Connected: True, Weaviate 1.41.3
A run whose output has no such line fails. On success DIR/result.json is
{"<section>/<slug>": {"weaviate", "client", "date"}}.

`--redact DIR` replaces every secret value CI passed in with [REDACTED] in DIR/executed.ipynb
and scans it. If anything is still found, executed.ipynb is deleted. The workflow runs it after
every run, also when the run failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from importlib import metadata
from pathlib import Path

import recipes_index as ri
from lint_notebooks import find_secrets

EXECUTED = "executed.ipynb"
# The line the template's connection cell prints. The version part must look like X.Y.Z[-suffix].
CONNECTED_RE = re.compile(r"^Connected: True, Weaviate (?P<version>\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)$", re.M)
CONNECTED_LINE = "print(f\"Connected: {client.is_ready()}, Weaviate {client.get_meta()['version']}\")"


def weaviate_version(executed: Path) -> str | None:
    """The server version from the template's connection line in the executed notebook."""
    for cell in ri.read_notebook(executed).get("cells", []):
        for o in cell.get("outputs", []):
            text = o.get("text", "") if o.get("output_type") == "stream" else ""
            m = CONNECTED_RE.search("".join(text) if isinstance(text, list) else text)
            if m:
                return m.group("version")
    return None


def client_version() -> str:
    try:
        return metadata.version("weaviate-client")
    except metadata.PackageNotFoundError:
        return "unknown"


def secret_values() -> list[str]:
    """Values of the secrets CI passes in, longest first so a value inside another goes second."""
    names = set(ri.CI_KEYS) | set(ri.KEY_ALIASES)
    values = {os.environ[n] for n in names if os.environ.get(n, "").strip()}
    return sorted(values, key=len, reverse=True)


def parses(text: str) -> bool:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def redact(out_dir: Path) -> bool:
    """Redact secret values in out_dir/executed.ipynb, then scan it. Deletes it if unsafe.

    A file that is not valid JSON (a run cut off mid-write) is deleted, not redacted: escaped
    forms of a value cannot be found reliably in it.
    Returns True when no executed notebook is left or it is clean.
    """
    executed = out_dir / EXECUTED
    if not executed.is_file():
        return True
    try:
        text = executed.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    if not parses(text):
        executed.unlink()
        print(f"Removed {executed}: it is not valid notebook JSON.", file=sys.stderr)
        return False
    for value in secret_values():
        # The notebook JSON escapes some characters (non-ASCII too, depending on the writer),
        # so also redact both escaped forms.
        for form in dict.fromkeys((value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1])):
            text = text.replace(form, "[REDACTED]")
    hits = find_secrets(text)
    if hits or not parses(text):
        executed.unlink()
        why = f"the secrets scan still found {len(hits)} match(es)" if hits else "it is not valid JSON"
        print(f"Removed {executed}: {why} after redaction.", file=sys.stderr)
        return False
    executed.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout", type=int, default=1200, help="per-cell timeout in seconds")
    parser.add_argument("--redact", type=Path, metavar="DIR", help="only redact and scan DIR/executed.ipynb")
    args = parser.parse_args()

    if args.redact:
        redact(args.redact)
        return 0
    if not args.notebook or not args.out:
        parser.error("NOTEBOOK and --out are required unless --redact is given")

    notebook = ri.repo_path(args.notebook)
    entry = next((e for e in ri.page_entries(ri.load_index()) if e["notebook"] == notebook), None)
    if entry is None:
        ri.die(f'{notebook} is not a docs = "page" entry in .docs/index.toml')

    import papermill  # imported late so the other scripts do not need it

    for alias, canonical in ri.KEY_ALIASES.items():
        if os.environ.get(canonical) and not os.environ.get(alias):
            os.environ[alias] = os.environ[canonical]

    nb_path = ri.REPO_ROOT / notebook
    args.out.mkdir(parents=True, exist_ok=True)
    executed = args.out.resolve() / EXECUTED
    try:
        papermill.execute_notebook(
            str(nb_path),
            str(executed),
            cwd=str(nb_path.parent),
            kernel_name="python3",
            execution_timeout=args.timeout,
            progress_bar=False,
        )
    except Exception as exc:
        print(f"FAILED {notebook}: {type(exc).__name__}: {str(exc)[:2000]}", file=sys.stderr)
        return 1

    weaviate = weaviate_version(executed)
    if weaviate is None:
        print(f"FAILED {notebook}: no line `Connected: True, Weaviate X.Y.Z` in the output. "
              f"The connection cell must end with:\n  {CONNECTED_LINE}", file=sys.stderr)
        return 1
    result = {
        f"{entry['section']}/{entry['slug']}": {
            "weaviate": weaviate,
            "client": client_version(),
            "date": dt.date.today().isoformat(),
        }
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASSED {notebook}: {json.dumps(result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Execute one notebook in CI with papermill and record a tested-with result.

Usage: python .docs/scripts/run_notebook.py NOTEBOOK --out DIR [--timeout 1200]

Runs from the notebook's folder, so relative paths in the notebook work. The executed notebook
goes to a temporary file and is not kept.

The Weaviate version comes from the line the template's connection cell prints:
  Connected: True, Weaviate 1.41.3
A run whose output has no such line fails. On success DIR/result.json is
{"<section>/<slug>": {"weaviate", "client", "date"}}.

Everything it prints from the notebook run first has the values of the CI key variables (KEY_VARS)
and the host of WEAVIATE_URL replaced with ***, because log masking only hides exact values.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

import recipes_index as ri

# The line the template's connection cell prints. The version part must look like X.Y.Z[-suffix].
CONNECTED_RE = re.compile(r"^Connected: True, Weaviate (?P<version>\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)$", re.M)
CONNECTED_LINE = "print(f\"Connected: {client.is_ready()}, Weaviate {client.get_meta()['version']}\")"
# The keys CI can give a notebook (CONTRIBUTING.md, "Keys and CI").
KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "COHERE_API_KEY", "JINAAI_API_KEY", "WEAVIATE_URL", "WEAVIATE_API_KEY")
MAX_ERROR_CHARS = 2000


def redact(text: str) -> str:
    """Replace each non-empty key value in the environment, and the host of WEAVIATE_URL, with ***.

    The host is matched in any letter case, because hostnames are case-insensitive.
    """
    values = {os.environ.get(name, "") for name in KEY_VARS}
    url = os.environ.get("WEAVIATE_URL", "")
    try:
        host = (urlsplit(url if "://" in url else f"https://{url}").hostname or "") if url else ""
    except ValueError:  # a malformed URL, such as an unclosed IPv6 bracket
        host = ""
    for value in sorted((values | {host}) - {""}, key=len, reverse=True):  # longest first, so a URL goes before its host
        if value == host:
            text = re.sub(re.escape(value), "***", text, flags=re.IGNORECASE)
        else:
            text = text.replace(value, "***")
    return text


def tail(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    """The last `limit` characters of text. Papermill puts the exception at the end of its message."""
    return text if len(text) <= limit else "..." + text[-limit:]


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook")
    parser.add_argument("--out", type=Path, required=True, help="folder for result.json")
    parser.add_argument("--timeout", type=int, default=1200, help="per-cell timeout in seconds")
    args = parser.parse_args()

    notebook = ri.repo_path(args.notebook)
    entry = next((e for e in ri.page_entries(ri.load_index()) if e["notebook"] == notebook), None)
    if entry is None:
        ri.die(f'{notebook} is not a docs = "page" entry in .docs/index.toml')

    import papermill  # imported late so the other scripts do not need it

    nb_path = ri.REPO_ROOT / notebook
    with tempfile.TemporaryDirectory() as tmp:
        executed = Path(tmp) / "executed.ipynb"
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
            # Redact before cutting, so a cut never leaves part of a key.
            print(f"FAILED {notebook}: {type(exc).__name__}: {tail(redact(str(exc)))}", file=sys.stderr)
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
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(redact(f"PASSED {notebook}: {json.dumps(result)}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

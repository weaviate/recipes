"""Execute one notebook in CI with papermill and record a tested-with result.

Usage:
  python .docs/scripts/run_notebook.py NOTEBOOK --out DIR [--timeout 1200]
  python .docs/scripts/run_notebook.py --redact DIR

Runs from the notebook's folder, so relative paths in the notebook work. Exports the legacy
aliases of the Weaviate Cloud credentials (WCD_URL and friends) so older notebooks find them.
On success writes DIR/result.json: {"<section>/<slug>": {"weaviate", "client", "date"}}.
A version that cannot be read, or does not look like X.Y.Z[-suffix], is recorded as "unknown",
never guessed. result.json is written after the redaction step.

The executed notebook is saved as DIR/executed.ipynb either way. Before it leaves the runner,
every secret value CI passed in (the CI keys in the environment) is replaced with [REDACTED]
and the file is scanned for secrets. If anything is still found, executed.ipynb is deleted
and only result.json remains. `--redact DIR` runs that step on its own, so the workflow can
run it even when the notebook run was cut short.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

import recipes_index as ri
from lint_notebooks import find_secrets

UNKNOWN = "unknown"
EXECUTED = "executed.ipynb"
# The template's connection cell prints this line, so the version comes from the run itself.
CONNECTED_RE = re.compile(r"Connected: True, Weaviate (?P<version>\d+\.\d+\.\d+\S*)")
# What a Weaviate version may look like in result.json (and so on a docs page).
VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?")


def clean_version(version: str | None) -> str:
    """The version if it looks like one, else "unknown"."""
    return version if isinstance(version, str) and VERSION_RE.fullmatch(version) else UNKNOWN


def version_from_outputs(executed: Path) -> str | None:
    """The server version the notebook printed, if it used the template's connection cell."""
    try:
        nb = ri.read_notebook(executed)
    except (OSError, json.JSONDecodeError):
        return None
    for cell in nb.get("cells", []):
        for o in cell.get("outputs", []):
            text = o.get("text", "") if o.get("output_type") == "stream" else ""
            text = "".join(text) if isinstance(text, list) else text
            m = CONNECTED_RE.search(text)
            if m:
                return m.group("version")
    return None


def version_from_server() -> str | None:
    """Ask the Weaviate the notebook used (still running after the run) for its version."""
    candidates: list[tuple[str, str | None]] = [("http://localhost:8080", None), ("http://localhost:8079", None)]
    if os.environ.get("WEAVIATE_URL"):
        url = os.environ["WEAVIATE_URL"]
        url = url if url.startswith("http") else f"https://{url}"
        candidates.append((url.rstrip("/"), os.environ.get("WEAVIATE_API_KEY")))
    for base, key in candidates:
        req = urllib.request.Request(f"{base}/v1/meta")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                version = json.load(resp).get("version")
                if version:
                    return str(version)
        except Exception:
            continue
    return None


def client_version() -> str:
    try:
        return metadata.version("weaviate-client")
    except metadata.PackageNotFoundError:
        return UNKNOWN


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
        print(f"Removed {executed}: it is not valid notebook JSON. Only result.json is kept.", file=sys.stderr)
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
        print(f"Removed {executed}: {why} after redaction. Only result.json is kept.", file=sys.stderr)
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

    import papermill  # imported late so the other scripts do not need it

    for alias, canonical in ri.KEY_ALIASES.items():
        if os.environ.get(canonical) and not os.environ.get(alias):
            os.environ[alias] = os.environ[canonical]

    nb_path = (ri.REPO_ROOT / args.notebook).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    executed = args.out.resolve() / EXECUTED
    entry = next((e for e in ri.entries(ri.load_index()) if e["notebook"] == args.notebook), {})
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
        print(f"FAILED {args.notebook}: {type(exc).__name__}: {str(exc)[:2000]}", file=sys.stderr)
        redact(args.out)
        return 1

    # Redact first, so the version is read from the redacted notebook.
    redact(args.out)
    weaviate = clean_version(version_from_outputs(executed))
    if weaviate == UNKNOWN:
        weaviate = clean_version(version_from_server())
    key = f"{entry.get('section', '')}/{entry.get('slug', Path(args.notebook).stem)}"
    result = {
        key: {
            "weaviate": weaviate,
            "client": client_version(),
            "date": dt.date.today().isoformat(),
        }
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASSED {args.notebook}: {json.dumps(result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

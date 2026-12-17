"""Lint recipe notebooks against the recipe contract (CONTRIBUTING.md).

Usage:
  python .docs/scripts/lint_notebooks.py [NOTEBOOK ...] [--changed-from REF] [--report-only] [--json FILE]

Checks:
  banned   legacy APIs and retired models. Error for docs = "page" notebooks, reported for the rest.
  secret   API keys or bearer tokens in code or saved outputs. Error everywhere.
  budget   verify = "ci" notebooks: a third-party embedding vectorizer or embedding call, more
           than 5 generative call sites, or a `.generate.` query with `single_prompt` whose
           `limit` is above 5 or not a literal (one generative call per result) is an error.
  pin      docs = "page" notebooks: `pip install weaviate-client` without a version bound (warning).
  markdown a markdown cell with 2 or more lines of Python outside a code fence, which renders
           as prose (warning).

With no notebook arguments every notebook in the repo is linted. --changed-from lints only the
notebooks whose .ipynb file changed since REF (strict in CI). --entry-changed-from lists the
notebooks whose index entry changed but whose file did not (CI lints those in report mode).
--pages lints only the docs pages. The exit code is 1 when any error is found, unless
--report-only.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

import recipes_index as ri

BANNED = (
    ("weaviate.Client(", re.compile(r"\bweaviate\.Client\(")),
    ("connect_to_wcs", re.compile(r"\bconnect_to_wcs\b")),
    ("Configure.Vectorizer", re.compile(r"\bConfigure\.Vectorizer\.")),
    ("v3 query builder", re.compile(r"\bclient\.query\.get\(|\.with_near_text\(|\.with_near_vector\(|\.with_bm25\(|\.with_hybrid\(|\.with_where\(|\.with_additional\(")),
    ("v3 schema API", re.compile(r"\bclient\.schema\.(create_class|create|get|delete_class|delete_all)\(")),
    ("v3 batch API", re.compile(r"\bclient\.batch\.(configure|add_data_object)\(")),
    ("retired model", re.compile(r"gpt-3\.5|text-davinci|text-curie|text-babbage|text-ada-001|claude-2|claude-instant|claude-3-(?!5|7)|claude-3-5-sonnet-2024|command-nightly|command-light")),
)

SECRETS = (
    ("OpenAI or Anthropic key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{24,}=*")),
    (
        "hard-coded key",
        re.compile(
            r"""(?i)\b[\w-]*(?:api[_-]?key|secret|token|password)[\w-]*["']?\s*[:=]\s*["'](?P<val>[A-Za-z0-9_\-./+]{24,})["']"""
        ),
    ),
)
# Checked only against the value of a generic "hard-coded key", never a provider-specific token.
# An all-caps env var name (OPENAI_API_KEY) is exempt, case-sensitively.
PLACEHOLDER = re.compile(r"(?i)your|xxxx|replace|example|dummy|placeholder|<|\*\*\*|_here|(?-i:^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$)")

# Embedding modules that run locally or on Weaviate itself, so CI can use them without a provider key.
LOCAL_VECTORIZERS = {"weaviate", "transformers", "ollama", "contextionary", "gpt4all", "model2vec",
                     "clip", "bind", "neural", "centroid", "self_provided", "none"}
VECTORIZER_RE = re.compile(r"\bConfigure\.(?:Vectors|NamedVectors|MultiVectors|Vectorizer)\.(?:text2vec|multi2vec|img2vec|ref2vec|text2multivec|multi2multivec)_(\w+)")
EMBED_CALL_RE = re.compile(r"\.embeddings\.create\(|\bco\.embed\(|cohere_client\.embed\(|\bvo\.embed\(|voyageai\.Client\(")
GENERATIVE_RE = re.compile(
    r"\.generate\.(?:near_text|near_vector|near_object|near_image|near_media|hybrid|bm25|fetch_objects|fetch_object_by_id)\("
    r"|\.chat\.completions\.create\(|\.messages\.create\(|\.responses\.create\(|\.generate_content\(|\bco\.chat\("
)
MAX_GENERATIVE = 5
# A `.generate.<query>(` call. fetch_object_by_id returns one object, so it has no fan-out.
GENERATE_QUERY_RE = re.compile(r"\.generate\.(?P<method>near_text|near_vector|near_object|near_image|near_media|hybrid|bm25|fetch_objects)\(")
LIMIT_RE = re.compile(r"\blimit\s*=\s*(?P<val>[^,)\s]+)")
# Statements that do not read as prose. A method call (`a.b(...)`) and an annotated assignment
# with a value also count. A bare annotation (`Note: important`) is prose.
CODE_STATEMENTS = (ast.Assign, ast.AugAssign, ast.Import, ast.ImportFrom)
PIP_CLIENT_RE = re.compile(r"pip install[^\n]*?\bweaviate-client(?:\[[^\]]*\])?(?P<spec>[<>=!~][^\s\"']*)?")


@dataclass
class Finding:
    level: str  # error | warning | info
    check: str
    message: str
    cell: int | None = None

    def __str__(self) -> str:
        where = f"cell {self.cell}: " if self.cell is not None else ""
        return f"{self.level}: [{self.check}] {where}{self.message}"


@dataclass
class Result:
    notebook: str
    docs: str
    verify: str
    findings: list[Finding] = field(default_factory=list)

    def count(self, level: str) -> int:
        return sum(1 for f in self.findings if f.level == level)


def output_texts(cell: dict):
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            t = o.get("text", "")
            yield "".join(t) if isinstance(t, list) else t
        elif o.get("output_type") == "error":
            yield f"{o.get('ename', '')}: {o.get('evalue', '')}"
        for mime, val in o.get("data", {}).items():
            if mime.startswith("text/") or mime == "application/json":
                yield "".join(val) if isinstance(val, list) else json.dumps(val) if not isinstance(val, str) else val


def strip_comments(code: str) -> str:
    """Code without comments, trailing ones too. A `#` inside a string is kept."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError):
        # IPython magics or partial code: drop full-line comments only.
        return "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#"))
    lines = io.StringIO(code).readlines()
    for tok in reversed(tokens):
        if tok.type == tokenize.COMMENT:
            (row, col), (_, end) = tok.start, tok.end
            lines[row - 1] = lines[row - 1][:col] + lines[row - 1][end:]
    return "".join(lines)


def python_lines_outside_fences(markdown: str) -> list[str]:
    """Lines of a markdown cell, outside code fences, that parse as a Python statement."""
    hits: list[str] = []
    fence_open: str | None = None
    for line in markdown.split("\n"):
        s = line.strip()
        fm = re.match(r"^(`{3,}|~{3,})", s)
        if fence_open is None and fm:
            fence_open = fm.group(1)
            continue
        if fence_open is not None:
            if len(s) >= len(fence_open) and set(s) == {fence_open[0]}:
                fence_open = None
            continue
        if not s or s.startswith(("#", "|", ">", "-", "*", "!", "[", "<")):
            continue
        try:
            body = ast.parse(s).body
        except SyntaxError:
            continue
        if len(body) == 1 and (isinstance(body[0], CODE_STATEMENTS) or (
                isinstance(body[0], ast.AnnAssign) and body[0].value is not None) or (
                isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call)
                and isinstance(body[0].value.func, ast.Attribute))):
            hits.append(s)
    return hits


def call_args(code: str, open_paren: int) -> str:
    """The text between the parenthesis at open_paren and its match (to the end if unbalanced)."""
    depth = 0
    for i in range(open_paren, len(code)):
        ch = code[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return code[open_paren + 1:i]
    return code[open_paren + 1:]


def single_prompt_fanout(code: str) -> list[str]:
    """Problems with `.generate.` queries that run single_prompt over too many results."""
    problems = []
    for m in GENERATE_QUERY_RE.finditer(code):
        args = call_args(code, m.end() - 1)
        if not re.search(r"\bsingle_prompt\s*=", args):
            continue
        lm = LIMIT_RE.search(args)
        val = lm.group("val") if lm else None
        if val is None or not val.isdigit():
            problems.append(f"`.generate.{m.group('method')}(` with single_prompt and no literal limit: "
                            f"single_prompt makes one generative call per result, set limit <= {MAX_GENERATIVE}")
        elif int(val) > MAX_GENERATIVE:
            problems.append(f"`.generate.{m.group('method')}(` with single_prompt and limit={val}: "
                            f"one generative call per result, CI budget is {MAX_GENERATIVE}")
    return problems


def find_secrets(text: str) -> list[str]:
    hits = []
    for name, pat in SECRETS:
        for m in pat.finditer(text):
            val = m.groupdict().get("val")
            if val is not None and PLACEHOLDER.search(val):
                continue
            val = val or m.group(0)
            hits.append(f"{name} ({val[:6]}...)")
    return hits


def lint(path: str, entry: dict | None, root: Path) -> Result:
    entry = entry or {}
    res = Result(path, entry.get("docs", "repo-only"), entry.get("verify", "manual"))
    try:
        nb = ri.read_notebook(root / path)
    except (OSError, json.JSONDecodeError) as exc:
        res.findings.append(Finding("error", "parse", f"cannot read notebook: {exc}"))
        return res
    is_page = res.docs == "page"
    generative = 0
    for i, cell in enumerate(nb.get("cells", [])):
        src = ri.cell_source(cell)
        if cell.get("cell_type") == "markdown":
            stray = python_lines_outside_fences(src)
            if len(stray) >= 2:
                res.findings.append(Finding("warning", "markdown", f"{len(stray)} lines of Python outside a code fence "
                                            f"(`{stray[0][:40]}`): make it a code cell or fence it", i))
        if cell.get("cell_type") == "code":
            code = strip_comments(src)
            for name, pat in BANNED:
                for m in pat.finditer(code):
                    res.findings.append(Finding("error" if is_page else "info", "banned", f"{name}: `{m.group(0)}`", i))
            for hit in find_secrets(src):
                res.findings.append(Finding("error", "secret", f"{hit} in code", i))
            for out in output_texts(cell):
                for hit in find_secrets(out):
                    res.findings.append(Finding("error", "secret", f"{hit} in saved output", i))
            if res.verify == "ci":
                for m in VECTORIZER_RE.finditer(code):
                    module = m.group(1)
                    if module not in LOCAL_VECTORIZERS and module.split("_")[0] not in LOCAL_VECTORIZERS:
                        res.findings.append(Finding("error", "budget", f"third-party embedding vectorizer `{m.group(0)}`; CI may not call embedding providers", i))
                for m in EMBED_CALL_RE.finditer(code):
                    res.findings.append(Finding("error", "budget", f"embedding API call `{m.group(0)}`", i))
                generative += len(GENERATIVE_RE.findall(code))
                for problem in single_prompt_fanout(code):
                    res.findings.append(Finding("error", "budget", problem, i))
            if is_page:
                for m in PIP_CLIENT_RE.finditer(src):
                    if not m.group("spec") or "<" not in m.group("spec"):
                        res.findings.append(Finding("warning", "pin", "pin weaviate-client with a lower and upper bound, e.g. \"weaviate-client>=4.18,<5\"", i))
    if res.verify == "ci" and generative > MAX_GENERATIVE:
        res.findings.append(Finding("error", "budget", f"{generative} generative call sites (CI budget is {MAX_GENERATIVE})"))
    return res


def git_lines(root: Path, *args: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout
    return [p for p in out.splitlines() if p]


def changed_notebooks(ref: str, root: Path) -> list[str]:
    """Notebooks whose .ipynb file changed since REF. Index-only changes are not included."""
    paths = git_lines(root, "diff", "--name-only", "--diff-filter=ACMR", f"{ref}...HEAD", "--", "*.ipynb")
    return sorted(p for p in paths if not p.startswith(ri.EXCLUDED_DIRS))


def entry_changed_notebooks(ref: str, root: Path) -> list[str]:
    """Notebooks whose index entry changed since REF while the notebook file itself did not."""
    base = subprocess.run(["git", "-C", str(root), "show", f"{ref}:.docs/index.toml"], capture_output=True, text=True)
    old: dict[str, dict] = {}
    if base.returncode == 0:
        try:
            old = {e["notebook"]: e for e in ri.entries(ri.tomllib.loads(base.stdout)) if "notebook" in e}
        except Exception:
            old = {}
    files = set(changed_notebooks(ref, root))
    out = []
    for e in ri.entries(ri.load_index(root / ".docs" / "index.toml")):
        nb = e["notebook"]
        if nb not in files and old.get(nb) != e and (root / nb).is_file():
            out.append(nb)
    return sorted(out)


def table(results: list[Result], show_all: bool) -> str:
    rows = ["| notebook | docs | verify | errors | warnings | info | first problem |", "|---|---|---|---|---|---|---|"]
    for r in results:
        if not show_all and not r.findings:
            continue
        first = next((f for lvl in ("error", "warning", "info") for f in r.findings if f.level == lvl), None)
        msg = str(first).replace("|", "\\|") if first else ""
        rows.append(f"| {r.notebook} | {r.docs} | {r.verify} | {r.count('error')} | {r.count('warning')} | {r.count('info')} | {msg[:120]} |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebooks", nargs="*")
    parser.add_argument("--changed-from", metavar="REF", help="lint only notebooks whose file changed since REF")
    parser.add_argument("--entry-changed-from", metavar="REF",
                        help="lint only notebooks whose index entry, not file, changed since REF")
    parser.add_argument("--pages", action="store_true", help="lint only docs = \"page\" notebooks")
    parser.add_argument("--report-only", action="store_true", help="always exit 0")
    parser.add_argument("--json", type=Path, help="write all findings as JSON")
    parser.add_argument("--verbose", "-v", action="store_true", help="list every finding")
    args = parser.parse_args()

    root = ri.REPO_ROOT
    by_nb = {e["notebook"]: e for e in ri.entries(ri.load_index())}
    if args.notebooks:
        targets = [Path(p).resolve().relative_to(root).as_posix() if Path(p).is_absolute() else p for p in args.notebooks]
    elif args.changed_from:
        targets = changed_notebooks(args.changed_from, root)
    elif args.entry_changed_from:
        targets = entry_changed_notebooks(args.entry_changed_from, root)
    elif args.pages:
        targets = sorted(e["notebook"] for e in by_nb.values() if e["docs"] == "page")
    else:
        targets = ri.list_notebooks(root)

    results = [lint(nb, by_nb.get(nb), root) for nb in targets]
    small = len(results) <= 20
    print(table(results, show_all=small))
    if args.verbose or small:
        for r in results:
            for f in r.findings:
                print(f"{r.notebook}: {f}")

    errors = sum(r.count("error") for r in results)
    warnings = sum(r.count("warning") for r in results)
    bad = sum(1 for r in results if r.count("error"))
    print(f"\n{len(results)} notebooks linted: {errors} errors in {bad} notebooks, {warnings} warnings, "
          f"{sum(r.count('info') for r in results)} legacy patterns reported")
    if args.json:
        args.json.write_text(json.dumps(
            [{"notebook": r.notebook, "docs": r.docs, "verify": r.verify,
              "findings": [f.__dict__ for f in r.findings]} for r in results], indent=2) + "\n")
    if errors and not args.report_only:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

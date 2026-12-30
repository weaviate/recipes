"""Lint recipe notebooks against the recipe contract (CONTRIBUTING.md).

Usage:
  python .docs/scripts/lint_notebooks.py [NOTEBOOK ...] [--changed-from REF] [--pages] [--report-only]

Checks:
  banned   legacy APIs and retired models. Error for docs = "page" notebooks, reported for the rest.
  secret   API keys or bearer tokens in any cell or saved output (tracebacks too). Error everywhere.
  budget   verify = "ci" notebooks: a third-party embedding vectorizer or embedding call, more
           than 5 generative call sites, or a `.generate.` query with `single_prompt` whose
           `limit` is above 5 or not a literal (one generative call per result) is an error.
  pin      docs = "page" notebooks: `pip install weaviate-client` without a version bound (warning).
           verify = "ci" notebooks with `keys`: every package of every `%pip` or `!pip install` line
           (pip3.12, `python3.12 -m pip`, `{sys.executable} -m pip`, a path to pip, `uv pip install`,
           `uv add`, options before `install`, `x = !pip install`, lines of a %%bash, %%sh or
           %%shell cell) not pinned with `==`
           to one version, and any `-r`, `-c` or `-e` source, is an error. So are another index
           (`-i`, `--index-url`, `--extra-index-url`, `-f`, `--find-links`, `--trusted-host`,
           PIP_INDEX_URL and the like), conda or mamba installs, a `pip install` inside another shell command, and a
           subprocess, os.system, pip.main or get_ipython() call whose own arguments name pip,
           conda, mamba or uv. That call check cannot see aliases or commands built elsewhere.
           These recipes receive API keys in CI. This replaces the warning for them. Exact pins
           reduce the dependency risk, but they do not remove it: dependencies of dependencies are not pinned.

Shape checks, docs = "page" notebooks only (the skeleton in CONTRIBUTING.md, "Shape of a docs recipe"):
  title      the first cell starts with one H1 equal to the index title, and it is the only H1. Error.
  docs-link  the first cell has `Read this recipe in the [Weaviate docs](<page URL>).` Error.
  lead-in    every code cell (empty ones skipped) follows a markdown cell with at least one line of
             visible text: not a heading, image, HTML comment, horizontal rule or lone HTML tag. Error.
  headings   the H2s Prerequisites, Set up, Clean up and Next steps, each once, compared on their
             plain text (ATX or setext), Clean up and Next steps last, no numbered H2s ("1.",
             "2)", "3:" or "Step 4"), no skipped heading levels. Error. Title Case H2s and H3s: warning.
  next-steps at least 3 different docs pages linked under Next steps: https://docs.weaviate.io/<path>,
             compared without query, fragment or trailing slash. Inline, HTML and reference links count. Error.
  output     a rendered output block over 40 lines. The blocks are the converter's (output_blocks):
             a cell's consecutive stdout chunks are one block, stderr is not shown, and each text,
             error or Markdown result is its own block. Images are not counted. Error.
  index      the index title over 45 characters or a description outside 140 to 160. Warning.
  style      emoji in a markdown cell, or a byline under the H1. Warning.

With no notebook arguments every notebook in the repo is linted, listed in the index or not.
--changed-from lints the notebooks whose .ipynb changed since REF or whose index entry is new or
changed a field the lint reads (docs, verify, keys, title, description, section or slug), and every docs
page when the lint, the converter or recipes_index.py changed (strict in CI). --pages lints only
the docs pages. The exit code is 1 when any error is found, unless --report-only.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shlex
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import recipes_index as ri
from notebook_converter import COLAB_BADGE_RES, COMMENT_RE, HTML_TAGS, fenced_lines, output_blocks, output_lines

BANNED = (
    ("weaviate.Client(", re.compile(r"\bweaviate\.Client\(")),
    ("connect_to_wcs", re.compile(r"\bconnect_to_wcs\b")),
    ("Configure.Vectorizer", re.compile(r"\bConfigure\.Vectorizer\.")),
    ("v3 query builder", re.compile(r"\bclient\.query\.get\(|\.with_near_text\(|\.with_near_vector\(|\.with_bm25\(|\.with_hybrid\(|\.with_where\(|\.with_additional\(")),
    ("v3 schema API", re.compile(r"\bclient\.schema\.(create_class|create|get|delete_class|delete_all)\(")),
    ("v3 batch API", re.compile(r"\bclient\.batch\.(configure|add_data_object)\(")),
    ("retired model", re.compile(r"gpt-3\.5|text-davinci|text-curie|text-babbage|text-ada-001|claude-2|claude-instant|claude-3-|command-nightly|command-light")),
    # OpenAI and Anthropic models retired by December 2026. Bedrock and Vertex keep their own
    # schedule, so "anthropic.claude-..." and "claude-...@date" don't match.
    ("retired model", re.compile(
        r"(?<![\w.-])(?:gpt-4(?:-turbo|-0125-preview|-1106-preview|-0613)?|gpt-4\.1-nano|gpt-5(?:-mini|-nano|-pro)?"
        r"|claude-(?:opus|sonnet)-4-(?:0|20250514)|claude-opus-4-1(?:-20250805)?|claude-sonnet-4-5(?:-20250929)?)(?:-20\d\d-\d\d-\d\d)?(?![\w.@-])"
    )),
    # Quoted only: a bare o1 or o3 can be a variable.
    ("retired model", re.compile(r"(?<=[\"'/:])(?:o1|o1-pro|o3|o3-mini|o3-pro|o4-mini)(?:-20\d\d-\d\d-\d\d)?(?=[\"'])")),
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
            r"""(?i)\b(?P<name>[\w-]*(?:api[_-]?key|secret|token|password)[\w-]*)["']?\]?\s*[:=]\s*["'](?P<val>[A-Za-z0-9_\-./+]{24,}=*)["']"""
        ),
    ),
    (
        "hard-coded Weaviate key",
        # Positional only: `api_key="..."` is already a generic hard-coded key.
        re.compile(r"""\b(?:Auth\.api_key|AuthApiKey)\(\s*["'](?P<val>[A-Za-z0-9_\-./+]{16,}=*)["']"""),
    ),
)
# Names that hold a model, file or resource name, not a credential (tokenizer_name, token_file).
# Anchored at the end, so HF_TOKENIZER_TOKEN and tokenizer_api_key are still checked.
NON_SECRET_NAME = re.compile(r"(?i)(?:tokeni[sz]er|_(?:name|file|path|dir|url|uri))$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Checked only against the value of a generic or Weaviate key, never a provider-specific token.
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
PIP_CLIENT_RE = re.compile(r"pip install[^\n]*?\bweaviate-client(?:\[[^\]]*\])?(?P<spec>[<>=!~][^\s\"']*)?")
# Options before the subcommand, each with an optional value: `-q`, `--index-url URL`.
OPTS_BEFORE = r"(?:\s+-\S+(?:\s+(?!install\b|add\b)[^-\s]\S*)?)*"
# The install command of a line: pip, pip3 or pip3.12 (a path to it too), `python3.12 -m pip`,
# `{sys.executable} -m pip` or `uv pip`, with options before `install`. Or `uv add`.
PIP_CMD = (r"(?:sudo\s+)?(?:[A-Za-z_]\w*=\S*\s+)*"  # sudo and VAR=value prefixes
           r"(?:(?:[\"']?\{sys\.executable\}[\"']?|(?:\S*/)?python(?:\d+(?:\.\d+)?)?)\s+-m\s+|(?:\S*/)?uv\s+(?=pip\b))?"
           r"(?:(?:\S*/)?pip(?:\d+(?:\.\d+)?)?(?P<pre>{OPTS})\s+install\b|(?:\S*/)?uv(?P<pre_uv>{OPTS})\s+add\b)".replace("{OPTS}", OPTS_BEFORE))
# A `%pip` or `!` line, also when its output is assigned: `x = !pip install y`.
MAGIC_START = r"^\s*(?:[A-Za-z_][\w.]*\s*=\s*)?[%!]"
# A `%pip` or `!` install line. In a %%bash, %%sh or %%shell (Colab) cell, every line is a shell line.
PIP_LINE_RE = re.compile(MAGIC_START + r"\s*" + PIP_CMD + r"(?P<args>.*)$")
SHELL_PIP_LINE_RE = re.compile(r"^\s*" + PIP_CMD + r"(?P<args>.*)$")
SHELL_CELL_RE = re.compile(r"^\s*%%(?:bash|shell|sh|script\s+(?:ba)?sh)\b")
# A conda or mamba install, which the exact-pin rule does not accept.
CONDA_LINE_RE = re.compile(r"^\s*(?:(?:[A-Za-z_][\w.]*\s*=\s*)?[%!]\s*)?(?:sudo\s+)?(?:\S*/)?(?:conda|mamba|micromamba)\s+(?:-\S+\s+)*install\b")
# `pip install` anywhere in a shell line, for installs the line patterns above do not parse
# (`!echo $(pip install x)`, `!cd d && pip install x`).
ANY_PIP_INSTALL_RE = re.compile(r"\b(?:pip\d*(?:\.\d+)?|uv)" + OPTS_BEFORE + r"\s+(?:install|add)\b")
# Python calls that can run pip: subprocess, os.system, os.popen, os.exec*, os.spawn*, pip.main and
# IPython's system and magic calls. The check reads the call's own arguments only: it cannot see an
# alias (`from subprocess import run`), a command built in a variable or another cell, or runpy.
SHELL_CALL_RE = re.compile(r"\b(?:subprocess\.(?:run|call|check_call|check_output|Popen|getoutput|getstatusoutput)"
                           r"|os\.(?:system|popen|exec\w*|spawn\w*)|pip\.main|get_ipython\(\)\.(?:system|run_line_magic|run_cell_magic))\s*\(")
INSTALLER_RE = re.compile(r"\b(?:pip\d*(?:\.\d+)?|conda|mamba|uv)\b")
# Settings that point pip or uv at another index.
INDEX_ENV_RE = re.compile(r"\b(?:PIP_INDEX_URL|PIP_EXTRA_INDEX_URL|PIP_FIND_LINKS|UV_INDEX_URL|UV_EXTRA_INDEX_URL"
                          r"|UV_INDEX|UV_DEFAULT_INDEX|UV_FIND_LINKS)\b")
EXACT_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==(?P<version>[A-Za-z0-9.+!_-]+)$")
# pip and uv options that take packages from somewhere other than the default index.
PIP_INDEX_OPTIONS = {"-i", "--index-url", "--extra-index-url", "-f", "--find-links", "--index", "--default-index",
                     "--trusted-host"}
# pip options followed by a value that is not a package.
PIP_VALUE_OPTIONS = {"-t", "--target", "--prefix", "--root", "--upgrade-strategy", "--platform", "--python-version",
                     "--implementation", "--abi", "--only-binary", "--no-binary", "--progress-bar", "--src",
                     "--timeout", "--retries", "--cache-dir", "--log", "--config-settings", "-C", "--proxy", "--cert"}
# pip options whose value is a requirement source the lint cannot check.
PIP_SOURCE_OPTIONS = {"-r", "--requirement", "-c", "--constraint", "-e", "--editable"}
# The same options in their one-letter form, for clusters such as `-qUi URL`.
SHORT_INDEX, SHORT_SOURCE, SHORT_VALUE = "if", "rce", "tC"
DEFAULT_INDEX_MSG = "packages must come from the default index (PyPI)"

# --- Shape of a docs page ---

HEADING_RE = re.compile(r"^ {0,3}(?P<hashes>#{1,6})[ \t]+(?P<text>.*?)(?:[ \t]+#+)?[ \t]*$")
REQUIRED_H2 = ("Prerequisites", "Set up", "Clean up", "Next steps")
SETEXT_RE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
# Lines a setext underline does not turn into a heading: list items, quotes and table rows.
NOT_PARAGRAPH_RE = re.compile(r"^\s*(?:[-*+][ \t]|\d+[.)][ \t]|>|\|)")
# "1. Run", "2) Run", "3: Run" or "Step 4". Not "3 ways to search" or "1:1 mapping".
NUMBERED_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.):](?:\s|$)|step\s*\d+\b)", re.IGNORECASE)
INLINE_URL_RE = re.compile(r"\]\(\s*<?(https?://[^)\s>]*)|href=[\"']([^\"']*)")
REF_DEF_RE = re.compile(r"^ {0,3}\[(?P<label>[^\]]+)\]:[ \t]*<?(?P<url>[^\s>]+)>?")
REF_USE_RE = re.compile(r"\[(?P<text>[^\]]*)\]\[(?P<label>[^\]]*)\]")
MIN_NEXT_STEPS = 3
MAX_OUTPUT_LINES = 40
TITLE_MAX = 45
DESCRIPTION_RANGE = (140, 160)
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\uFE0F]")
# "By Jane Doe", "Author: Jane", "Notebook author: Jane", "Written by Jane" or "Authored by Jane".
# Not a sentence such as "By default, ...", "By Weaviate, a vector DB." or "Authors and roles are ...".
BYLINE_RE = re.compile(
    r"^[*_\s]*(?:(?i:(?:\w+[ \t]+)?authors?[*_]*[ \t]*:|(?:written|authored|created)[ \t]+by[ \t]+[*_]*\S)"
    r"|By[*_]*[ \t]+[*_]*(?:[@\[]|[A-Z][\w.'’-]*[ \t]+[A-Z]))"
)
# A line with no visible text: an image, a lone HTML tag or a horizontal rule. A `<placeholder>` is text.
NON_TEXT_LINE_RE = re.compile(
    r"^\s*(?:!\[[^\]]*\]\([^)]*\)|</?(?i:" + "|".join(sorted(HTML_TAGS)) + r")\b[^>]*>|([-*_])(?:[ \t]*\1){2,})\s*$"
)
# Capitalised words that may stay capitalised in a sentence-case heading.
PROPER_NOUNS = {
    "Weaviate", "Cloud", "Embeddings", "Embedded", "Query", "Transformation", "Personalization", "Agent", "Agents",
    "Hugging", "Face", "Colab", "Google", "Docker", "Compose", "Python", "TypeScript", "Claude", "Anthropic",
    "Ollama", "Cohere", "Gemini", "Mistral", "Jina", "Voyage", "Nvidia", "Azure", "Amazon", "Bedrock",
    "Transformers", "English", "Llama", "Kubernetes", "Helm", "Jupyter", "Markdown", "Wikipedia", "Console",
}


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
            # Tracebacks echo the failing source line, colored with ANSI codes that split tokens.
            yield ANSI_RE.sub("", "\n".join(o.get("traceback", [])))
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


def split_args(text: str) -> list[str]:
    try:
        return shlex.split(text, comments=True)
    except ValueError:  # unbalanced quotes
        return [text.strip()]


def pip_install_args(src: str) -> list[list[str]]:
    """The arguments of each pip install line in a code cell, with `\\` continuations joined.

    Options before `install` come first. In a %%bash or %%sh cell, lines need no `!`.
    """
    lines = src.replace("\\\r\n", " ").replace("\\\n", " ").splitlines()
    line_re = SHELL_PIP_LINE_RE if lines and SHELL_CELL_RE.match(lines[0]) else PIP_LINE_RE
    out = []
    for line in lines:
        m = line_re.match(line)
        if m:
            out.append(split_args(m.group("pre") or m.group("pre_uv") or "") + split_args(m.group("args")))
    return out


def short_option(arg: str) -> tuple[str, bool] | None:
    """For a cluster of one-letter options such as `-qUi`, the kind of the first one that takes a
    value ("index", "source" or "value") and whether its value is the next argument."""
    if not re.match(r"^-[A-Za-z]", arg):
        return None
    for i, ch in enumerate(arg[1:], start=1):
        for kind, letters in (("index", SHORT_INDEX), ("source", SHORT_SOURCE), ("value", SHORT_VALUE)):
            if ch in letters:
                return kind, i == len(arg) - 1
    return None


def install_problems(src: str) -> list[tuple[str, str]]:
    """Problems with how a code cell installs packages, as (kind, text): "pin" for a requirement that
    is not `name==version` or `name[extras]==version` (text is the requirement), "index" for another
    index (text is the option), "other" for an install the lint cannot check (text is the reason)."""
    problems = []
    for args in pip_install_args(src):
        skip_next = False
        for arg in args:
            if skip_next:
                skip_next = False
                continue
            option = arg.split("=", 1)[0]
            short = short_option(arg) if not arg.startswith("--") else None
            if option in PIP_INDEX_OPTIONS or (short and short[0] == "index"):
                problems.append(("index", f"`{arg}`"))
                skip_next = "=" not in arg if short is None else short[1]
            elif option in PIP_SOURCE_OPTIONS or (short and short[0] == "source"):
                problems.append(("pin", f"`{arg}`" + ("" if "=" in arg else " <file or path>")))
                skip_next = "=" not in arg if short is None else short[1]
            elif option in PIP_VALUE_OPTIONS or (short and short[0] == "value"):
                skip_next = "=" not in arg if short is None else short[1]
            elif arg.startswith("-"):
                continue
            elif not EXACT_PIN_RE.match(arg):
                problems.append(("pin", f"`{arg}`"))

    lines = src.replace("\\\r\n", " ").replace("\\\n", " ").splitlines()
    shell_cell = bool(lines) and SHELL_CELL_RE.match(lines[0])
    line_re = SHELL_PIP_LINE_RE if shell_cell else PIP_LINE_RE
    for line in lines[1:] if shell_cell else lines:
        if not (shell_cell or re.match(MAGIC_START, line)) or line.lstrip().startswith("#"):
            continue
        if CONDA_LINE_RE.match(line):
            problems.append(("other", f"`{line.strip()}` installs with conda or mamba. Use `%pip install` with exact pins"))
        elif not line_re.match(line) and ANY_PIP_INSTALL_RE.search(line):
            problems.append(("other", f"`{line.strip()}` installs in a form the lint cannot check. Use a plain `%pip install` line"))
    code = strip_comments(src)
    if not shell_cell:
        for m in SHELL_CALL_RE.finditer(code):
            if INSTALLER_RE.search(call_args(code, m.end() - 1)):
                problems.append(("other", f"`{m.group(0)}` runs an installer. Use a `%pip install` line with exact pins"))
    for m in INDEX_ENV_RE.finditer(code):
        problems.append(("index", f"`{m.group(0)}`"))
    return problems


def unpinned_packages(src: str) -> list[str]:
    """Each requirement in the cell's pip install lines that is not `name==version` or `name[extras]==version`."""
    return [text for kind, text in install_problems(src) if kind == "pin"]


def find_secrets(text: str) -> list[str]:
    hits = []
    for name, pat in SECRETS:
        for m in pat.finditer(text):
            val, key_name = m.groupdict().get("val"), m.groupdict().get("name")
            if val is not None and PLACEHOLDER.search(val):
                continue
            if key_name is not None and NON_SECRET_NAME.search(key_name):
                continue
            val = val or m.group(0)
            hits.append(f"{name} ({val[:6]}...)")
    return hits


def lint(path: str, entry: dict | None, root: Path) -> Result:
    entry = entry or {}
    res = Result(path, entry.get("docs", "unlisted"), entry.get("verify", "manual"))
    try:
        nb = ri.read_notebook(root / path)
    except (OSError, json.JSONDecodeError) as exc:
        res.findings.append(Finding("error", "parse", f"cannot read notebook: {exc}"))
        return res
    is_page = res.docs == "page"
    keyed_ci = res.verify == "ci" and bool(entry.get("keys"))
    generative = 0
    for i, cell in enumerate(nb.get("cells", [])):
        src = ri.cell_source(cell)
        kind = cell.get("cell_type")
        for hit in find_secrets(src):
            res.findings.append(Finding("error", "secret", f"{hit} in {'code' if kind == 'code' else f'{kind} cell'}", i))
        if kind == "code":
            code = strip_comments(src)
            for name, pat in BANNED:
                for m in pat.finditer(code):
                    res.findings.append(Finding("error" if is_page else "info", "banned", f"{name}: `{m.group(0)}`", i))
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
            if keyed_ci:
                for kind, text in install_problems(src):
                    if kind == "pin":
                        msg = (f"{text} is not pinned to an exact version with `==`. "
                               "This recipe receives API keys in CI, so every package it installs needs an exact pin")
                    elif kind == "index":
                        msg = f"{text}: {DEFAULT_INDEX_MSG}, because this recipe receives API keys in CI"
                    else:
                        msg = f"{text}. This recipe receives API keys in CI"
                    res.findings.append(Finding("error", "pin", msg, i))
            elif is_page:
                for m in PIP_CLIENT_RE.finditer(src):
                    if not m.group("spec") or "<" not in m.group("spec"):
                        res.findings.append(Finding("warning", "pin", "pin weaviate-client with a lower and upper bound, e.g. \"weaviate-client>=4.18,<5\"", i))
    if res.verify == "ci" and generative > MAX_GENERATIVE:
        res.findings.append(Finding("error", "budget", f"{generative} generative call sites (CI budget is {MAX_GENERATIVE})"))
    if is_page:
        res.findings.extend(shape(nb.get("cells", []), entry))
    return res


def visible_markdown(source: str) -> str:
    """A markdown cell without its HTML comments, as the converter drops them. Code fences are kept."""
    lines = source.split("\n")
    flags = fenced_lines(lines)[0]
    fenced = iter([line for line, f in zip(lines, flags) if f])
    masked = COMMENT_RE.sub("", "\n".join("\x01" if f else line for line, f in zip(lines, flags)))
    return re.sub("\x01", lambda _: next(fenced), masked)


def cell_lines(source: str) -> list[tuple[str, str, int, str]]:
    """(kind, line, level, text) for each visible line of a markdown cell.

    kind is "fenced", "blank", "heading" (level and text set), "underline" (the rest of a setext
    heading) or "text".
    """
    lines = visible_markdown(source).split("\n")
    out: list[tuple[str, str, int, str]] = []
    for line, fenced in zip(lines, fenced_lines(lines)[0]):
        if fenced:
            out.append(("fenced", line, 0, ""))
        elif not line.strip():
            out.append(("blank", line, 0, ""))
        elif m := HEADING_RE.match(line):
            out.append(("heading", line, len(m.group("hashes")), m.group("text").strip()))
        elif SETEXT_RE.match(line) and out and out[-1][0] == "text" and not NOT_PARAGRAPH_RE.match(out[-1][1]):
            # The paragraph above the underline is the heading.
            start = len(out)
            while start and out[start - 1][0] == "text":
                start -= 1
            para = [o[1] for o in out[start:]]
            level = 1 if line.strip()[0] == "=" else 2
            out[start:] = [("heading", para[0], level, " ".join(p.strip() for p in para))] + [("underline", p, 0, "") for p in para[1:]]
            out.append(("underline", line, 0, ""))
        else:
            out.append(("text", line, 0, ""))
    return out


def markdown_lines(cells: list):
    """(cell, kind, line, level, text) for every line of the markdown cells (see cell_lines)."""
    for i, cell in enumerate(cells):
        if cell.get("cell_type") == "markdown":
            for kind, line, level, text in cell_lines(ri.cell_source(cell)):
                yield i, kind, line, level, text


def headings(cells: list) -> list[tuple[int, int, str]]:
    """(cell, level, text) of every ATX or setext heading in markdown cells, outside code fences and comments."""
    return [(i, level, text) for i, kind, _, level, text in markdown_lines(cells) if kind == "heading"]


def text_lines(source: str) -> list[str]:
    """Lines of a markdown cell with visible text: not blank, a heading, fenced code, a comment,
    an image, a lone HTML tag or a horizontal rule."""
    return [line for kind, line, _, _ in cell_lines(source) if kind == "text" and not NON_TEXT_LINE_RE.match(line)]


def plain_heading(text: str) -> str:
    """Heading text without markup: code spans, links, HTML tags, emphasis and `{#id}` anchors."""
    text = re.sub(r"`[^`]*`", "code", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\{#[^}]*\}", "", text)
    return " ".join(re.sub(r"<[^>]+>|[*_]", "", text).split())


def docs_page(url: str) -> str | None:
    """The path of the docs page a URL points at, without query, fragment or trailing slash.
    None when the URL is not a page on https://docs.weaviate.io."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    if parts.scheme != "https" or parts.netloc.lower() != "docs.weaviate.io" or not path:
        return None
    return path


def title_case_words(text: str) -> list[str]:
    """The capitalised words of a heading written in Title Case, else [].

    Flags a heading only when at least two words after the first are capitalised and not known
    proper nouns, and no word of four or more letters is lowercase. A word after a colon starts
    a new clause and is skipped. Product names outside PROPER_NOUNS can still trip it, so it warns.
    """
    words, caps, lower, first = re.findall(r"[A-Za-z][\w'’-]*|:", plain_heading(text)), [], [], True
    for w in words:
        if w == ":" or first:
            first = w == ":"
            continue
        if re.fullmatch(r"[A-Z][a-z]+(?:[-'’][A-Za-z]+)*", w) and w.split("-")[0] not in PROPER_NOUNS:
            caps.append(w)
        elif len(w) >= 4 and w[0].islower():
            lower.append(w)
    return caps if len(caps) >= 2 and not lower else []


def output_line_counts(cell: dict) -> list[tuple[str, int]]:
    """(kind, lines) for each text block the converter renders from a code cell's outputs."""
    return [(b.kind, len(output_lines(b.text))) for b in output_blocks(cell.get("outputs", []))
            if b.kind in ("stdout", "error", "text result", "markdown")]


def shape(cells: list, entry: dict) -> list[Finding]:
    """The docs page skeleton (CONTRIBUTING.md, "Shape of a docs recipe")."""
    out: list[Finding] = []

    def err(check: str, msg: str, cell: int | None = None) -> None:
        out.append(Finding("error", check, msg, cell))

    def warn(check: str, msg: str, cell: int | None = None) -> None:
        out.append(Finding("warning", check, msg, cell))

    title = entry.get("title", "")
    hs = headings(cells)

    # Title: the first cell starts with the H1. A Colab badge above it is allowed.
    first = ri.cell_source(cells[0]) if cells and cells[0].get("cell_type") == "markdown" else None
    first_lines = []
    if first is not None:
        for pat in COLAB_BADGE_RES:
            first = pat.sub("", first)
        first_lines = [line for line in first.split("\n") if line.strip()]
    h1 = HEADING_RE.match(first_lines[0]) if first_lines else None
    if not h1 or len(h1.group("hashes")) != 1:
        err("title", f'the first cell must be markdown that starts with the title as an H1: "# {title}"', 0)
    else:
        if h1.group("text").strip() != title:
            err("title", f'H1 "{h1.group("text").strip()}" differs from the index title "{title}"', 0)
        if len(first_lines) > 1 and BYLINE_RE.match(first_lines[1]):
            warn("style", f"byline under the H1: `{first_lines[1].strip()[:60]}`. Recipes have no byline or author line", 0)
    for cell, _, text in [h for h in hs if h[1] == 1][1:]:
        err("title", f'more than one H1: "# {text}". Use H2 for sections', cell)

    # The docs link in the first cell.
    want = ri.page_url(entry) if entry.get("section") and entry.get("slug") else None
    links = [m.group("url") for kind, line, _, _ in cell_lines(first or "")
             if kind == "text" and (m := ri.DOCS_LINK_RE.match(line))]  # not in a fence or comment
    if not links:
        err("docs-link", f"the first cell needs the line `Read this recipe in the [Weaviate docs]({want}).` under the intro", 0)
    elif want and links[0] != want:
        err("docs-link", f"the docs link points at {links[0]}, the page is {want}", 0)

    # Every code cell follows a markdown lead-in with text.
    for i, cell in enumerate(cells):
        src = ri.cell_source(cell)
        if cell.get("cell_type") != "code" or not src.strip():
            continue
        j = i - 1
        while j >= 0 and cells[j].get("cell_type") == "code" and not ri.cell_source(cells[j]).strip():
            j -= 1  # an empty code cell renders nothing
        prev = cells[j] if j >= 0 else None
        if prev is None or prev.get("cell_type") != "markdown":
            why = "it is the first cell" if prev is None else f"the cell before it is a {prev.get('cell_type')} cell"
        elif not text_lines(ri.cell_source(prev)):
            why = "the markdown cell before it has no visible text, only headings, images, comments or rules"
        else:
            continue
        line = next(ln for ln in src.split("\n") if ln.strip()).strip()
        err("lead-in", f"code cell `{line[:60]}` needs a lead-in: {why}. Say what the cell does and why in 1 to 3 sentences", i)

    # Headings.
    h2s = [(cell, text) for cell, level, text in hs if level == 2]
    names = [plain_heading(text) for _, text in h2s]
    for req in REQUIRED_H2:
        if req not in names:
            near = next((n for n in names if n.lower().replace(" ", "") == req.lower().replace(" ", "")), None)
            err("headings", f'missing the H2 "## {req}"' + (f' (found "## {near}": write it exactly)' if near else ""))
        elif (n := names.count(req)) > 1:
            second = [cell for (cell, _), name in zip(h2s, names) if name == req][1]
            err("headings", f'the H2 "## {req}" appears {n} times, keep one', second)
    if "Clean up" in names and "Next steps" in names and names[-2:] != ["Clean up", "Next steps"]:
        err("headings", f'the last two H2s must be "Clean up" then "Next steps", found "{" then ".join(names[-2:])}"')
    for cell, text in h2s:
        if NUMBERED_RE.match(plain_heading(text)):
            err("headings", f'numbered H2 "## {text}": headings are not numbered, start with a verb', cell)
    prev_level = 1
    for cell, level, text in hs:
        if level > prev_level + 1:
            err("headings", f'heading skips a level, H{prev_level} to H{level}: "{"#" * level} {text}"', cell)
        prev_level = level
    for cell, level, text in hs:
        if level in (2, 3) and (caps := title_case_words(text)):
            warn("style", f'"{"#" * level} {text}" is in Title Case, use sentence case ({", ".join(caps)})', cell)

    # Next steps: links to the docs, from its H2 to the next H1 or H2.
    if "Next steps" in names:
        start = h2s[names.index("Next steps")][0]
        section, inside = [], False
        for _, kind, line, level, text in markdown_lines(cells[start:]):
            if kind == "heading" and level <= 2:
                if inside:
                    break
                inside = plain_heading(text) == "Next steps"
            elif inside and kind == "text":
                section.append(line)
        defs = {m.group("label").lower(): m.group("url") for _, kind, line, _, _ in markdown_lines(cells)
                if kind == "text" and (m := REF_DEF_RE.match(line))}
        urls = [a or b for line in section for a, b in INLINE_URL_RE.findall(line)]
        urls += [defs.get((m.group("label") or m.group("text")).lower(), "") for line in section for m in REF_USE_RE.finditer(line)]
        pages = {p for u in urls if (p := docs_page(u))}
        if len(pages) < MIN_NEXT_STEPS:
            err("next-steps", f'"Next steps" links to {len(pages)} different pages on {ri.DOCS_SITE}/, it needs at least {MIN_NEXT_STEPS}', start)

    # Output size.
    for i, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            for kind, n in output_line_counts(cell):
                if n > MAX_OUTPUT_LINES:
                    err("output", f"{kind} output is {n} lines, keep it to {MAX_OUTPUT_LINES} or fewer", i)

    # Emoji.
    for i, cell in enumerate(cells):
        if cell.get("cell_type") == "markdown" and (m := EMOJI_RE.search(ri.cell_source(cell))):
            warn("style", f"emoji {m.group(0)!r} in a markdown cell. Recipes use no emoji", i)

    # The index entry.
    if len(title) > TITLE_MAX:
        warn("index", f"the title is {len(title)} characters, keep it to {TITLE_MAX} or fewer")
    desc = entry.get("description", "")
    lo, hi = DESCRIPTION_RANGE
    if not lo <= len(desc) <= hi:
        warn("index", f"the description is {len(desc)} characters, write {lo} to {hi}")
    return out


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
    parser.add_argument("--changed-from", metavar="REF", help="lint only notebooks affected since REF")
    parser.add_argument("--pages", action="store_true", help="lint only docs = \"page\" notebooks")
    parser.add_argument("--report-only", action="store_true", help="always exit 0")
    parser.add_argument("--verbose", "-v", action="store_true", help="list every finding")
    args = parser.parse_args()

    root = ri.REPO_ROOT
    by_nb = {e["notebook"]: e for e in ri.entries(ri.load_index())}
    if args.notebooks:
        targets = [ri.repo_path(p) for p in args.notebooks]
    elif args.changed_from:
        targets = ri.strict_lint_notebooks(args.changed_from, root)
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
    if errors and not args.report_only:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

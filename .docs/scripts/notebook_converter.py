"""Convert one recipe notebook into an MDX page for the Weaviate docs.

The converter reads the notebook JSON directly (no nbconvert), so the output depends only on
the notebook, its index entry and the source commit: the same input gives byte-identical output.

Public API: convert_notebook(entry, root, source_sha) -> ConvertedPage
source_sha defaults to the notebook's last commit, so a page only changes when its notebook does.
"""

from __future__ import annotations

import base64
import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import recipes_index as ri

MARKER_PREFIX = "Generated from weaviate/recipes@"
MAX_OUTPUT_LINES = 200

# HTML elements allowed through as JSX. Anything else that looks like a tag is escaped as text.
HTML_TAGS = {
    "a", "abbr", "b", "blockquote", "br", "center", "code", "dd", "del", "details", "div", "dl", "dt",
    "em", "figcaption", "figure", "font", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "iframe",
    "img", "ins", "kbd", "li", "mark", "ol", "p", "picture", "pre", "s", "small", "source", "span",
    "strong", "sub", "summary", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "u",
    "ul", "video",
}
VOID_TAGS = {"br", "hr", "img", "source", "input", "wbr"}
ATTR_RENAMES = {"class": "className", "for": "htmlFor", "frameborder": "frameBorder",
                "allowfullscreen": "allowFullScreen", "colspan": "colSpan", "rowspan": "rowSpan",
                "tabindex": "tabIndex", "srcset": "srcSet", "crossorigin": "crossOrigin"}

TAG_RE = re.compile(
    r"<(?P<close>/)?(?P<name>[A-Za-z][A-Za-z0-9]*)(?P<attrs>(?:\s+[^\s\"'>/=]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'>]+))?)*)\s*(?P<self>/)?>",
    re.DOTALL,
)
ATTR_RE = re.compile(r"([^\s\"'>/=]+)(?:\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s\"'>]+))?")
# A comment never spans a masked fenced line (\x01), so it cannot swallow a code block.
COMMENT_RE = re.compile(r"<!--[^\x01]*?-->")
AUTOLINK_RE = re.compile(r"<((?:https?|mailto):[^\s<>]+)>")
MD_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\(\s*(?P<src><[^>]*>|[^\s)]+)(?P<title>\s+\"[^\"]*\")?\s*\)")
MD_LINK_RE = re.compile(r"(?<!!)\[(?P<text>[^\]]*)\]\(\s*(?P<href>[^\s)]+)(?P<title>\s+\"[^\"]*\")?\s*\)")
# An image wrapped in a link: [![alt](src)](href)
MD_LINKED_IMAGE_RE = re.compile(
    r"\[\s*!\[(?P<alt>[^\]]*)\]\(\s*(?P<src><[^>]*>|[^\s)]+)(?P<title>\s+\"[^\"]*\")?\s*\)\s*\]"
    r"\(\s*(?P<href>[^\s)]+)(?P<ltitle>\s+\"[^\"]*\")?\s*\)"
)
# Inline code: a backtick run, content that does not cross a blank line, the same backtick run.
# \x01 marks a masked fenced line, which a code span cannot cross either.
CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n[ \t]*\n)[^\x01])+?)(?<!`)\1(?!`)", re.DOTALL)
# Colab's table-of-contents links only work inside Colab.
COLAB_ANCHOR_PREFIX = "#scrollTo="
# A backslash escape (backslash + ASCII punctuation), or a character MDX treats specially.
ESCAPE_RE = re.compile(r"\\[!-/:-@\[-`{-~]|[{}<$]")
ESM_LINE_RE = re.compile(r"(?m)^([ \t]*)([ie])(mport\s|xport\s)")
# A backtick run followed by another backtick on the line is a code span, not a fence (CommonMark).
FENCE_RE = re.compile(r"^(`{3,}(?=[^`]*$)|~{3,})")
# Where one markdown block ends: a blank line, a masked fenced line or a list item.
BLOCK_BREAK_RE = re.compile(r"\n[ \t]*(?:\n|\x01|(?:[-*+]|\d+[.)])(?:[ \t]|$))")
ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
COLAB_BADGE_RES = (
    re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\(\s*https?://colab\.research\.google\.com[^)]*\)"),
    re.compile(r"<a\s[^>]*href=[\"']https?://colab\.research\.google\.com[^\"']*[\"'][^>]*>.*?</a>", re.DOTALL | re.IGNORECASE),
    re.compile(r"!\[[^\]]*\]\([^)]*colab-badge\.svg[^)]*\)"),
)
RECIPES_URL_RE = re.compile(
    r"^https?://(?:github\.com/weaviate/recipes/(?:blob|raw|tree)/|raw\.githubusercontent\.com/weaviate/recipes/(?:refs/heads/)?)"
    r"(?P<ref>[^/]+)/(?P<path>[^?#]+)(?P<rest>[?#].*)?$"
)
COLAB_RECIPES_RE = re.compile(r"^https://colab\.research\.google\.com/github/weaviate/recipes/blob/(?P<ref>[^/]+)/(?P<path>.+)$")
IMAGE_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/svg+xml": ".svg", "image/webp": ".webp"}


@dataclass
class ConvertedPage:
    section: str
    slug: str
    mdx: str
    images: dict[str, bytes] = field(default_factory=dict)  # filename -> bytes
    warnings: list[str] = field(default_factory=list)

    @property
    def page_path(self) -> str:
        return f"docs/{self.section}/recipes/{self.slug}.mdx"

    @property
    def image_dir(self) -> str:
        return f"static/img/recipes/{self.section}/{self.slug}"


def github_url(notebook: str, ref: str = "main") -> str:
    return f"{ri.GITHUB_BASE}/blob/{ref}/{notebook}"


def colab_url(notebook: str, ref: str = "main") -> str:
    return f"{ri.COLAB_BASE}/blob/{ref}/{notebook}"


def marker(source_sha: str, notebook: str) -> str:
    return f"{{/* {MARKER_PREFIX}{source_sha} {notebook}. Do not edit here: edit the notebook. */}}"


def yaml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def frontmatter(entry: dict) -> str:
    title = entry["title"]
    lines = [
        "---",
        f"title: {yaml_str(title)}",
        f"description: {yaml_str(entry['description'])}",
        f"sidebar_label: {yaml_str(title)}",
        f"displayed_sidebar: {ri.DISPLAYED_SIDEBAR[entry['section']]}",
        f"custom_edit_url: {yaml_str(github_url(entry['notebook']))}",
        "keywords: [" + ", ".join(yaml_str(t) for t in entry.get("tags", [])) + "]",
        "---",
    ]
    return "\n".join(lines)


# --- Escaping -------------------------------------------------------------


def fence(text: str, lang: str = "", meta: str = "") -> str:
    """A fenced code block whose fence is longer than any backtick run inside."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    info = (lang + (" " + meta if meta else "")).strip()
    return f"{ticks}{info}\n{text}\n{ticks}"


def escape_text(text: str) -> str:
    """Escape prose for MDX: braces, stray '<' and '$' (the docs load remark-math, so math is text).

    Backslash escapes are matched first and kept as they are, so a backslash in front of a
    brace can never cancel the brace's escape.
    """

    def sub(m: re.Match) -> str:
        tok = m.group(0)
        if len(tok) == 2:  # an existing backslash escape, already valid in MDX
            return tok
        return {"{": "\\{", "}": "\\}", "<": "&lt;", "$": "&#36;"}[tok]

    return ESCAPE_RE.sub(sub, text)


def css_to_jsx(css: str) -> str:
    items = []
    for decl in css.split(";"):
        if ":" not in decl:
            continue
        prop, val = (p.strip() for p in decl.split(":", 1))
        if not prop or not val:
            continue
        if prop.startswith("--"):
            continue  # custom properties have no JSX form
        if prop.startswith("-"):
            # Vendor prefixes: -webkit-filter -> WebkitFilter, -ms-transform -> msTransform (React).
            vendor, *rest = prop[1:].split("-")
            key = (vendor if vendor == "ms" else vendor.title()) + "".join(p.title() for p in rest)
        else:
            parts = prop.split("-")
            key = parts[0] + "".join(p.title() for p in parts[1:])
        items.append(f"{key}: {json.dumps(val)}")
    return "{{" + ", ".join(items) + "}}"


# --- Outputs (shared with the lint, so it counts what the page shows) -------


@dataclass
class OutputBlock:
    """One block a code cell's outputs render to.

    kind is "stdout", "error" or "text result" (text is the output text), "markdown" (text is
    the markdown) or "image" (text is the raw image data, mime its type).
    """

    kind: str
    text: str
    mime: str = ""


def output_blocks(outputs: list) -> list[OutputBlock]:
    """The blocks a code cell's outputs render to, in order.

    Consecutive stdout chunks are one block, also across stderr, which is not rendered. Any other
    output ends the block. Widgets render nothing. A rich output renders one form: an image, else
    markdown, else plain text.
    """
    blocks: list[OutputBlock] = []
    stream_buf: list[str] = []

    def flush_stream() -> None:
        if stream_buf:
            blocks.append(OutputBlock("stdout", "".join(stream_buf)))
            stream_buf.clear()

    for o in outputs:
        otype = o.get("output_type")
        if otype == "stream":
            if o.get("name") == "stdout":
                stream_buf.append(joined(o.get("text", "")))
            continue
        flush_stream()
        if otype == "error":
            # Show "name: value", or whichever part is set. An error with neither (a stale IDE
            # kernel error) renders nothing.
            ename, evalue = o.get("ename") or "", o.get("evalue") or ""
            text = f"{ename}: {evalue}" if ename and evalue else ename or evalue
            if text:
                blocks.append(OutputBlock("error", text))
            continue
        data = o.get("data", {})
        if "application/vnd.jupyter.widget-view+json" in data:
            continue
        image_mime = next((m for m in ("image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml") if m in data), None)
        if image_mime:
            blocks.append(OutputBlock("image", joined(data[image_mime]), image_mime))
        elif "text/markdown" in data:
            blocks.append(OutputBlock("markdown", joined(data["text/markdown"])))
        elif "text/plain" in data:
            blocks.append(OutputBlock("text result", joined(data["text/plain"])))
    flush_stream()
    return blocks


def output_lines(text: str) -> list[str]:
    """The lines an output text renders to, before the cut at MAX_OUTPUT_LINES. [] when it renders nothing.

    ANSI codes are removed and a carriage-return progress line keeps only its final state.
    """
    text = ANSI_RE.sub("", text).replace("\r\n", "\n")
    text = "\n".join(line.rsplit("\r", 1)[-1] for line in text.split("\n"))
    return text.rstrip().split("\n") if text.strip() else []


def joined(value) -> str:
    return "".join(value) if isinstance(value, list) else value


class Renderer:
    def __init__(self, entry: dict, root: Path, source_sha: str):
        self.entry = entry
        self.root = root
        self.sha = source_sha
        self.nb_dir = posixpath.dirname(entry["notebook"])
        self.slug = entry["slug"]
        self.images: dict[str, bytes] = {}
        self.image_sources: dict[str, str] = {}  # filename -> origin, to detect collisions
        self.warnings: list[str] = []

    # --- images ---

    def _store_image(self, name: str, data: bytes, origin: str) -> str:
        stem, ext = posixpath.splitext(name)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "image"
        name = f"{stem}{ext.lower()}"
        if name in self.images and self.images[name] != data:
            name = f"{stem}-{hashlib.sha256(data).hexdigest()[:8]}{ext.lower()}"
        self.images[name] = data
        return f"/img/recipes/{self.entry['section']}/{self.slug}/{name}"

    def _store_output_image(self, data: bytes, ext: str) -> str:
        return self._store_image(f"output-{hashlib.sha256(data).hexdigest()[:12]}{ext}", data, "output")

    def image_src(self, src: str, attachments: dict) -> str | None:
        """Return the docs URL for an image reference, copying or decoding it when it is ours.

        None means the image cannot be used: its path leaves the repo.
        """
        src = src.strip()
        if src.startswith("<") and src.endswith(">"):
            src = src[1:-1]
        if src.startswith("data:image/"):
            m = re.match(r"data:(image/[a-z+]+);base64,(.*)$", src, re.DOTALL)
            if m:
                return self._store_output_image(base64.b64decode(m.group(2)), IMAGE_EXT.get(m.group(1), ".png"))
            return src
        if src.startswith("attachment:"):
            name = unquote(src[len("attachment:"):])
            for mime, b64 in (attachments.get(name) or {}).items():
                if mime in IMAGE_EXT:
                    data = base64.b64decode("".join(b64) if isinstance(b64, list) else b64)
                    return self._store_image(posixpath.basename(name) or "attachment" + IMAGE_EXT[mime], data, src)
            self.warnings.append(f"missing attachment {name}")
            return src
        repo_path = None
        m = RECIPES_URL_RE.match(src)
        if m:
            repo_path = unquote(m.group("path"))
        elif not urlparse(src).scheme and not src.startswith("/") and not src.startswith("#"):
            repo_path = posixpath.normpath(posixpath.join(self.nb_dir, unquote(src.split("?")[0])))
        if repo_path is None:
            return src
        local = self.root / repo_path
        if not inside(self.root, local):
            self.warnings.append(f"image path leaves the repo, dropped: {src}")
            return None
        if local.is_file():
            return self._store_image(posixpath.basename(repo_path), local.read_bytes(), repo_path)
        self.warnings.append(f"image not found in the repo: {repo_path}")
        return f"https://raw.githubusercontent.com/{ri.GITHUB_REPO}/{self.sha}/{repo_path}"

    # --- links ---

    def link_href(self, href: str) -> str:
        """Pin links into the recipes repo to the source commit, and make relative links absolute."""
        m = RECIPES_URL_RE.match(href)
        if m and href.startswith("https://github.com/"):
            kind = "tree" if "/tree/" in href else "blob"
            return f"{ri.GITHUB_BASE}/{kind}/{self.sha}/{m.group('path')}{m.group('rest') or ''}"
        m = COLAB_RECIPES_RE.match(href)
        if m:
            return f"{ri.COLAB_BASE}/blob/{self.sha}/{m.group('path')}"
        parsed = urlparse(href)
        if parsed.scheme or href.startswith(("/", "#", "mailto:")):
            return href
        path, _, frag = href.partition("#")
        repo_path = posixpath.normpath(posixpath.join(self.nb_dir, unquote(path)))
        if repo_path.startswith(".."):
            return href
        kind = "tree" if (self.root / repo_path).is_dir() else "blob"
        return f"{ri.GITHUB_BASE}/{kind}/{self.sha}/{repo_path}" + (f"#{frag}" if frag else "")

    # --- markdown cells ---

    def render_tag(self, m: re.Match, attachments: dict) -> str:
        name = m.group("name").lower()
        if m.group("close"):
            return "<br />" if name == "br" else f"</{name}>"
        attrs = []
        for am in ATTR_RE.finditer(m.group("attrs") or ""):
            key, raw = am.group(1), am.group(2)
            low = key.lower()
            if low.startswith("on"):
                continue  # event handlers are not valid as JSX strings
            val = None
            if raw is not None:
                val = raw[1:-1] if raw[0] in "\"'" else raw
            if low == "style":
                if val:
                    attrs.append(f"style={css_to_jsx(val)}")
                continue
            if name == "img" and low == "src" and val:
                val = self.image_src(val, attachments)
                if val is None:
                    continue
            elif name == "a" and low == "href" and val:
                if val.startswith(COLAB_ANCHOR_PREFIX):
                    continue  # the element stays, without the Colab-only link
                val = self.link_href(val)
            key = ATTR_RENAMES.get(low, key if "-" in key else low)
            if val is None:
                attrs.append(key)
            else:
                # JSX strings have no backslash escapes, so only the quote is encoded.
                quoted = val.replace('"', "&quot;")
                attrs.append(f'{key}="{quoted}"')
        inner = (" " + " ".join(attrs)) if attrs else ""
        if name in VOID_TAGS:
            return f"<{name}{inner} />"
        if m.group("self"):
            return f"<{name}{inner} />"
        return f"<{name}{inner}>"

    def render_prose(self, text: str, attachments: dict) -> str:
        """Prose outside code: keep allowed, balanced HTML tags as JSX and escape everything else."""
        text = AUTOLINK_RE.sub(lambda m: f"[{m.group(1)}]({m.group(1)})", text)
        tags = [m for m in TAG_RE.finditer(text) if m.group("name").lower() in HTML_TAGS]
        # Only keep non-void tags that pair up; MDX fails on an unclosed element.
        keep: set[int] = set()
        drop: set[int] = set()
        stack: list[tuple[str, int]] = []
        for i, m in enumerate(tags):
            name = m.group("name").lower()
            if name == "br" and m.group("close"):
                keep.add(i)  # browsers read </br> as a line break, so it renders as <br />
            elif name in VOID_TAGS and m.group("close"):
                drop.add(i)  # </img> has no JSX form, the element is already self-closed
            elif name in VOID_TAGS or m.group("self"):
                keep.add(i)
            elif m.group("close"):
                for j in range(len(stack) - 1, -1, -1):
                    if stack[j][0] == name:
                        if pairs_in_mdx(text, tags[stack[j][1]], m):
                            keep.add(stack[j][1])
                            keep.add(i)
                        del stack[j:]
                        break
            else:
                stack.append((name, i))
        out, pos = [], 0
        for i, m in enumerate(tags):
            if i not in keep and i not in drop:
                continue
            out.append(self.render_markdown_inline(text[pos:m.start()], attachments))
            if i in keep:
                out.append(self.render_tag(m, attachments))
            pos = m.end()
        out.append(self.render_markdown_inline(text[pos:], attachments))
        return "".join(out)

    def render_markdown_inline(self, text: str, attachments: dict) -> str:
        """Escape a run of markdown text, keeping image and link URLs intact."""
        out, pos = [], 0
        spans: list[tuple[int, int, str, re.Match]] = []

        def add(pattern: re.Pattern, kind: str) -> None:
            for m in pattern.finditer(text):
                if not any(s <= m.start() < e or m.start() <= s < m.end() for s, e, _, _ in spans):
                    spans.append((m.start(), m.end(), kind, m))

        add(MD_LINKED_IMAGE_RE, "linked-img")
        add(MD_IMAGE_RE, "img")
        add(MD_LINK_RE, "link")
        spans.sort(key=lambda s: s[0])
        for start, end, kind, m in spans:
            if start < pos:
                continue
            out.append(escape_text(text[pos:start]))
            title = m.group("title") or ""
            if kind in ("img", "linked-img"):
                src = self.image_src(m.group("src"), attachments)
                alt = escape_text(m.group("alt"))
                image = alt if src is None else f"![{alt}]({src}{title})"
                if kind == "img":
                    out.append(image)
                elif m.group("href").startswith(COLAB_ANCHOR_PREFIX):
                    out.append(image)
                else:
                    out.append(f"[{image}]({self.link_href(m.group('href'))}{m.group('ltitle') or ''})")
            elif m.group("href").startswith(COLAB_ANCHOR_PREFIX):
                out.append(self.render_markdown_inline(m.group("text"), attachments))
            else:
                href = self.link_href(m.group("href"))
                out.append(f"[{self.render_markdown_inline(m.group('text'), attachments)}]({href}{title})")
            pos = end
        out.append(escape_text(text[pos:]))
        return "".join(out)

    def render_markdown_cell(self, source: str, attachments: dict) -> str:
        for pat in COLAB_BADGE_RES:
            source = pat.sub("", source)
        lines = source.split("\n")
        flags, fence_open = fenced_lines(lines)
        # Mask fenced lines so a tag pair around a code block (<details>) is paired over the whole cell.
        fenced: list[str] = []
        masked: list[str] = []
        for line, is_fenced in zip(lines, flags):
            if is_fenced:
                fenced.append(line)
                line = f"\x01{len(fenced) - 1}\x01"
            masked.append(line)
        rendered = self.render_prose_with_code_spans("\n".join(masked), attachments)
        rendered = re.sub(r"\x01(\d+)\x01", lambda m: fenced[int(m.group(1))], rendered)
        if fence_open is not None:
            rendered += "\n" + fence_open
        return rendered.strip("\n")

    def render_prose_with_code_spans(self, text: str, attachments: dict) -> str:
        # Mask inline code so tag pairing, comment removal and escaping never touch code.
        spans: list[str] = []

        def mask(m: re.Match) -> str:
            spans.append(m.group(0))
            return f"\x00{len(spans) - 1}\x00"

        masked = COMMENT_RE.sub("", CODE_SPAN_RE.sub(mask, text))
        rendered = self.render_prose(masked, attachments)
        # A line starting with `import` or `export` would be parsed as an ES module statement.
        rendered = ESM_LINE_RE.sub(lambda m: f"{m.group(1)}&#{ord(m.group(2))};{m.group(3)}", rendered)
        return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], rendered)

    # --- code cells and outputs ---

    def render_output_text(self, text: str) -> str:
        lines = output_lines(text)
        if len(lines) > MAX_OUTPUT_LINES:
            more = len(lines) - MAX_OUTPUT_LINES
            lines = lines[:MAX_OUTPUT_LINES] + [f"... ({more} more lines)"]
        body = "\n".join(lines)
        if not body.strip():
            return ""
        return fence(body, "text", 'title="Output"')

    def render_outputs(self, outputs: list) -> list[str]:
        blocks: list[str] = []
        for b in output_blocks(outputs):
            if b.kind == "image":
                payload = b.text.encode("utf-8") if b.mime == "image/svg+xml" else base64.b64decode(b.text)
                blocks.append(f"![Output image]({self._store_output_image(payload, IMAGE_EXT[b.mime])})")
            elif b.kind == "markdown":
                blocks.append(self.render_markdown_cell(b.text, {}))
            else:
                blocks.append(self.render_output_text(b.text))
        return [b for b in blocks if b]

    # --- document ---

    def body(self, nb: dict) -> str:
        blocks: list[str] = []
        # The title H1 is removed only from the markdown before the first code cell.
        h1_done = False
        first_md = True
        for cell in nb.get("cells", []):
            ctype = cell.get("cell_type")
            src = ri.cell_source(cell)
            if ctype == "markdown":
                if first_md:
                    # The lint looks for the docs link in the first cell only, so only it is removed.
                    src, first_md = remove_docs_link(src), False
                if not h1_done:
                    src, h1_done = remove_first_h1(src)
                md = self.render_markdown_cell(src, cell.get("attachments", {}))
                if md.strip():
                    blocks.append(md)
            elif ctype == "code":
                h1_done = True
                code = src.strip("\n")
                if code.strip():
                    blocks.append(fence(code, "python"))
                blocks.extend(self.render_outputs(cell.get("outputs", [])))
        return "\n\n".join(blocks).strip() + "\n"


def alone_on_line(text: str, m: re.Match) -> bool:
    before = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
    end = text.find("\n", m.end())
    return not before.strip() and not text[m.end():end if end >= 0 else len(text)].strip()


def pairs_in_mdx(text: str, open_tag: re.Match, close_tag: re.Match) -> bool:
    """Whether MDX accepts the pair. A tag alone on its line starts or ends a JSX flow element,
    so the other tag must be alone on its line too. Otherwise the element is inline and must
    close in its own paragraph or list item."""
    open_alone, close_alone = alone_on_line(text, open_tag), alone_on_line(text, close_tag)
    if open_alone or close_alone:
        return open_alone and close_alone
    return not BLOCK_BREAK_RE.search(text, open_tag.end(), close_tag.start())


def fenced_lines(lines: list[str]) -> tuple[list[bool], str | None]:
    """For each markdown line, whether it is in a code fence (delimiters included).

    Also returns the fence still open after the last line, or None.
    """
    flags: list[bool] = []
    open_fence: str | None = None
    for line in lines:
        s = line.strip()
        if open_fence is None:
            m = FENCE_RE.match(s)
            open_fence = m.group(1) if m else None
            flags.append(bool(m))
        else:
            flags.append(True)
            if len(s) >= len(open_fence) and set(s) == {open_fence[0]}:
                open_fence = None
    return flags, open_fence


def inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def remove_first_h1(source: str) -> tuple[str, bool]:
    lines = source.split("\n")
    for i, (line, fenced) in enumerate(zip(lines, fenced_lines(lines)[0])):
        if not fenced and re.match(r"^\s{0,3}#\s+\S", line):
            del lines[i]
            return "\n".join(lines), True
    return source, False


def remove_docs_link(source: str) -> str:
    """Drop the "Read this recipe in the Weaviate docs" line: on the page it would link to itself."""
    lines = source.split("\n")
    out: list[str] = []
    skip_blank = False
    for line, fenced in zip(lines, fenced_lines(lines)[0]):
        if not fenced and ri.DOCS_LINK_RE.match(line):
            skip_blank = True  # and the blank line after it, so no double gap is left
            continue
        if not (skip_blank and not line.strip()):
            out.append(line)
        skip_blank = False
    return "\n".join(out)


def convert_notebook(entry: dict, root: Path = ri.REPO_ROOT, source_sha: str | None = None) -> ConvertedPage:
    """Render a docs page entry from index.toml into MDX plus its image files."""
    sha = source_sha or ri.notebook_sha(entry["notebook"], root)
    nb = ri.read_notebook(root / entry["notebook"])
    r = Renderer(entry, root, sha)
    body = r.body(nb)
    head = "\n".join(
        [
            frontmatter(entry),
            "",
            marker(sha, entry["notebook"]),
            "",
            "import RecipeHeader from '@site/src/components/RecipeHeader';",
            "",
            f'<RecipeHeader slug="{entry["slug"]}" section="{entry["section"]}" />',
            "",
        ]
    )
    images = dict(sorted(r.images.items()))
    return ConvertedPage(entry["section"], entry["slug"], head + "\n" + body, images, r.warnings)

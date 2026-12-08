"""A small element tree over the stdlib ``html.parser`` and Markdown-table helpers (imported by the
HTML renderer tests).

``parse_html`` is strict where the renderer has to be: every start tag must be closed by its own
end tag, in order, and void elements never get one. ``html.parser`` does not apply a browser's
repair rules, so ``check_content_model`` asserts the few nesting rules whose violation a browser
would repair by moving elements around (a block inside ``<p>``, a cell outside a row, ...): a page
that passes both is read by a browser the way these tests read it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK = {
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "ul",
}
# child tag → the only parents it may have
PARENTS = {
    "html": {"#document"},
    "head": {"html"},
    "body": {"html"},
    "title": {"head"},
    "meta": {"head"},
    "style": {"head"},
    "thead": {"table"},
    "tbody": {"table"},
    "caption": {"table"},
    "tr": {"thead", "tbody"},
    "th": {"tr"},
    "td": {"tr"},
    "li": {"ul", "ol"},
    "dt": {"dl", "div"},
    "dd": {"dl", "div"},
    "summary": {"details"},
}
# tags that hold only elements: stray text between them is moved out of a table by a browser
ELEMENT_ONLY = {"html", "head", "table", "thead", "tbody", "tr", "ul", "ol", "dl"}


class Node:
    def __init__(self, tag: str, attrs: dict[str, str | None], parent: Node | None) -> None:
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.children: list[Node | str] = []

    def __repr__(self) -> str:
        return f"<{self.tag} {self.attrs}>"

    @property
    def classes(self) -> set[str]:
        return set((self.attrs.get("class") or "").split())

    def walk(self) -> Iterator[Node]:
        """This node and every descendant, in document order."""
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def elements(self) -> list[Node]:
        return [c for c in self.children if isinstance(c, Node)]

    def raw_text(self) -> str:
        return "".join(c if isinstance(c, str) else c.raw_text() for c in self.children)

    def text(self) -> str:
        """Text content with whitespace collapsed, as a browser shows it."""
        return " ".join(self.raw_text().split())

    def find_all(
        self, tag: str | None = None, *, cls: str | None = None, id: str | None = None
    ) -> list[Node]:
        return [
            n
            for n in self.walk()
            if n is not self
            and (tag is None or n.tag == tag)
            and (cls is None or cls in n.classes)
            and (id is None or n.attrs.get("id") == id)
        ]

    def find(self, tag: str | None = None, *, cls: str | None = None, id: str | None = None) -> Node:
        found = self.find_all(tag, cls=cls, id=id)
        assert found, f"no <{tag or '*'} class={cls!r} id={id!r}> under {self!r}"
        return found[0]

    def ancestors(self) -> Iterator[Node]:
        node = self.parent
        while node is not None:
            yield node
            node = node.parent


class _Builder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#document", {}, None)
        self.cur = self.root
        self.doctype: str | None = None

    def handle_decl(self, decl: str) -> None:
        self.doctype = decl

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        names = [k for k, _ in attrs]
        assert len(names) == len(set(names)), f"duplicate attribute in <{tag}>: {names}"
        node = Node(tag, dict(attrs), self.cur)
        self.cur.children.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raise AssertionError(
            f"self-closing <{tag}/>: write void elements without a slash, others with an end tag"
        )

    def handle_endtag(self, tag: str) -> None:
        assert tag not in VOID, f"</{tag}> closes a void element"
        assert self.cur.tag == tag, f"</{tag}> closes <{self.cur.tag}> (line {self.getpos()[0]})"
        assert self.cur.parent is not None
        self.cur = self.cur.parent

    def handle_data(self, data: str) -> None:
        self.cur.children.append(data)

    def handle_comment(self, data: str) -> None:
        raise AssertionError(f"unexpected comment <!--{data}-->")


def parse_html(text: str) -> Node:
    """The document as a tree; fails on anything that is not strictly nested."""
    builder = _Builder()
    builder.feed(text)
    builder.close()
    assert builder.cur is builder.root, f"<{builder.cur.tag}> is never closed"
    assert builder.doctype == "DOCTYPE html" and text.startswith("<!DOCTYPE html>\n")
    return builder.root


def check_content_model(doc: Node) -> None:
    """The nesting rules a browser would otherwise repair (and so change what the reader sees)."""
    for node in doc.walk():
        parent = node.parent.tag if node.parent is not None else None
        if node.tag in PARENTS:
            assert parent in PARENTS[node.tag], f"<{node.tag}> inside <{parent}>"
        if node.tag in ("p", "h1", "h2", "h3", "dt", "th", "summary", "span", "a", "code", "strong"):
            inner = {n.tag for n in node.walk() if n is not node} & BLOCK
            assert not inner, f"block element(s) {sorted(inner)} inside <{node.tag}>"
        if node.tag == "a":
            assert not node.find_all("a"), "nested <a>"
        if node.tag in ELEMENT_ONLY:
            stray = [c for c in node.children if isinstance(c, str) and c.strip()]
            assert not stray, f"text {stray!r} directly inside <{node.tag}>"
        if node.tag == "div" and parent == "dl":
            assert {c.tag for c in node.elements()} <= {"dt", "dd"}, "a <div> in <dl> holds only dt/dd"


def table_rows(table: Node) -> list[list[str]]:
    """Cell texts of a table, header row first."""
    return [[cell.text() for cell in tr.elements()] for tr in table.find_all("tr")]


_MD_ESCAPE = re.compile(r"\\([\\`*_\[\]<>|])")


def md_plain(text: str) -> str:
    """A Markdown fragment of render.py as plain text: escapes, emphasis and code marks removed."""
    text = re.sub(r"(?<!\\)(\*\*|\*|`)", "", text)
    return " ".join(_MD_ESCAPE.sub(r"\1", text).split())


def md_section(md: str, heading: str) -> str:
    """The body of one ``## heading`` section of a rendered summary."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    assert match, f"no section {heading!r}"
    return match.group(1)


def md_tables(section: str) -> list[list[list[str]]]:
    """Every table of a Markdown section as rows of plain cell texts (header first, rule dropped)."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] | None = None
    for line in section.splitlines():
        if not line.startswith("|"):
            current = None
            continue
        cells = [md_plain(c) for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if current is None:
            current = []
            tables.append(current)
        if not all(set(c) <= {"-"} and c for c in cells):
            current.append(cells)
    return tables


def md_bullets(section: str) -> list[str]:
    """Plain text of every ``- `` bullet (nested ones included) of a Markdown section."""
    return [md_plain(line.strip()[2:]) for line in section.splitlines() if line.strip().startswith("- ")]

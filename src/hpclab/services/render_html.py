"""Render an EvidenceBundle as one self-contained HTML page (``report.html``).

For a reader who does not have hpclab: a PI opens the file in a browser. The page says what
:func:`hpclab.services.render.render_markdown` says, with the numbers formatted by the same
helpers (the two cannot differ by a rounding digit), and adds what a page can do and a table
cannot: each cell of the results table links to the provenance of its seeds, record by record.

**One file, nothing else.** No script, image, font or stylesheet link; the only ``href`` values
are ``#fragment`` links into the page. A Content-Security-Policy ``<meta>`` allows nothing but
the one ``<style>`` block (by its hash), so even a mistake in the escaping below could not run a
script or send a request.

**Bundle text is text.** Labels, reasons and notes come from user files and scheduler output.
Text reaches the page only through :func:`_text` (``html.escape``, quotes included); markup is
built only by :func:`_el` from tag and attribute names written in this module; ids and anchors
are cell ids (:func:`hpclab.services.render.cell_ids`) and slugs over ``[A-Za-z0-9_-]``.

**A pure function of the bundle.** No clock, no ledger, no network: the imports say so and a
test keeps them that way. The same bundle gives the same bytes.
"""

from __future__ import annotations

import base64
import hashlib
import html
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from hpclab.domain.errors import InvalidArgument
from hpclab.domain.hashing import short
from hpclab.services.render import (
    _MAX_LISTED_GAPS,
    _TAG_ID_RE,
    DASH,
    EVIDENCE_SCHEMA,
    INCOMPARABLE_WARNING,
    INTEGRITY_INTRO,
    RESULTS_INTRO,
    Disclosure,
    EvidenceBundle,
    Group,
    MetricCell,
    ProvenanceRow,
    Seed,
    Span,
    _arrow,
    _cell_parts,
    _check_digits,
    _definitions,
    _details_text,
    _differences_intro,
    _fmt,
    _gaps_intro,
    _integrity_disclosures,
    _interval,
    _limitations,
    _pct,
    _scalar,
    _seed_order,
    _signed,
    _sorted_seeds,
    _unique_slugs,
    _untraced,
    cell_ids,
    parse_bundle,
)

__all__ = ["render_html"]

# ---------------------------------------------------------------------------
# Markup: text is escaped unless one of these helpers built it
# ---------------------------------------------------------------------------


class _Markup(str):
    """A string that is already HTML.

    Only the helpers below make one, and they escape every plain ``str`` they are given, so
    bundle text cannot become markup by being concatenated: a string these helpers did not build
    is shown as text. (Losing the type shows ``&lt;`` on the page; it never opens a tag.)
    """

    __slots__ = ()


def _text(value: str) -> _Markup:
    """Text for a text node or an attribute value: ``& < > " '`` escaped, whitespace runs
    collapsed to one space (what a browser shows and what the other renderers print)."""
    words = " ".join(value.split())
    if words != value:  # keep the one space a leading or trailing run stood for
        lead = " " if value[:1].isspace() else ""
        trail = " " if words and value[-1:].isspace() else ""
        words = lead + words + trail
    return _Markup(html.escape(words, quote=True))


def _cat(*parts: str | None) -> _Markup:
    """Inline content side by side; plain strings are escaped, ``None`` is skipped."""
    return _Markup("".join(p if isinstance(p, _Markup) else _text(p) for p in parts if p is not None))


def _join(sep: str, parts: Iterable[str | None]) -> _Markup:
    """The non-empty parts with ``sep`` between them (empty when there are none)."""
    out: list[str] = []
    for part in parts:
        if part:
            out += [sep, part] if out else [part]
    return _cat(*out)


def _el(tag: str, *children: str | None, **attrs: str | None) -> _Markup:
    """``<tag attrs>children</tag>``. ``class_`` and ``http_equiv`` spell ``class`` and
    ``http-equiv``; an attribute whose value is ``None`` is left out."""
    start = tag + "".join(
        f' {name.rstrip("_").replace("_", "-")}="{_text(value)}"'
        for name, value in attrs.items()
        if value is not None
    )
    if tag == "meta":  # the one void element this page uses
        return _Markup(f"<{start}>")
    return _Markup(f"<{start}>{_cat(*children)}</{tag}>")


def _block(tag: str, *children: str | None, **attrs: str | None) -> _Markup:
    """A container element with one child per line."""
    lines = _Markup("".join(f"\n{_cat(child)}" for child in children if child is not None) + "\n")
    return _el(tag, lines, **attrs)


# ---------------------------------------------------------------------------
# Style: one block, a constant of this module, named by hash in the policy
# ---------------------------------------------------------------------------

# .w3 ... .w32 in half-ch steps (a ch is one tabular digit): equal widths for the ± and count
# parts of a results column
_MAX_WIDTH_CLASS = 32

_CSS = (
    """
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1d21;--mut:#5b6470;--line:#d8dce1;--soft:#f4f5f7;--acc:#1d4f91;--warn:#8a5300;--warn-bg:#fff6dd;--warn-line:#e0a100;--bad:#b3261e;--shade:rgba(0,0,0,.3)}
@media screen and (prefers-color-scheme:dark){:root{--bg:#15181c;--fg:#e3e6ea;--mut:#9ba4b0;--line:#363c44;--soft:#1e2227;--acc:#8fb8f5;--warn:#f2c66d;--warn-bg:#2b2412;--warn-line:#a77b12;--bad:#ff9d94;--shade:rgba(0,0,0,.7)}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0 auto;max-width:68rem;padding:2.5rem 1.5rem 4rem;background:var(--bg);color:var(--fg);font:1rem/1.55 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;overflow-wrap:break-word}
h1{margin:0 0 .5rem;font-size:1.75rem;line-height:1.2}
h2{margin:0 0 .75rem;font-size:1.25rem;line-height:1.3}
h3{margin:1.5rem 0 .5rem;font-size:1rem}
h1,h2,h3,.seed-name{font-weight:650}
p,ul{margin:0 0 .75rem}
p,li{max-width:46rem}
ul{padding-left:1.25rem}
li{margin:.25rem 0}
dd{margin:0;min-width:0}
a{color:var(--acc);text-underline-offset:.15em}
code{font:.9em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;overflow-wrap:anywhere}
code[title]{cursor:help}
.purpose{color:var(--mut);font-size:1.0625rem}
.meta{display:grid;grid-template-columns:max-content 1fr;gap:.3rem 1.25rem;margin:1.25rem 0 0;font-size:.9375rem}
.meta div,.chain div{display:contents}
.banner,.note{max-width:none;margin:.75rem 0;padding:.65rem 1rem;border-left:.3rem solid var(--acc);border-radius:0 .25rem .25rem 0;background:var(--soft)}
.banner{margin-top:1.75rem;font-size:1.0625rem}
.note{font-size:.9375rem}
.warn{border-left-color:var(--warn-line);background:var(--warn-bg)}
nav{margin-top:1.5rem;font-size:.875rem;line-height:2}
nav a{margin-right:1rem;white-space:nowrap;text-decoration:none}
nav a:hover,td a:hover,td a:focus{text-decoration:underline}
section{margin-top:2.25rem;padding-top:1.5rem;border-top:1px solid var(--line)}
.scroll{overflow-x:auto;margin:0 0 1rem;background:linear-gradient(90deg,var(--bg) 40%,transparent) 0 0/2.5rem 100% no-repeat local,linear-gradient(270deg,var(--bg) 40%,transparent) 100% 0/2.5rem 100% no-repeat local,radial-gradient(farthest-side at 0 50%,var(--shade),transparent) 0 0/1rem 100% no-repeat scroll,radial-gradient(farthest-side at 100% 50%,var(--shade),transparent) 100% 0/1rem 100% no-repeat scroll}
.scroll:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
table{border-collapse:collapse;border-top:2px solid;border-bottom:2px solid;font-size:.9375rem;font-variant-numeric:tabular-nums}
th,td{padding:.4rem .9rem;text-align:left;vertical-align:baseline}
th:first-child{padding-left:.25rem}
th:last-child,td:last-child{padding-right:.25rem}
thead th{border-bottom:1px solid;white-space:nowrap}
tbody th{font-weight:500}
tbody tr+tr>*{border-top:1px solid var(--line)}
th.num,.num{text-align:right}
.num,.nw{white-space:nowrap}
.long{min-width:16rem}
td a{text-decoration:none}
.results{font-size:1rem}
.results tbody>tr>*{padding-top:.55rem;padding-bottom:.55rem}
.mu{font-weight:650}
.sd,.ct{display:inline-block;text-align:right}
.ct,.st{font-size:.8125rem}
.meta dt,.chain dt,.pm,.sd,.ct,.unit,.tag,.na,.sum,.why,.mut,footer{color:var(--mut)}
.na{font-style:italic}
.st{display:inline-block;padding:0 .5em;border:1px solid;border-radius:1em;line-height:1.5}
.gap,.missing,.excluded,.failed{font-weight:650}
.warn>strong:first-child,.flag>strong,.gap,.missing,.excluded,.untraced .why{color:var(--warn)}
.failed{color:var(--bad)}
.disc{padding:0;list-style:none}
.disc>li{max-width:none;margin:0 0 .5rem;padding:.1rem 0 .1rem .8rem;border-left:.2rem solid var(--line)}
.disc>.flag,.untraced{border-color:var(--warn-line)}
.cell{margin-top:1.75rem;scroll-margin-top:.75rem}
.cell h3{margin:0 0 .25rem}
.back{margin-left:.5rem;font-size:.8125rem;font-weight:400}
.sum{font-size:.875rem;font-variant-numeric:tabular-nums}
.seeds{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(20.5rem,100%),1fr));gap:.75rem;align-items:start}
.seed{min-width:0;padding:.6rem .75rem;border:1px solid var(--line);border-radius:.3rem;font-size:.8125rem;scroll-margin-top:.75rem}
.seed p{margin:0 0 .35rem;font-size:.875rem}
.seed p:last-child{margin:0}
.seed p:first-child{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:.1rem .6rem}
.val{font-variant-numeric:tabular-nums}
.chain{display:grid;grid-template-columns:max-content 1fr;gap:.1rem .6rem;margin:0}
.chain span{display:block}
.cell:target h3,.cell:target .seed-name,.seed:target .seed-name{color:var(--acc)}
.cell:target .seed,.seed:target{border-color:var(--acc)}
footer{margin-top:2.5rem;padding-top:1rem;border-top:1px solid var(--line);font-size:.8125rem}
@media (max-width:40rem){body{padding:1.25rem 1rem 3rem}h1{font-size:1.4rem}.meta{grid-template-columns:1fr;gap:0}.meta dt{margin-top:.5rem}th,td{padding:.35rem .6rem}}
@media print{:root{color-scheme:light;font-size:10pt}body{max-width:none;padding:0}nav,.back{display:none}a{color:inherit;text-decoration:none}.scroll{overflow:visible;background:none}h2,h3{break-after:avoid}tr,.seed,.banner,.note{break-inside:avoid}.banner,.note{-webkit-print-color-adjust:exact;print-color-adjust:exact}.seeds{grid-template-columns:1fr 1fr}}
"""
    + "".join(f".w{n}{{min-width:{n / 2:g}ch}}" for n in range(3, _MAX_WIDTH_CLASS + 1))
    + "\n"
)
_STYLE = _Markup(f"<style>{_CSS}</style>")
# default-src 'none': no script, image, font, frame, form target or request of any kind; the
# style block above is allowed by the hash of exactly its text and no other style is.
_CSP = (
    "default-src 'none'; style-src 'sha256-"
    + base64.b64encode(hashlib.sha256(_CSS.encode("utf-8")).digest()).decode("ascii")
    + "'; base-uri 'none'; form-action 'none'"
)

_CELL_CLASS = {"mean": "mu", "pm": "pm", "std": "sd", "n": "ct", "none": "na"}
_HALF_WIDE = frozenset(".,-/() ")  # about half as wide as a digit in the fonts of the stack
_LONG_LABEL = 40  # characters; up to this a label is kept on one line
_SEP = " · "

# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------


def _th(*content: str | None, num: bool = False) -> _Markup:
    return _el("th", *content, scope="col", class_="num" if num else None)


def _label_class(text: str) -> str:
    """A label stays on one line and the table scrolls; only a long one may wrap."""
    return "nw" if len(text) <= _LONG_LABEL else "long"


def _row_head(label: str, *more: str | None) -> _Markup:
    return _el("th", label, *more, scope="row", class_=_label_class(label))


def _label(text: str, *more: str | None) -> _Markup:
    """A cell that names something (a metric, a baseline, a kind) rather than counts it."""
    return _el("td", text, *more, class_=_label_class(text))


def _num(*content: str | None) -> _Markup:
    return _el("td", *content, class_="num")


def _table(
    head: Sequence[str], rows: Iterable[Sequence[str]], *, label: str, cls: str | None = None
) -> _Markup:
    """A table inside its own scroll container (focusable, so a keyboard can scroll it)."""
    table = _block(
        "table",
        _block("thead", _el("tr", *head)),
        _block("tbody", *(_el("tr", *row) for row in rows)),
        class_=cls,
    )
    return _block("div", table, class_="scroll", role="region", aria_label=label, tabindex="0")


def _list(items: Iterable[str], cls: str | None = None) -> _Markup:
    return _block("ul", *items, class_=cls)


def _or_dash(text: str) -> str:
    return text if text.strip() else DASH


def _half_ch(text: str) -> int:
    """The width of a number as printed, in half-``ch`` steps, estimated: a digit is one ``ch``,
    punctuation about half of one, a dash about one and a half."""
    return sum(3 if c == DASH else 1 if c in _HALF_WIDE else 2 for c in text)


def _marked(seeds: Sequence[Seed], kind: str) -> str:
    """Seeds of one kind of gap, each marked as such; a dash when there are none."""
    return _join(", ", (_el("span", s, class_=kind) for s in _sorted_seeds(seeds))) or DASH


def _inline(spans: Iterable[Span]) -> _Markup:
    """A line the Markdown renderer prints too (``render.Span``): labels are emphasised."""
    return _cat(*(_el("strong", s.text) if s.kind == "strong" else s.text for s in spans))


def _disclosure(d: Disclosure) -> _Markup:
    nested = _list(_disclosure(c) for c in d.children) if d.children else None
    return _el("li", _inline(d.spans), nested, class_="flag" if d.flagged else None)


def _code(value: str | None) -> _Markup | None:
    return _el("code", value) if value else None


def _digest(value: str | None) -> _Markup | None:
    """A digest in its short form; the full value is the tooltip."""
    return _el("code", f"sha256:{short(value)}", title=value) if value else None


def _chain(r: ProvenanceRow) -> _Markup:
    """The recorded chain behind one value, link by link (the order of ``hpclab trace``). A
    link shows what the bundle recorded for it, one item per line, or says that nothing was."""
    job = f"{r.cluster_id}:{r.job_id}" if r.cluster_id and r.job_id else r.job_id
    spec = _cat("spec ", _digest(r.run_spec_hash)) if r.run_spec_hash else None
    commit = _cat("git ", _el("code", r.git_commit[:12], title=r.git_commit)) if r.git_commit else None
    links: list[tuple[str, list[str | None]]] = [
        ("evaluation", [_code(r.evaluation_id), r.evaluator]),
        ("artifact", [_code(r.artifact_id), _digest(r.artifact_digest)]),
        ("attempt", [_code(r.attempt_id)]),
        ("job", [_code(job)]),
        ("run", [_code(r.run_id), spec]),
        ("code", [_digest(r.code_digest), commit]),
        ("environment", [r.env_gpu, f"torch {r.env_torch}" if r.env_torch else None]),
    ]
    rows = []
    for name, parts in links:
        recorded = [part for part in parts if part]
        if len(recorded) > 1:
            value = _el("dd", _join(" ", (_el("span", part) for part in recorded)))
        else:
            value = _el("dd", *recorded) if recorded else _el("dd", "not recorded", class_="na")
        rows.append(_el("div", _el("dt", name), value))
    return _block("dl", *rows, class_="chain")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def render_html(
    bundle: Mapping[str, Any] | EvidenceBundle, *, digits: int = 4, bundle_id: str | None = None
) -> str:
    """The evidence report as one HTML document (the module docstring lists the guarantees).

    ``digits`` means what it means for the Markdown summary, and the two show the same cells.
    ``bundle_id`` names the stored bundle in the header and gives each cell its
    ``hpclab trace`` reference. An inconsistent bundle raises ``InvalidArgument``: a wrong table
    is never rendered.
    """
    _check_digits(digits)
    if bundle_id is not None and not _TAG_ID_RE.match(bundle_id):
        raise InvalidArgument(f"bundle id {bundle_id!r} may only contain letters, digits, _ and -")
    return _Report(parse_bundle(bundle), digits, bundle_id).document()


class _Report:
    """One rendering: the bundle, the options and the anchors every section agrees on."""

    def __init__(self, b: EvidenceBundle, digits: int, bundle_id: str | None) -> None:
        self.b = b
        self.digits = digits
        self.bundle_id = bundle_id
        self.metrics = b.metric_order()
        self.cell_ids = cell_ids(b)
        self.rows = {(r.group_label, r.metric, r.seed_key): r for r in b.provenance}
        self.disclosures = _integrity_disclosures(b.integrity) if b.integrity is not None else []
        # the record of every planned seed: p-<cell id>.seed-<slug>
        self.seed_anchors = {
            (g.label, m): {
                seed: f"{self.cell_anchor(g.label, m)}.seed-{slug}"
                for seed, slug in _unique_slugs(list(c.seed_status()), "s").items()
            }
            for g in b.groups
            for m, c in g.metrics.items()
        }

    def cell_anchor(self, label: str, metric: str) -> str:
        return f"p-{self.cell_ids[(label, metric)]}"

    def document(self) -> str:
        sections: list[tuple[str, str, str, list[str | None] | None]] = [
            ("results", "Results", "Results", self.results()),
            ("gaps", "Gaps", "Missing, failed and excluded runs", self.gaps()),
            ("per-seed", "Per-seed values", "Per-seed values", self.per_seed()),
            ("statistics", "Statistics", "Summary statistics", self.statistics()),
            ("differences", "Differences", "Differences vs baseline (descriptive)", self.differences()),
            ("incomparable", "Incomparable results", "Incomparable results", self.incomparable()),
            ("integrity", "Integrity", "Integrity", self.integrity()),
            ("definitions", "Definitions", "Definitions", self.definitions()),
            ("limitations", "Limitations", "Limitations", self.limitations()),
            ("provenance", "Provenance", "Provenance", self.provenance()),
        ]
        present = [(ident, nav, title, body) for ident, nav, title, body in sections if body is not None]
        head = _block(
            "head",
            _el("meta", charset="utf-8"),
            _el("meta", http_equiv="Content-Security-Policy", content=_CSP),
            _el("meta", name="viewport", content="width=device-width, initial-scale=1"),
            _el("title", self.b.title, _SEP, "evidence report"),
            _STYLE,
        )
        body = _block(
            "body",
            self.header(),
            *self.notices(),
            _el(
                "nav",
                _join(" ", (_el("a", nav, href=f"#{ident}") for ident, nav, _, _ in present)),
                aria_label="Sections",
            ),
            _block(
                "main",
                *(_block("section", _el("h2", title), *body, id=ident) for ident, _, title, body in present),
            ),
            _el(
                "footer",
                _el(
                    "p",
                    "One self-contained file: it runs no script and loads nothing. The complete record "
                    "behind this page is the bundle's manifest.json.",
                ),
            ),
        )
        return "<!DOCTYPE html>\n" + _block("html", head, body, lang="en") + "\n"

    # -- before the tables -------------------------------------------------

    def header(self) -> _Markup:
        b = self.b
        exp, contract = b.experiment, b.contract
        rows: list[tuple[str, str]] = []
        if exp.question:
            rows.append(("Question", exp.question))
        if exp.name or exp.id:
            ident = _cat("(", _el("code", exp.id), ")") if exp.id else None
            rows.append(("Experiment", _join(" ", [exp.name, ident])))
        rows.append(("Treatment (may differ)", _or_dash(", ".join(contract.treatment))))
        rows.append(("Invariants (must match)", _or_dash(", ".join(contract.invariants))))
        if contract.baseline:
            baseline = ", ".join(f"{k}={_scalar(v)}" for k, v in sorted(contract.baseline.items()))
            rows.append(("Baseline", baseline))
        generated = _cat(
            b.generated_at, " by hpclab ", b.hpclab_version, " (", _el("code", EVIDENCE_SCHEMA), ")"
        )
        rows.append(("Generated", generated))
        if self.bundle_id:
            rows.append(("Bundle", _el("code", self.bundle_id)))
        return _block(
            "header",
            _el("h1", b.title),
            _el("p", b.purpose, class_="purpose") if b.purpose.strip() else None,
            _block("dl", *(_el("div", _el("dt", k), _el("dd", v)) for k, v in rows), class_="meta"),
        )

    def notices(self) -> list[_Markup]:
        """Coverage first, then what else a reader must know before a number: all above the tables."""
        b, cov = self.b, self.b.coverage
        gaps = _el("a", "Missing, failed and excluded runs", href="#gaps")
        if not cov.complete:
            lead = "Coverage: NOT complete."
            rest = [
                f" {cov.included} of {cov.planned_runs} planned runs included ({cov.missing} missing, "
                f"{cov.failed} failed, {cov.excluded} excluded). Every gap is listed under ",
                gaps,
                ".",
            ]
        elif cells := b.gap_cells():
            lead = "Coverage: runs complete, metrics incomplete."
            rest = [
                f" All {cov.planned_runs} planned runs are included, but {cells} metric cell(s) have "
                "fewer values than planned; see ",
                gaps,
                ".",
            ]
        else:
            lead, rest = "Coverage: complete.", [f" All {cov.planned_runs} planned runs are included."]
        warn = len(rest) > 1
        out = [
            _el("p", _el("strong", lead), *rest, id="coverage", class_="banner warn" if warn else "banner")
        ]
        if b.incomparable:
            out.append(
                _el(
                    "p",
                    _el("strong", "Warning:"),
                    f" {len(b.incomparable)} incomparability issue(s) flagged; see ",
                    _el("a", "Incomparable results", href="#incomparable"),
                    " before reading the tables.",
                    id="incomparable-warning",
                    class_="note warn",
                )
            )
        if flagged := sum(1 for d in self.disclosures if d.flagged):
            out.append(
                _el(
                    "p",
                    _el("strong", "Note:"),
                    f" {flagged} integrity disclosure(s) affect how the numbers should be read; see ",
                    _el("a", "Integrity", href="#integrity"),
                    ".",
                    id="integrity-warning",
                    class_="note warn",
                )
            )
        return out

    # -- the sections (each returns the children of its <section>, after the heading) ----

    def metric_head(self, metric: str) -> _Markup:
        decl = self.b.decl(metric)
        return _cat(
            metric,
            _cat(" ", _el("span", f"({decl.unit})", class_="unit")) if decl.unit else None,
            f" {_arrow(decl)}" if decl.higher_is_better is not None else None,
        )

    def results(self) -> list[str | None]:
        b, metrics = self.b, self.metrics
        if not b.groups or not metrics:
            return [_el("p", RESULTS_INTRO), _el("p", "No results: the bundle has no groups or no metrics.")]
        head = [_th("Group"), *(_th(self.metric_head(m), num=True) for m in metrics)]
        aligned = {m: self.part_classes(m) for m in metrics}
        rows = [
            [
                _row_head(
                    g.label, _cat(" ", _el("span", "(baseline)", class_="tag")) if g.is_baseline else None
                ),
                *(self.result_cell(g, m, aligned[m]) for m in metrics),
            ]
            for g in b.groups
        ]
        return [
            _el("p", RESULTS_INTRO, " Each cell links to the provenance of its seeds."),
            _table(head, rows, label="Results", cls="results"),
        ]

    def part_classes(self, metric: str) -> dict[str, str]:
        """Width class for the ± and count parts of one results column, where its cells differ
        (a deviation that is a dash, 9 and 10 seeds): the parts then line up down the column."""
        widths: dict[str, set[int]] = {"std": set(), "n": set()}
        for g in self.b.groups:
            cell = g.metrics.get(metric)
            for role, text in _cell_parts(cell, self.digits):
                if role == "std":
                    widths[role].add(_half_ch(text))
                elif role == "n":  # a count short of its plan is set heavier, so a little wider
                    widths[role].add(_half_ch(text) + (cell is not None and cell.n < cell.expected_n))
        return {
            role: f" w{max(seen)}" if len(seen) > 1 and max(seen) <= _MAX_WIDTH_CLASS else ""
            for role, seen in widths.items()
        }

    def result_cell(self, g: Group, metric: str, aligned: Mapping[str, str]) -> _Markup:
        cell = g.metrics.get(metric)
        spans: list[str] = []
        for role, text in _cell_parts(cell, self.digits):
            part: str = text
            if role == "n" and cell is not None and cell.n < cell.expected_n:
                part = _el("span", text, class_="gap")  # inside, so the width class keeps one ch
            spans += [" ", _el("span", part, class_=_CELL_CLASS[role] + aligned.get(role, ""))]
        content = _cat(*spans[1:])
        if cell is None:  # not reported: nothing to trace
            return _num(content)
        return _num(_el("a", content, href=f"#{self.cell_anchor(g.label, metric)}"))

    def gaps(self) -> list[str | None]:
        b, cov = self.b, self.b.coverage
        out: list[str | None] = [_el("p", _gaps_intro(cov))]
        rows = []
        for g in b.groups:
            for m in self.metrics:
                cell = g.metrics.get(m)
                if cell is None or cell.n == cell.expected_n:
                    continue
                excluded = _join(
                    ", ",
                    (
                        _cat(_el("span", str(e.seed), class_="excluded"), f" ({e.reason})")
                        for e in cell.excluded
                    ),
                )
                rows.append(
                    [
                        _row_head(g.label),
                        _label(m),
                        _num(_el("span", f"{cell.n}/{cell.expected_n}", class_="gap")),
                        _el("td", _marked(cell.missing_seeds, "missing")),
                        _el("td", _marked(cell.failed_seeds, "failed")),
                        _el("td", excluded or DASH, class_="long" if excluded else None),
                    ]
                )
        if rows:
            head = [
                _th("Group"),
                _th("Metric"),
                _th("Included", num=True),
                _th("Missing seeds"),
                _th("Failed seeds"),
                _th("Excluded seeds (reason)"),
            ]
            out.append(_table(head, rows, label="Missing, failed and excluded runs"))
        elif cov.missing + cov.failed + cov.excluded == 0:
            out.append(_el("p", "No gaps: every planned run contributed a value to every reported metric."))
        else:
            out.append(_el("p", "No per-metric gaps are recorded; see the coverage counts and notes."))
        not_reported = [f"{g.label}/{m}" for g in b.groups for m in self.metrics if m not in g.metrics]
        if not_reported:
            out.append(_el("p", f"Metrics not reported at all: {', '.join(not_reported)}."))
        if cov.notes:
            out += [_el("p", "Notes:"), _list(_el("li", note) for note in cov.notes)]
        return out

    def per_seed(self) -> list[str | None]:
        b = self.b
        out: list[str | None] = []
        for m in self.metrics:
            cells = [(g, g.metrics[m]) for g in b.groups if m in g.metrics]
            seeds = sorted({s for _, c in cells for s in c.seed_status()}, key=lambda s: (_seed_order(s), s))
            if not seeds:
                continue
            rows = []
            for g, c in cells:
                status = c.seed_status()
                row = [_row_head(g.label)]
                for s in seeds:
                    st = status.get(s)
                    if st == "included":
                        value = _fmt(c.values_by_seed[s], self.digits)
                        row.append(_num(_el("a", value, href=f"#{self.seed_anchors[(g.label, m)][s]}")))
                    else:  # a gap is named; a seed this group never planned stays empty
                        row.append(_num(_el("span", st, class_=f"st {st}") if st else None))
                rows.append(row)
            head = [_th("Group"), *(_th(f"seed {s}", num=True) for s in seeds)]
            out += [_el("h3", self.metric_head(m)), _table(head, rows, label=f"Per-seed values of {m}")]
        return out or [_el("p", "No per-seed values.")]

    def statistics(self) -> list[str | None]:
        b, d = self.b, self.digits
        rows = []
        for g in b.groups:
            for m in self.metrics:
                c = g.metrics.get(m)
                if c is None:
                    continue
                counts = f"{c.n}/{c.expected_n}"
                rows.append(
                    [
                        _row_head(g.label),
                        _label(m),
                        _num(_el("span", counts, class_="gap") if c.n < c.expected_n else counts),
                        _num(_fmt(c.mean, d)),
                        _num(_fmt(c.std, d)),
                        _num(_fmt(c.sem, d)),
                        _num(_interval(c.ci_low, c.ci_high, d)),
                        _num(_fmt(c.min, d)),
                        _num(_fmt(c.max, d)),
                    ]
                )
        if not rows:
            return [_el("p", "No statistics.")]
        names = ["n", "Mean", "Std", "SEM", f"{_pct(b.ci_level)} CI", "Min", "Max"]
        head = [_th("Group"), _th("Metric"), *(_th(name, num=True) for name in names)]
        return [_table(head, rows, label="Summary statistics")]

    def differences(self) -> list[str | None]:
        b = self.b
        out: list[str | None] = [_el("p", _differences_intro(b))]
        if not b.differences:
            return [*out, _el("p", "No differences were computed for this bundle.")]
        rows = []
        for d in b.differences:
            decl = b.decl(d.metric)
            rows.append(
                [
                    _row_head(d.group_label),
                    _label(d.baseline_label),
                    _label(d.metric, f" {_arrow(decl)}" if decl.higher_is_better is not None else None),
                    _label(d.kind),
                    _num(f"{d.n} pairs" if d.kind == "paired" else f"{d.n} vs {d.n_baseline}"),
                    _num(_signed(d.mean_diff, self.digits)),
                    _num(_interval(d.ci_low, d.ci_high, self.digits)),
                ]
            )
        names = ["n", "Mean diff", f"{_pct(b.ci_level)} CI"]
        head = [
            _th("Group"),
            _th("Baseline"),
            _th("Metric"),
            _th("Kind"),
            *(_th(name, num=True) for name in names),
        ]
        return [*out, _table(head, rows, label="Differences vs baseline")]

    def incomparable(self) -> list[str | None]:
        if not self.b.incomparable:
            return [_el("p", "None flagged by the comparison contract checks.")]
        items = []
        for item in self.b.incomparable:
            details = _details_text(item.details)
            items.append(_el("li", _el("strong", item.reason), f": {details}" if details else None))
        return [
            _el("p", _el("strong", "Warning:"), f" {INCOMPARABLE_WARNING}", class_="note warn"),
            _list(items),
        ]

    def integrity(self) -> list[str | None] | None:
        if self.b.integrity is None:
            return None
        return [_el("p", INTEGRITY_INTRO), _list((_disclosure(d) for d in self.disclosures), "disc")]

    def definitions(self) -> list[str | None]:
        return [_list(_el("li", _inline(line)) for line in _definitions(self.b))]

    def limitations(self) -> list[str | None]:
        return [_list(_el("li", item) for item in _limitations(self.b))]

    def provenance(self) -> list[str | None]:
        b = self.b
        intro: list[str | None] = [
            "Each value traces to evaluation → artifact digest → attempt → scheduler job → run (spec hash) "
            "→ code → environment. Below: one block per cell of the results table, one record per planned "
            "seed. Digests are shortened; the full value is the tooltip and is in the bundle's manifest."
        ]
        if self.bundle_id:
            intro += [
                " With hpclab, ",
                _el("code", "hpclab trace <trace ref>", class_="nw"),
                " re-reads a cell's chain from the ledger and reports any drift.",
            ]
        out: list[str | None] = [_el("p", *intro)]
        if not b.provenance:
            out.append(_el("p", "No provenance rows are recorded in this bundle."))
        if untraced := _untraced(b, self.metrics):
            listed = ", ".join(untraced[:_MAX_LISTED_GAPS]) + (
                " …" if len(untraced) > _MAX_LISTED_GAPS else ""
            )
            out.append(
                _el(
                    "p",
                    _el("strong", "Warning:"),
                    f" {len(untraced)} included value(s) have no provenance row and cannot be traced: {listed}.",
                    class_="note warn",
                )
            )
        out += [self.cell_block(g, m) for g in b.groups for m in self.metrics if m in g.metrics]
        return out

    def cell_block(self, g: Group, metric: str) -> _Markup:
        """Everything behind one cell of the results table: its seeds, each with its chain."""
        cell = g.metrics[metric]
        summary: list[str | None] = [" ".join(text for _, text in _cell_parts(cell, self.digits))]
        if self.bundle_id:
            ref = f"{self.bundle_id}:{self.cell_ids[(g.label, metric)]}.mean"
            summary += [_SEP, "trace ref ", _el("code", ref)]
        return _block(
            "div",
            _el(
                "h3",
                g.label,
                _SEP,
                self.metric_head(metric),
                " ",
                _el("a", "back to the table", href="#results", class_="back"),
            ),
            _el("p", *summary, class_="sum"),
            _block(
                "div",
                *(
                    self.seed_record(g, metric, cell, seed, status)
                    for seed, status in cell.seed_status().items()
                ),
                class_="seeds",
            ),
            id=self.cell_anchor(g.label, metric),
            class_="cell",
        )

    def seed_record(self, g: Group, metric: str, cell: MetricCell, seed: str, status: str) -> _Markup:
        """One planned seed of a cell: its value or what happened to it, and the recorded chain."""
        row = self.rows.get((g.label, metric, seed))
        value = row.value if row is not None and row.value is not None else cell.values_by_seed.get(seed)
        head: list[str | None] = [_el("span", f"seed {seed}", class_="seed-name"), " "]
        lines: list[str | None] = []
        if status == "included":
            head.append(_el("span", repr(value), class_="val"))
        else:
            head.append(_el("span", status, class_=f"st {status}"))
            if value is not None:
                head += [" ", _el("span", f"recorded value {value!r}, not counted", class_="mut")]
            if status == "excluded":
                lines.append(_el("p", "Reason: ", cell.exclusion_reasons().get(seed, "")))
        untraced = row is None and status == "included"
        if row is not None:
            lines.append(_chain(row))
        else:
            why = "no provenance row: this value cannot be traced" if untraced else "no provenance row"
            lines.append(_el("p", why, class_="why"))
        return _block(
            "div",
            _el("p", *head),
            *lines,
            id=self.seed_anchors[(g.label, metric)][seed],
            class_="seed untraced" if untraced else "seed",
        )

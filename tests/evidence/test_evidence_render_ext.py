"""render.py extensions: cell ids, \\hpcval tagging, table options and integrity disclosures.

The pre-existing golden tests (tests/research) pin that none of this changes the default output.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from hpclab.domain.errors import InvalidArgument
from hpclab.services.render import (
    HPCVAL_PREAMBLE,
    cell_ids,
    parse_cell_id,
    render_latex,
    render_markdown,
)
from hpclab.services.stats import summarize


def _cell(values: dict[int, float], expected: int, **gaps: Any) -> dict[str, Any]:
    s = summarize([values[k] for k in sorted(values)])
    return {
        **{k: getattr(s, k) for k in ("n", "mean", "std", "sem", "ci_low", "ci_high", "min", "max")},
        "expected_n": expected,
        "values_by_seed": {str(k): v for k, v in values.items()},
        "missing_seeds": gaps.get("missing", []),
        "failed_seeds": gaps.get("failed", []),
        "excluded": gaps.get("excluded", []),
    }


def bundle(**extra: Any) -> dict[str, Any]:
    b: dict[str, Any] = {
        "schema": "hpclab.evidence/v1",
        "title": "Toy",
        "generated_at": "2026-09-27T12:00:00Z",
        "hpclab_version": "0.1.0",
        "metric_decls": [{"name": "val/acc", "higher_is_better": True, "unit": None}],
        "groups": [
            {
                "key": {"m": "a b"},
                "label": "a b",
                "is_baseline": True,
                "metrics": {"val/acc": _cell({1: 0.5, 2: 0.7}, 2)},
            },
            {"key": {"m": "a/b"}, "label": "a/b", "metrics": {"val/acc": _cell({1: 0.6}, 2, missing=[2])}},
            {"key": {"m": "[x]"}, "label": "[x]", "metrics": {"val/acc": _cell({1: 0.61, 2: 0.63}, 2)}},
        ],
        "coverage": {
            "planned_runs": 6,
            "included": 5,
            "missing": 1,
            "failed": 0,
            "excluded": 0,
            "complete": False,
        },
    }
    b.update(extra)
    return b


def test_cell_ids_are_unique_slugs_without_separators() -> None:
    ids = cell_ids(bundle())
    assert ids == {
        ("a b", "val/acc"): "a-b-1.val-acc",
        ("a/b", "val/acc"): "a-b-2.val-acc",
        ("[x]", "val/acc"): "x.val-acc",
    }
    for base in ids.values():
        assert parse_cell_id(base + ".mean") == (base, "mean")
        assert parse_cell_id(base + ".seed-2") == (base, "seed-2")
    for bad in ("a.b", "a.b.median", "a/b.c.mean", "a.b.c.mean", ""):
        with pytest.raises(InvalidArgument):
            parse_cell_id(bad)


def test_default_latex_has_no_tags() -> None:
    tex = render_latex(bundle())
    assert r"\hpcval" not in tex and HPCVAL_PREAMBLE not in tex


def test_hpcval_tags_wrap_every_printed_number() -> None:
    tex = render_latex(bundle(), hpcval_bundle_id="evb_TEST", bold_best=True)
    assert HPCVAL_PREAMBLE in tex
    assert (
        r"a b & $\hpcval{evb_TEST:a-b-1.val-acc.mean}{0.600} \pm \hpcval{evb_TEST:a-b-1.val-acc.std}{0.141}$"
        in tex
    )
    assert r"a/b & $\hpcval{evb_TEST:a-b-2.val-acc.mean}{0.600} \pm$ ---\textsuperscript{\dag}" in tex
    assert (
        r"{}[x] & $\mathbf{\hpcval{evb_TEST:x.val-acc.mean}{0.620} \pm \hpcval{evb_TEST:x.val-acc.std}{0.014}}$"
        in tex
    )
    with pytest.raises(InvalidArgument):
        render_latex(bundle(), hpcval_bundle_id="evb{bad}")


def test_table_options_spread_scale_rows_and_min_n() -> None:
    tex = render_latex(bundle(), spread="sem", scale=100, digits=1, groups=["[x]", "a/b"], min_n=2)
    rows = [line for line in tex.splitlines() if line.endswith(r"\\") and "&" in line][1:]
    assert rows == [r"{}[x] & $62.0 \pm 1.0$ \\", r"a/b & ---\textsuperscript{\S}\textsuperscript{\dag} \\"]
    assert r"val/acc ($\times 100$) $\uparrow$" in tex
    assert "standard error of the mean" in tex and "multiplied by 100" in tex
    assert r"\textsuperscript{\S}Fewer than 2 included seeds; value withheld." in tex
    assert "a b &" not in tex
    for kwargs in (
        {"groups": ["nope"]},
        {"scale": 0},
        {"scale": float("inf")},
        {"min_n": 0},
        {"spread": "var"},
    ):
        with pytest.raises(InvalidArgument):
            render_latex(bundle(), **kwargs)


def test_integrity_disclosures_render_in_markdown_and_latex() -> None:
    integrity = {
        "attempt_selection": "latest_valid",
        "post_hoc": [{"group_label": "a/b", "seed": 2, "run_id": "run_1"}],
        "late_exclusions": [{"group_label": "a b", "seed": 3, "run_id": "run_2", "reason": "odd_curve"}],
        "heterogeneity": [
            {"dimension": "gpu", "values": {"A100": 3, "H100": 2}, "unknown": 1, "within_groups": ["a b"]},
            {"dimension": "torch", "values": {"2.8.0": 5}, "unknown": 0, "within_groups": []},
        ],
        "multiple_valid_attempts": [
            {"group_label": "[x]", "seed": 1, "run_id": "run_3", "valid_attempts": 2}
        ],
        "notes": ["one extra note"],
    }
    b = bundle(integrity=integrity)
    md = render_markdown(b)
    section = md.split("## Integrity")[1].split("## Definitions")[0]
    assert "**Seeds added after results existed (post hoc):** a/b seed 2." in section
    assert r"a b seed 3 (odd\_curve)" in section
    assert r"\[x\] seed 1 (2 valid attempts)" in section
    assert "**mixed** gpu: A100 ×3, H100 ×2 (not recorded for 1 run(s)); mixed within a b" in section
    assert "  - torch: 2.8.0 ×5" in section and "- one extra note" in section
    tex = render_latex(b)
    assert "Seeds added after results existed (post hoc): a/b seed 2." in tex
    assert r"Excluded after the result was observed: a b seed 3 (odd\_curve)." in tex
    assert "Mixed recorded environment across included runs: gpu: A100 ×3, H100 ×2" in tex
    assert "torch: 2.8.0" not in tex  # homogeneous dimensions are not footnoted
    assert "1 run(s) had several valid attempts; the latest\\_valid attempt is reported." in tex
    assert "## Integrity" not in render_markdown(bundle())


def test_pinned_evaluations_are_worded_as_a_hand_choice() -> None:
    """``evaluation_refs`` bypass ``attempt_selection``: never claim the rule chose the attempt."""
    multi = {"group_label": "[x]", "seed": 1, "run_id": "run_3", "valid_attempts": 3}
    pinned = bundle(
        integrity={
            "attempt_selection": "first_valid",
            "evaluations_pinned": True,
            "multiple_valid_attempts": [
                {**multi, "rule": "evaluation_refs", "rule_attempt_id": "att_1", "overrides_rule": True}
            ],
        }
    )
    tex = render_latex(pinned)
    assert "Evaluations were chosen by hand (evaluation\\_refs), not by the first\\_valid rule" in tex
    assert (
        "1 run(s) had several valid attempts, and for 1 of them the reported attempt is not the one "
        "first\\_valid picks." in tex
    )
    assert "the first\\_valid attempt is reported" not in tex
    md = render_markdown(pinned)
    assert "**Evaluations pinned by the caller (evaluation\\_refs):**" in md
    assert r"\[x\] seed 1 (3 valid attempts; not the attempt first\_valid picks)" in md
    assert "rule first\\_valid picks one" not in md
    alone = bundle(integrity={"attempt_selection": "latest_valid", "evaluations_pinned": True})
    assert "no run had more than one valid attempt" in render_markdown(alone)
    assert "chosen by hand (evaluation\\_refs), not by the latest\\_valid rule." in render_latex(alone)
    plain = bundle(integrity={"attempt_selection": "latest_valid", "multiple_valid_attempts": [multi]})
    assert "1 run(s) had several valid attempts; the latest\\_valid attempt is reported." in render_latex(
        plain
    )
    assert "evaluation\\_refs" not in render_latex(plain) + render_markdown(plain)


def test_integrity_must_reference_existing_groups() -> None:
    b = bundle(integrity={"post_hoc": [{"group_label": "ghost", "seed": 1}]})
    with pytest.raises(InvalidArgument, match="unknown group"):
        render_markdown(b)
    ok = copy.deepcopy(b)
    ok["integrity"]["post_hoc"][0]["group_label"] = "a b"
    assert "a b seed 1" in render_markdown(ok)

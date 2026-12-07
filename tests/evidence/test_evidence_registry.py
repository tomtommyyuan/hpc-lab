"""The compare-area services work through the method registry (JSON params → Envelope), as the
controller, MCP server and CLI will call them."""

from __future__ import annotations

import json

from lab_support import Lab, build_scenario

from hpclab.services import compare, evidence, verify
from hpclab.services.context import ServiceContext
from hpclab.services.registry import Registry


def registry() -> Registry:
    reg = Registry()
    reg.register("results_compare", compare.results_compare, mutation=True)
    reg.register("comparison_get", compare.comparison_get)
    reg.register("evidence_export", evidence.evidence_export, mutation=True)
    reg.register("evidence_get", evidence.evidence_get)
    reg.register("evidence_write", evidence.evidence_write, mutation=True)
    reg.register("evidence_verify", verify.evidence_verify)
    reg.register("trace", verify.trace)
    return reg


def test_services_round_trip_through_json_envelopes(ctx: ServiceContext, lab: Lab, tmp_path: object) -> None:
    sc = build_scenario(lab)
    reg = registry()

    def call(method: str, params: dict[str, object]) -> dict[str, object]:
        env = reg.dispatch(ctx, method, json.loads(json.dumps(params)), request_id="r1")
        json.dumps(env)  # strictly JSON-serializable
        return env

    env = call(
        "results_compare",
        {
            "planned_run_set_ref": sc.experiment_id,
            "metric_names": ["acc"],
            "expected_seeds": [1, 2, 3],
            "comparison_contract": {"baseline": {"method": "erm"}, "ci_level": 0.9},
            "exclusions": [{"run_id": sc.runs[("erm", 2)], "reason": "node flaky"}],
        },
    )
    assert env["ok"], env["error"]
    data = env["data"]
    assert isinstance(data, dict) and "coverage" not in data and "warnings" not in data
    coverage = env["coverage"]
    assert isinstance(coverage, dict) and coverage["complete"] is False  # lifted into the envelope
    assert str(env["summary"]).startswith("2 group(s) × 1 metric(s)")
    cmp_id = data["comparison_id"]

    bad = call(
        "results_compare", {"planned_run_set_ref": sc.experiment_id, "metric_names": ["acc"], "extra": 1}
    )
    assert not bad["ok"] and bad["error"]["code"] == "invalid_argument"  # type: ignore[index]
    leak = call(
        "results_compare",
        {
            "planned_run_set_ref": sc.experiment_id,
            "metric_names": ["acc"],
            "comparison_contract": {
                "selection": {"rule": "best_by", "select_split": "val", "report_split": "val"}
            },
        },
    )
    assert leak["error"]["code"] == "policy_violation"  # type: ignore[index]

    assert call("comparison_get", {"comparison_id": f"hpclab://comparisons/{cmp_id}"})["ok"]
    exported = call(
        "evidence_export",
        {
            "purpose": "Table 1",
            "idempotency_key": "k",
            "comparison_ref": cmp_id,
            "formats": ["latex", "md"],
            "table_spec": {"decimals": 2, "stat": "mean_sem"},
        },
    )
    assert exported["ok"], exported["error"]
    bundle_id = exported["data"]["bundle_id"]  # type: ignore[index]
    assert exported["warnings"] and exported["coverage"]["complete"] is False  # type: ignore[index]
    tex = call("evidence_get", {"bundle_id": bundle_id, "file": "table.tex"})["data"]["content"]  # type: ignore[index]
    report = call("evidence_verify", {"bundle_ref": f"hpclab://evidence/{bundle_id}", "tex_content": tex})
    assert report["ok"] and report["data"]["ok"] is True  # type: ignore[index]
    traced = call("trace", {"cell_ref": f"{bundle_id}:erm.acc.mean"})
    assert traced["ok"] and traced["data"]["n"] == 2  # type: ignore[index]
    written = call("evidence_write", {"bundle_id": bundle_id, "out_dir": str(tmp_path)})
    assert written["ok"] and len(written["data"]["files"]) == 3  # type: ignore[index]

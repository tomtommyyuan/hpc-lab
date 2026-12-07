"""evidence_verify(recheck_remote=True) against the simulator's cluster filesystem and faults."""

from __future__ import annotations

from pathlib import Path

import pytest
from lab_support import Lab

from hpclab.domain.clock import FakeClock
from hpclab.services.evidence import evidence_export
from hpclab.services.verify import evidence_verify
from hpclab.testing.simctx import sim_context

pytestmark = pytest.mark.sim


def test_recheck_remote_rehashes_artifacts_and_survives_outages(tmp_path: Path) -> None:
    clock = FakeClock()
    with sim_context(tmp_path, clock=clock) as env:
        lab = Lab(env.ctx, clock)
        remote_dir = Path(env.remote_root) / "attempts"
        exp = lab.experiment(comparison={})
        plan = lab.plan(exp)
        arts = {}
        for seed, acc in ((1, 0.8), (2, 0.82), (3, 0.84)):
            rid = lab.run(exp, plan, method="erm", seed=seed)
            aid, _, _ = lab.valid(rid, acc=acc, remote_dir=str(remote_dir))
            arts[seed] = remote_dir / aid / "metrics.jsonl"
        ev = evidence_export(env.ctx, purpose="x", idempotency_key="k", planned_run_set_ref=exp)

        clean = evidence_verify(env.ctx, bundle_ref=ev.bundle_id, recheck_remote=True)
        assert clean.ok and clean.findings == [] and clean.artifacts_rechecked == 3
        assert {s.name: s.status for s in clean.coverage.sources}["remote:sim"] == "ok"
        assert clean.coverage.complete

        arts[1].write_text('{"metrics": {"acc": 0.99}}')  # overwritten after the fact
        arts[2].unlink()  # scratch purge
        changed = evidence_verify(env.ctx, bundle_ref=ev.bundle_id, recheck_remote=True)
        found = sorted(f.message for f in changed.findings if f.code == "ARTIFACT_DIGEST_CHANGED")
        assert len(found) == 2 and not changed.ok
        assert any("now hashes to sha256:" in m for m in found)
        assert any("missing or unreadable" in m for m in found)

        env.sim.set_faults(auth_required=True)
        outage = evidence_verify(env.ctx, bundle_ref=ev.bundle_id, recheck_remote=True)
        assert outage.findings == [] and outage.ok  # an unreachable cluster is not evidence of change
        assert {s.name: s.status for s in outage.coverage.sources}["remote:sim"] == "unauthorized"
        assert outage.coverage.complete is False and outage.artifacts_rechecked == 0
        env.sim.clear_faults()

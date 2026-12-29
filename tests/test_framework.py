"""Unit and end-to-end tests for the Heuristic Learning (HL) template framework."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl.harness import freeze_policy, measure_policy, run_dev_eval, verify_frozen_manifest
from hl.ledger import (
    check_anti_tuning_guardrail,
    diff_trials,
    find_contrastive_pairs,
    load_trace,
    load_trials,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_measure_policy_counts() -> None:
    metrics = measure_policy(REPO_ROOT / "policy" / "current.py")
    assert metrics.bytes > 0
    assert metrics.loc > 0
    assert metrics.ast_nodes > 10
    assert len(metrics.sha256) == 64


def test_dev_eval_diff_guardrail_and_freeze(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    freeze_dir = tmp_path / "freeze"

    # 1. Baseline explore pass
    r1 = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Baseline threshold policy",
        structure_tag="threshold-v1",
        ledger_dir=ledger_dir,
    )
    assert r1.record.trial_id == "T0001"
    assert r1.record.is_new_best is True
    assert r1.record.golden_passed == r1.record.golden_total
    assert r1.record.n_samples == 60

    # Contrastive pairs exist because baseline is intentionally imperfect
    trace1 = load_trace(ledger_dir, "T0001")
    pairs = find_contrastive_pairs(trace1, limit=3)
    assert len(pairs) > 0
    assert pairs[0]["nearest_pass"] is not None

    # 2. Improved policy written to temp path
    better_policy = tmp_path / "better_policy.py"
    better_policy.write_text(
        """import math
def decide(obs, state=None):
    e, n, d = float(obs['energy']), float(obs['noise']), float(obs['drift'])
    snr = e / (n + 0.15)
    if e < 0.25 or (n > 0.72 and abs(d) > 0.35):
        return 'escalate', {'snr': snr}
    if snr >= 1.35 and abs(d) <= 0.55 and math.hypot(e - 0.7, n - 0.2) < 0.65:
        return 'fast_path', {'snr': snr}
    return 'verify_path', {'snr': snr}
""",
        encoding="utf-8",
    )

    r2 = run_dev_eval(
        REPO_ROOT,
        kind="pivot",
        hypothesis="Model SNR + noise/drift interaction",
        structure_tag="snr-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    assert r2.record.trial_id == "T0002"
    assert r2.record.dev_score == 1.0
    assert r2.record.is_new_best is True

    # Sample-level diff confirms fixes and zero regressions
    diff = diff_trials(ledger_dir, "T0001", "T0002")
    assert len(diff.fixed) > 0
    assert len(diff.regressed) == 0
    assert len(diff.persistent_failures) == 0

    # 3. Two consecutive tune rounds trigger the anti-tuning pause guardrail
    run_dev_eval(
        REPO_ROOT,
        kind="tune",
        hypothesis="Tune threshold 1",
        structure_tag="snr-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    assert not check_anti_tuning_guardrail(load_trials(ledger_dir)).should_pause

    run_dev_eval(
        REPO_ROOT,
        kind="tune",
        hypothesis="Tune threshold 2",
        structure_tag="snr-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    guard = check_anti_tuning_guardrail(load_trials(ledger_dir))
    assert guard.should_pause is True
    assert guard.consecutive_tunes == 2

    # 4. Golden regression rejects a broken policy
    broken_policy = tmp_path / "broken.py"
    broken_policy.write_text("def decide(obs, state=None): return 'escalate', {}\n", encoding="utf-8")
    r_bad = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Always escalate (should fail golden)",
        structure_tag="broken",
        policy_path=broken_policy,
        ledger_dir=ledger_dir,
    )
    assert r_bad.record.status == "rejected_golden"
    assert r_bad.record.is_new_best is False
    assert len(r_bad.golden_failures) > 0

    # 5. Freeze + SHA-256 verification detects tampering
    exported = freeze_policy(
        REPO_ROOT,
        "v1",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
        freeze_root=freeze_dir,
    )
    manifest = verify_frozen_manifest(exported)
    assert manifest["name"] == "v1"

    # Tampering invalidates checksum
    (exported / "policy.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_frozen_manifest(exported)

    # Summary CSV stays in sync with trials.jsonl
    summary_lines = (ledger_dir / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(summary_lines) == 6  # header + 5 trials
    json_lines = (ledger_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(json_lines) == 5
    assert json.loads(json_lines[0])["trial_id"] == "T0001"


def test_episodic_run_sample_adapter(tmp_path: Path) -> None:
    """Verify optional adapter.run_sample + 2-arg summarize_obs for multi-step environments."""
    adapter = tmp_path / "episodic_adapter.py"
    adapter.write_text(
        """from hl.protocol import Sample

def load_dev_samples():
    return [Sample(sample_id="ep-1", obs={"start": 3}, target=3)]

def load_golden_samples(_path):
    return [Sample(sample_id="gold-ep-1", obs={"start": 2}, target=2)]

def run_sample(policy_module, sample):
    pos = int(sample.obs["start"])
    steps = 0
    state = {}
    while pos > 0 and steps < 10:
        act, _ = policy_module.decide({"pos": pos}, state)
        pos -= int(act)
        steps += 1
    return {"final_pos": pos, "steps": steps}, {"trace": steps}, 0.05

def score_sample(sample, prediction):
    ok = prediction["final_pos"] == 0 and prediction["steps"] <= sample.target
    return ok, 1.0 if ok else 0.0, None if ok else "slow"

def summarize_obs(obs, prediction):
    return {"start": obs["start"], "steps": prediction["steps"]}
""",
        encoding="utf-8",
    )
    policy = tmp_path / "step_policy.py"
    policy.write_text("def decide(obs, state=None): return 1, {}\n", encoding="utf-8")
    golden = tmp_path / "golden.json"
    golden.write_text("[]", encoding="utf-8")

    report = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Episodic stepper test",
        policy_path=policy,
        adapter_path=adapter,
        golden_path=golden,
        ledger_dir=tmp_path / "ledger",
    )
    assert report.record.dev_score == 1.0
    assert report.record.golden_passed == 1
    assert report.outcomes[0].obs_summary == {"start": 3, "steps": 3}


def test_compact_value_overfit_warning_and_ablation(tmp_path: Path) -> None:
    from hl.harness import run_ablation
    from hl.ledger import check_overfit_warning, compact_value

    # 1. Compact value summarizes long trajectory lists
    big = {"trajectory": [[i, i * 0.1] for i in range(140)], "note": "x" * 200}
    compacted = compact_value(big)
    assert isinstance(compacted["trajectory"], str)
    assert "len=140" in compacted["trajectory"]
    assert len(compacted["note"]) == 80

    # 2. Inner train/val split detects sender memorization overfit gap
    overfit_pol = tmp_path / "mem.py"
    overfit_pol.write_text(
        """M = {'parcelco.com':'Shipping','shopfast.com':'Receipts','grocerly.com':'Receipts',
'bankone.com':'Auth & Alerts','utilgrid.com':'Bills','dailybrief.io':'Newsletters',
'techdigest.io':'Newsletters','cloudid.com':'AI & Dev','modelhub.ai':'AI & Dev'}
def decide(o, s=None): return M.get(o['root_domain'], 'Receipts'), {}
""",
        encoding="utf-8",
    )
    golden = tmp_path / "empty.json"
    golden.write_text("[]", encoding="utf-8")
    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Memorize train domains",
        policy_path=overfit_pol,
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=tmp_path / "ledger",
    )
    assert rep.record.overfit_gap is not None and rep.record.overfit_gap > 0.4
    assert check_overfit_warning(rep.record) is not None

    # 3. Ablation isolates unique fixes per variant
    base = tmp_path / "b.py"
    va = tmp_path / "va.py"
    vb = tmp_path / "vb.py"
    base.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    va.write_text("def decide(o, s=None): return ('Shipping' if 'shipped' in o['subject'].lower() else 'Receipts'), {}\n", encoding="utf-8")
    vb.write_text("def decide(o, s=None): return ('Bills' if 'billing' in o['subject'].lower() else 'Receipts'), {}\n", encoding="utf-8")
    b_ent, vars_out = run_ablation(
        REPO_ROOT,
        base,
        [va, vb],
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py",
        golden_path=golden,
    )
    assert vars_out[0].delta_vs_base > 0
    assert vars_out[1].delta_vs_base > 0
    assert len(vars_out[0].unique_fixes) > 0
    assert len(vars_out[1].unique_fixes) > 0
    assert b_ent.delta_vs_base == 0.0



"""Meta-HL evaluator: scores `hl-template` itself across 8 real-world harness probes.

Run:
    uv run python meta/evaluate_template.py
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

from hl.cli import main as cli_main
from hl.harness import freeze_policy, run_ablation, run_dev_eval, verify_frozen_manifest
from hl.ledger import check_anti_tuning_guardrail, check_overfit_warning, load_trials

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "meta" / "tasks"


@dataclass(frozen=True)
class MetaCheck:
    name: str
    passed: bool
    detail: str


def _probe_prompt_budget() -> MetaCheck:
    agents_lines = len((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines())
    skill_lines = len(
        (REPO_ROOT / ".agents" / "skills" / "explore-policy" / "SKILL.md")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    ok = agents_lines <= 120 and skill_lines <= 80
    return MetaCheck(
        name="prompt_context_budget",
        passed=ok,
        detail=f"AGENTS.md={agents_lines}/120 lines, SKILL.md={skill_lines}/80 lines",
    )


def _probe_episodic_and_trace_compactness(tmp: Path) -> MetaCheck:
    ledger = tmp / "lander_ledger"
    pol = tmp / "naive_lander.py"
    pol.write_text("def decide(o, s=None): return (2 if o['vy'] < -0.3 else 0), {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Naive lander baseline",
        policy_path=pol,
        adapter_path=TASKS_DIR / "lunar_physics.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    # Run `hl failures` against the ledger containing 140-point trajectories
    buf = io.StringIO()
    cwd_orig = Path.cwd()
    try:
        # Temporarily evaluate formatting via CLI on a mini workspace pointing to ledger
        import os

        ws = tmp / "ws_lander"
        ws.mkdir()
        (ws / "ledger").symlink_to(ledger)
        os.chdir(ws)
        with redirect_stdout(buf):
            cli_main(["failures", "T0001", "--limit", "5"])
    finally:
        os.chdir(cwd_orig)

    out_len = len(buf.getvalue())
    ok = rep.record.n_samples == 20 and out_len < 3000 and "<list len=" in buf.getvalue()
    return MetaCheck(
        name="episodic_and_compact_traces",
        passed=ok,
        detail=f"episodes={rep.record.n_samples}, hl_failures_chars={out_len} (cap <3000)",
    )


def _probe_overfit_detection(tmp: Path) -> MetaCheck:
    ledger = tmp / "triage_ledger"
    # Policy that memorizes ONLY training domains -> 100% train, ~0% val (massive gap!)
    pol = tmp / "overfit_triage.py"
    pol.write_text(
        """MEM = {
    'parcelco.com': 'Shipping', 'shopfast.com': 'Receipts', 'grocerly.com': 'Receipts',
    'bankone.com': 'Auth & Alerts', 'utilgrid.com': 'Bills', 'dailybrief.io': 'Newsletters',
    'techdigest.io': 'Newsletters', 'cloudid.com': 'AI & Dev', 'modelhub.ai': 'AI & Dev',
}
def decide(obs, s=None):
    return MEM.get(obs['root_domain'], 'Receipts'), {}
""",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Domain memorizer (should trigger overfit warning)",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    warn = check_overfit_warning(rep.record)
    ok = (
        rep.record.dev_train_score is not None
        and rep.record.dev_val_score is not None
        and rep.record.overfit_gap is not None
        and rep.record.overfit_gap > 0.40
        and warn is not None
    )
    return MetaCheck(
        name="inner_overfit_detection",
        passed=ok,
        detail=(
            f"train={rep.record.dev_train_score}, val={rep.record.dev_val_score}, "
            f"gap={rep.record.overfit_gap}, warned={warn is not None}"
        ),
    )


def _probe_ablation_isolation(tmp: Path) -> MetaCheck:
    base = tmp / "base.py"
    var_a = tmp / "var_a.py"
    var_b = tmp / "var_b.py"
    var_ab = tmp / "var_ab.py"
    base.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    var_a.write_text(
        "def decide(o, s=None): return ('Shipping' if 'shipped' in o['subject'].lower() else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    var_b.write_text(
        "def decide(o, s=None): return ('Bills' if 'billing' in o['subject'].lower() else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    var_ab.write_text(
        "def decide(o, s=None): s2=o['subject'].lower(); return ('Shipping' if 'shipped' in s2 else 'Bills' if 'billing' in s2 else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    b_ent, variants = run_ablation(
        REPO_ROOT,
        base,
        [var_a, var_b, var_ab],
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
    )
    # var_ab should beat both var_a and var_b individually!
    va, vb, vab = variants
    ok = vab.dev_score > va.dev_score > b_ent.dev_score and vab.dev_score > vb.dev_score
    return MetaCheck(
        name="ablation_isolation",
        passed=ok,
        detail=f"base={b_ent.dev_score:.3f}, A={va.dev_score:.3f}, B={vb.dev_score:.3f}, A+B={vab.dev_score:.3f}",
    )


def _probe_guardrail_and_compression_immunity(tmp: Path) -> MetaCheck:
    ledger = tmp / "guard_ledger"
    pol = tmp / "p.py"
    pol.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    for kind in ("pivot", "tune", "compress", "tune"):
        run_dev_eval(
            REPO_ROOT,
            kind=kind,
            hypothesis=f"step {kind}",
            structure_tag="s1",
            policy_path=pol,
            adapter_path=TASKS_DIR / "shifting_triage.py",
            golden_path=golden,
            ledger_dir=ledger,
        )
    paused = check_anti_tuning_guardrail(load_trials(ledger)).should_pause
    run_dev_eval(
        REPO_ROOT,
        kind="pivot",
        hypothesis="reset on pivot",
        structure_tag="s2",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    reset_ok = not check_anti_tuning_guardrail(load_trials(ledger)).should_pause
    return MetaCheck(
        name="guardrail_2round_and_reset",
        passed=paused and reset_ok,
        detail=f"paused_after_2_tunes={paused}, reset_after_pivot={reset_ok}",
    )


def _probe_golden_and_freeze_integrity(tmp: Path) -> MetaCheck:
    ledger = tmp / "freeze_ledger"
    pol = tmp / "good.py"
    pol.write_text(
        """def decide(o, s=None):
    t = (o['subject'] + ' ' + o['snippet']).lower()
    if 'sign-in' in t or 'verification' in t: return 'Auth & Alerts', {}
    if 'billing' in t or 'payment due' in t: return 'Bills', {}
    return 'Receipts', {}
""",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")
    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Golden check",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    exported = freeze_policy(
        REPO_ROOT, "meta-v1", policy_path=pol, ledger_dir=ledger, freeze_root=tmp / "freeze"
    )
    verify_frozen_manifest(exported)
    (exported / "policy.py").write_text("# tampered\n", encoding="utf-8")
    tamper_caught = False
    try:
        verify_frozen_manifest(exported)
    except ValueError:
        tamper_caught = True
    ok = rep.record.golden_passed == rep.record.golden_total and tamper_caught
    return MetaCheck(
        name="golden_and_tamper_proof_freeze",
        passed=ok,
        detail=f"golden={rep.record.golden_passed}/{rep.record.golden_total}, tamper_caught={tamper_caught}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meta-HL evaluator for hl-template itself")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="hl_meta_") as td:
        tmp = Path(td)
        checks = [
            _probe_prompt_budget(),
            _probe_episodic_and_trace_compactness(tmp),
            _probe_overfit_detection(tmp),
            _probe_ablation_isolation(tmp),
            _probe_guardrail_and_compression_immunity(tmp),
            _probe_golden_and_freeze_integrity(tmp),
        ]

    passed = sum(c.passed for c in checks)
    score = round(100.0 * passed / len(checks), 1)
    print(f"Meta-HL Template Score: {score:.1f}/100 ({passed}/{len(checks)} probes passed)")
    for c in checks:
        icon = "PASS" if c.passed else "FAIL"
        print(f"  [{icon}] {c.name:32s} — {c.detail}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"score": score, "passed": passed, "total": len(checks), "checks": [asdict(c) for c in checks]}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())

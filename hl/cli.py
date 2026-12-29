"""Command-line interface for Heuristic Learning (HL) projects."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hl.harness import freeze_policy, run_ablation, run_dev_eval
from hl.ledger import (
    best_valid_trial,
    check_anti_tuning_guardrail,
    check_overfit_warning,
    compact_value,
    diff_trials,
    find_contrastive_pairs,
    load_trace,
    load_trials,
)


def _repo_root() -> Path:
    return Path.cwd()


def cmd_eval(args: argparse.Namespace) -> int:
    root = _repo_root()
    report = run_dev_eval(
        root,
        kind=args.kind,
        hypothesis=args.hypothesis,
        structure_tag=args.structure,
        policy_path=Path(args.policy) if args.policy else None,
        dry_run=args.dry_run,
    )
    r = report.record
    badge = "NEW BEST" if r.is_new_best else r.status.upper()
    print(f"[{r.trial_id}] {badge} | kind={r.kind} | structure={r.structure_tag}")
    print(
        f"  dev_score={r.dev_score:.4f} | pass_rate={r.pass_rate:.1%} ({r.n_samples} samples) "
        f"| golden={r.golden_passed}/{r.golden_total}"
    )
    if r.dev_train_score is not None and r.dev_val_score is not None and r.overfit_gap is not None:
        print(
            f"  inner split: train={r.dev_train_score:.4f} | val={r.dev_val_score:.4f} "
            f"| gap={r.overfit_gap:+.4f}"
        )
    print(
        f"  policy: {r.policy.bytes} B, {r.policy.loc} LOC, {r.policy.ast_nodes} AST nodes "
        f"| p95={r.p95_latency_ms:.3f} ms"
    )
    if report.golden_failures:
        print("  GOLDEN REGRESSIONS:")
        for fail in report.golden_failures:
            pred = compact_value(fail.prediction)
            print(f"    - {fail.sample_id}: pred={pred!r} target={fail.target!r}")

    overfit_msg = check_overfit_warning(r)
    if overfit_msg:
        print(f"  WARNING: {overfit_msg}")

    if not args.dry_run:
        guard = check_anti_tuning_guardrail(load_trials(root / "ledger"))
        if guard.should_pause:
            print(f"  WARNING: {guard.message}")
    return 1 if (report.golden_failures and not args.allow_golden_fail) else 0


def cmd_status(_args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trials = load_trials(ledger_dir)
    if not trials:
        print("No trials recorded yet. Run `uv run hl eval --kind explore --hypothesis ...`.")
        return 0

    best = best_valid_trial(trials)
    guard = check_anti_tuning_guardrail(trials)
    print(f"Trials recorded: {len(trials)}")
    if best:
        print(
            f"Current best:    {best.trial_id} | score={best.dev_score:.4f} "
            f"| pass={best.pass_rate:.1%} | {best.policy.bytes} B ({best.policy.ast_nodes} AST) "
            f"| structure={best.structure_tag}"
        )
    print(f"Guardrail:       {guard.message}")
    print("\nRecent trials:")
    for t in trials[-8:]:
        mark = "*" if best and t.trial_id == best.trial_id else " "
        gap_str = f" gap={t.overfit_gap:+.3f}" if t.overfit_gap is not None else ""
        print(
            f"  {mark} {t.trial_id} [{t.kind:8s}|{t.structure_tag}] "
            f"score={t.dev_score:.4f}{gap_str} golden={t.golden_passed}/{t.golden_total} "
            f"{t.policy.bytes}B — {t.hypothesis}"
        )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trials = {t.trial_id: t for t in load_trials(ledger_dir)}
    summary = diff_trials(ledger_dir, args.trial_a, args.trial_b)

    if args.trial_a in trials and args.trial_b in trials:
        ta, tb = trials[args.trial_a], trials[args.trial_b]
        print(
            f"Diff {ta.trial_id} -> {tb.trial_id}: "
            f"score {ta.dev_score:.4f} -> {tb.dev_score:.4f} ({tb.dev_score - ta.dev_score:+.4f}) | "
            f"bytes {ta.policy.bytes} -> {tb.policy.bytes} ({tb.policy.bytes - ta.policy.bytes:+d} B)"
        )
    print(
        f"  Fixed: {len(summary.fixed)} | Regressed: {len(summary.regressed)} "
        f"| Persistent failures: {len(summary.persistent_failures)} | Stable passes: {summary.stable_passes}"
    )

    if summary.fixed:
        print("\nFixed (wrong -> right):")
        for a, b in summary.fixed[: args.limit]:
            print(
                f"  + {b.sample_id}: {compact_value(a.prediction)!r} -> "
                f"{compact_value(b.prediction)!r} (target={b.target!r})"
            )
    if summary.regressed:
        print("\nRegressed (right -> wrong):")
        for a, b in summary.regressed[: args.limit]:
            print(
                f"  - {b.sample_id}: {compact_value(a.prediction)!r} -> "
                f"{compact_value(b.prediction)!r} (target={b.target!r})"
            )
    if summary.failure_tag_counts_b:
        print("\nRemaining failure tags:")
        for tag, count in summary.failure_tag_counts_b.items():
            print(f"  * {tag}: {count}")
    return 0


def cmd_failures(args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trial_id = args.trial_id
    if not trial_id:
        trials = load_trials(ledger_dir)
        if not trials:
            print("No trials recorded yet.")
            return 1
        trial_id = trials[-1].trial_id

    outcomes = load_trace(ledger_dir, trial_id)
    pairs = find_contrastive_pairs(outcomes, limit=args.limit)
    print(f"Contrastive failure analysis for {trial_id} (showing up to {args.limit}):")
    if not pairs:
        print("  Zero failures!")
        return 0
    for item in pairs:
        f = item["failure"]
        p = item["nearest_pass"]
        print(
            f"\n  FAIL {f.sample_id} [tag={f.failure_tag}] score={f.score:.3f} target={f.target!r}"
        )
        print(f"       obs={compact_value(f.obs_summary)} diag={compact_value(f.diagnostics)}")
        if p is not None:
            print(
                f"  NEAR {p.sample_id} (dist={item['distance']}) score={p.score:.3f} target={p.target!r}"
            )
            print(f"       obs={compact_value(p.obs_summary)} diag={compact_value(p.diagnostics)}")
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    root = _repo_root()
    base, variants = run_ablation(
        root,
        Path(args.base),
        [Path(v) for v in args.variants],
    )
    print(
        f"BASE {base.name:20s} | score={base.dev_score:8.4f} | pass={base.pass_rate:5.1%} "
        f"| gold={base.golden_passed}/{base.golden_total} | {base.bytes} B"
    )
    for v in variants:
        print(
            f"VAR  {v.name:20s} | score={v.dev_score:8.4f} ({v.delta_vs_base:+.4f}) "
            f"| pass={v.pass_rate:5.1%} | gold={v.golden_passed}/{v.golden_total} "
            f"| +{len(v.fixed_ids)}/-{len(v.regressed_ids)} (unique={len(v.unique_fixes)}) | {v.bytes} B"
        )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    root = _repo_root()
    extra = [Path(p) for p in args.artifact]
    dest = freeze_policy(
        root,
        args.name,
        policy_path=Path(args.policy) if args.policy else None,
        extra_artifacts=extra,
    )
    print(f"Frozen submission written to {dest} (SHA-256 manifest verified).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hl", description="Heuristic Learning (HL) CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate policy/current.py on dev split + golden cases")
    p_eval.add_argument("--kind", choices=["explore", "tune", "pivot", "compress"], required=True)
    p_eval.add_argument("--hypothesis", required=True, help="What this change tests")
    p_eval.add_argument("--structure", default="default", help="Current policy structure family")
    p_eval.add_argument("--policy", default=None, help="Optional alternate policy file path")
    p_eval.add_argument("--dry-run", action="store_true", help="Evaluate without writing to ledger")
    p_eval.add_argument(
        "--allow-golden-fail",
        action="store_true",
        help="Return exit code 0 even on golden regression (still recorded as rejected_golden)",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_status = sub.add_parser("status", help="Show best trial, history, and 2-round guardrail")
    p_status.set_defaults(func=cmd_status)

    p_diff = sub.add_parser("diff", help="Compare per-sample flips between two trials")
    p_diff.add_argument("trial_a")
    p_diff.add_argument("trial_b")
    p_diff.add_argument("--limit", type=int, default=10)
    p_diff.set_defaults(func=cmd_diff)

    p_fail = sub.add_parser(
        "failures",
        help="Show failing samples paired with nearest passing neighbors for contrastive diagnosis",
    )
    p_fail.add_argument("trial_id", nargs="?", default=None)
    p_fail.add_argument("--limit", type=int, default=5)
    p_fail.set_defaults(func=cmd_failures)

    p_ablate = sub.add_parser(
        "ablate",
        help="Run controlled multi-variant ablation on identical dev + golden splits",
    )
    p_ablate.add_argument("--base", required=True, help="Baseline policy path")
    p_ablate.add_argument("variants", nargs="+", help="One or more candidate variant policy paths")
    p_ablate.set_defaults(func=cmd_ablate)

    p_freeze = sub.add_parser("freeze", help="Freeze policy + SHA-256 manifest for blind referee")
    p_freeze.add_argument("name", help="Submission name under freeze/<name>/")
    p_freeze.add_argument("--policy", default=None)
    p_freeze.add_argument("--artifact", action="append", default=[], help="Extra artifact files")
    p_freeze.set_defaults(func=cmd_freeze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

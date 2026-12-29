"""Evaluation harness, policy complexity profiler, and SHA-256 freeze/verify utilities."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import math
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from hl.ledger import append_trial, best_valid_trial, load_trials, next_trial_id
from hl.protocol import (
    EvalReport,
    PolicyMetrics,
    Sample,
    SampleOutcome,
    TrialKind,
    TrialRecord,
    TrialStatus,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_policy(policy_path: Path) -> PolicyMetrics:
    source = policy_path.read_text(encoding="utf-8")
    raw = source.encode("utf-8")
    tree = ast.parse(source, filename=str(policy_path))
    ast_nodes = sum(1 for _ in ast.walk(tree))
    loc = sum(
        1
        for line in source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    return PolicyMetrics(
        bytes=len(raw),
        loc=loc,
        ast_nodes=ast_nodes,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def load_module_from_path(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def evaluate_samples(
    policy_module: ModuleType,
    adapter_module: ModuleType,
    samples: list[Sample],
) -> list[SampleOutcome]:
    if not hasattr(policy_module, "decide"):
        raise AttributeError("Policy module must define `decide(obs, state=None) -> (pred, diag)`")

    outcomes: list[SampleOutcome] = []
    has_runner = hasattr(adapter_module, "run_sample")
    has_summarizer = hasattr(adapter_module, "summarize_obs")
    summarizer_takes_pred = (
        has_summarizer and len(inspect.signature(adapter_module.summarize_obs).parameters) >= 2
    )
    for sample in samples:
        if has_runner:
            prediction, diagnostics, elapsed_ms = adapter_module.run_sample(policy_module, sample)
        else:
            state: dict[str, Any] = {}
            t0 = time.perf_counter()
            result = policy_module.decide(dict(sample.obs), state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if isinstance(result, tuple) and len(result) == 2:
                prediction, diagnostics = result
            else:
                prediction, diagnostics = result, {}

        passed, score, failure_tag = adapter_module.score_sample(sample, prediction)
        if summarizer_takes_pred:
            obs_summary = adapter_module.summarize_obs(sample.obs, prediction)
        elif has_summarizer:
            obs_summary = adapter_module.summarize_obs(sample.obs)
        else:
            obs_summary = dict(sample.obs)
        outcomes.append(
            SampleOutcome(
                sample_id=sample.sample_id,
                passed=bool(passed),
                score=float(score),
                prediction=prediction,
                target=sample.target,
                diagnostics=diagnostics if isinstance(diagnostics, dict) else {"raw": diagnostics},
                latency_ms=round(elapsed_ms, 4),
                failure_tag=failure_tag,
                obs_summary=obs_summary,
            )
        )
    return outcomes


def run_dev_eval(
    repo_root: Path,
    *,
    kind: TrialKind,
    hypothesis: str,
    structure_tag: str = "default",
    policy_path: Path | None = None,
    adapter_path: Path | None = None,
    golden_path: Path | None = None,
    ledger_dir: Path | None = None,
    dry_run: bool = False,
) -> EvalReport:
    policy_path = policy_path or (repo_root / "policy" / "current.py")
    adapter_path = adapter_path or (repo_root / "task" / "adapter.py")
    golden_path = golden_path or (repo_root / "task" / "golden.json")
    ledger_dir = ledger_dir or (repo_root / "ledger")

    policy_mod = load_module_from_path("hl_policy_runtime", policy_path)
    adapter_mod = load_module_from_path("hl_task_adapter", adapter_path)

    dev_samples: list[Sample] = adapter_mod.load_dev_samples()
    dev_outcomes = evaluate_samples(policy_mod, adapter_mod, dev_samples)

    golden_samples: list[Sample] = adapter_mod.load_golden_samples(golden_path)
    golden_outcomes = evaluate_samples(policy_mod, adapter_mod, golden_samples)
    golden_failures = [o for o in golden_outcomes if not o.passed]

    dev_score = sum(o.score for o in dev_outcomes) / max(1, len(dev_outcomes))
    pass_rate = sum(1 for o in dev_outcomes if o.passed) / max(1, len(dev_outcomes))
    p95_latency = _percentile([o.latency_ms for o in dev_outcomes], 0.95)
    metrics = measure_policy(policy_path)

    existing = load_trials(ledger_dir)
    prev_best = best_valid_trial(existing)
    trial_id = next_trial_id(existing)
    parent_id = existing[-1].trial_id if existing else None

    if golden_failures:
        status: TrialStatus = "rejected_golden"
        is_new_best = False
    elif prev_best is None:
        status = "baseline"
        is_new_best = True
    else:
        status = "kept"
        better_score = round(dev_score, 9) > round(prev_best.dev_score, 9)
        tied_smaller = (
            round(dev_score, 9) == round(prev_best.dev_score, 9)
            and metrics.bytes < prev_best.policy.bytes
        )
        is_new_best = better_score or tied_smaller

    record = TrialRecord(
        trial_id=trial_id,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=current_git_commit(repo_root),
        kind=kind,
        structure_tag=structure_tag,
        hypothesis=hypothesis,
        parent_id=parent_id,
        dev_score=round(dev_score, 6),
        pass_rate=round(pass_rate, 6),
        n_samples=len(dev_outcomes),
        golden_passed=len(golden_outcomes) - len(golden_failures),
        golden_total=len(golden_outcomes),
        p95_latency_ms=round(p95_latency, 4),
        policy=metrics,
        is_new_best=is_new_best,
        status=status,
    )

    if not dry_run:
        append_trial(ledger_dir, record, dev_outcomes)

    return EvalReport(record=record, outcomes=dev_outcomes, golden_failures=golden_failures)


def freeze_policy(
    repo_root: Path,
    name: str,
    *,
    policy_path: Path | None = None,
    extra_artifacts: list[Path] | None = None,
    ledger_dir: Path | None = None,
    freeze_root: Path | None = None,
) -> Path:
    """Snapshot policy + optional learned artifacts with SHA-256 manifest for blind refereeing."""
    policy_path = policy_path or (repo_root / "policy" / "current.py")
    ledger_dir = ledger_dir or (repo_root / "ledger")
    freeze_root = freeze_root or (repo_root / "freeze")

    dest = freeze_root / name
    dest.mkdir(parents=True, exist_ok=True)
    frozen_policy = dest / "policy.py"
    shutil.copy2(policy_path, frozen_policy)

    files_manifest: dict[str, dict[str, Any]] = {
        "policy.py": {
            "sha256": sha256_file(frozen_policy),
            "bytes": frozen_policy.stat().st_size,
        }
    }

    for artifact in extra_artifacts or []:
        target = dest / artifact.name
        shutil.copy2(artifact, target)
        files_manifest[artifact.name] = {
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
        }

    trials = load_trials(ledger_dir)
    best = best_valid_trial(trials)
    metrics = measure_policy(frozen_policy)
    manifest = {
        "name": name,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": current_git_commit(repo_root),
        "policy_metrics": metrics.to_dict(),
        "best_dev_trial": best.to_dict() if best else None,
        "files": files_manifest,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dest


def verify_frozen_manifest(freeze_dir: Path) -> dict[str, Any]:
    """Verify every file listed in manifest.json matches its recorded SHA-256 checksum."""
    manifest_path = freeze_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {freeze_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_name, meta in manifest["files"].items():
        fpath = freeze_dir / rel_name
        if not fpath.exists():
            raise FileNotFoundError(f"Frozen file missing: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel_name}: expected {meta['sha256']}, got {actual}"
            )
    return manifest

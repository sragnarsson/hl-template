"""Zero-dependency formal invariant combinators for Heuristic Learning (HL).

Unifies three formal verification traditions behind one adapter hook
(`check_invariants(policy_module) -> list[SampleOutcome]`):
  1. BFO / Olog symmetry (`check_bfo_symmetry`): relabel Independent Continuant IDs.
  2. Explicit-state BFS reachability (`check_state_invariants`): TLC/Quint-style
     shortest counterexample traces.
  3. EoP operation-counting & equivalence (`TrackedInt`, `check_equivalence_and_ops`):
     exact input equivalence, primitive op budgets, and branch-free AST/comparison checks.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import ModuleType
from typing import Any, Self

from hl.protocol import Sample, SampleOutcome

_BRANCH_NODES = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While)
_BRANCH_CALLS = frozenset({"abs", "min", "max"})


def _primary_decision(result: Any) -> Any:
    return result[0] if isinstance(result, tuple) and len(result) == 2 else result


def _canonical_key(state: Any) -> str:
    try:
        return json.dumps(state, sort_keys=True, default=repr)
    except TypeError:
        return repr(state)


def check_bfo_symmetry(
    policy_module: ModuleType,
    samples: Sequence[Sample],
    *,
    ic_keys: Sequence[str],
    unseen_prefix: str = "__bfo_ic__",
) -> list[SampleOutcome]:
    """Verify policy decisions are invariant to relabeling Independent Continuant (IC) IDs."""
    outcomes: list[SampleOutcome] = []
    for ic_key in ic_keys:
        distinct_vals: list[Any] = []
        seen_keys: set[str] = set()
        for s in samples:
            if ic_key in s.obs:
                k = _canonical_key(s.obs[ic_key])
                if k not in seen_keys:
                    seen_keys.add(k)
                    distinct_vals.append(s.obs[ic_key])

        violation: SampleOutcome | None = None
        for s in samples:
            if ic_key not in s.obs:
                continue
            orig_val = s.obs[ic_key]
            orig_pred = _primary_decision(policy_module.decide(dict(s.obs), {}))
            candidates: list[Any] = [v for v in distinct_vals if v != orig_val][:1]
            if isinstance(orig_val, str):
                candidates.append(f"{unseen_prefix}_{ic_key}")
            elif isinstance(orig_val, bool):
                candidates.append(not orig_val)
            elif isinstance(orig_val, int):
                candidates.append(orig_val + 100_003)

            for new_val in candidates:
                swapped_obs = dict(s.obs)
                swapped_obs[ic_key] = new_val
                swapped_pred = _primary_decision(policy_module.decide(swapped_obs, {}))
                if swapped_pred != orig_pred:
                    violation = SampleOutcome(
                        sample_id=f"inv:bfo:{ic_key}",
                        passed=False,
                        score=0.0,
                        prediction=swapped_pred,
                        target=orig_pred,
                        diagnostics={
                            "witness_sample": s.sample_id,
                            "orig_ic": orig_val,
                            "swapped_ic": new_val,
                        },
                        latency_ms=0.0,
                        failure_tag="bfo_ic_leakage",
                        obs_summary={
                            "sample_id": s.sample_id,
                            "ic_key": ic_key,
                            "orig": orig_val,
                            "swapped": new_val,
                        },
                    )
                    break
            if violation is not None:
                break

        if violation is not None:
            outcomes.append(violation)
        else:
            outcomes.append(
                SampleOutcome(
                    sample_id=f"inv:bfo:{ic_key}",
                    passed=True,
                    score=1.0,
                    prediction="invariant_holds",
                    target="invariant_holds",
                    diagnostics={"checked_samples": len(samples)},
                    latency_ms=0.0,
                    obs_summary={"ic_key": ic_key},
                )
            )
    return outcomes


def check_state_invariants(
    policy_module: ModuleType,
    initial_states: Sequence[Any],
    step_fn: Callable[[Any, ModuleType], Iterable[tuple[str, Any]]],
    invariants: Mapping[str, Callable[[Any], bool]],
    *,
    max_depth: int = 6,
    max_states: int = 2000,
) -> list[SampleOutcome]:
    """Bounded BFS reachability checker emitting shortest counterexample traces."""
    queue: deque[tuple[Any, int, list[dict[str, Any]]]] = deque()
    visited: set[str] = set()
    violations: dict[str, SampleOutcome] = {}
    explored = 0

    for idx, init_state in enumerate(initial_states):
        key = _canonical_key(init_state)
        if key not in visited:
            visited.add(key)
            trace = [{"step": 0, "event": f"init:{idx}", "state": init_state}]
            queue.append((init_state, 0, trace))

    while queue and explored < max_states and len(violations) < len(invariants):
        state, depth, trace = queue.popleft()
        explored += 1

        for inv_name, pred in invariants.items():
            if inv_name in violations:
                continue
            if not pred(state):
                violations[inv_name] = SampleOutcome(
                    sample_id=f"inv:state:{inv_name}",
                    passed=False,
                    score=0.0,
                    prediction={"violating_state": state, "depth": depth},
                    target="invariant_holds",
                    diagnostics={"counterexample_trace": trace},
                    latency_ms=0.0,
                    failure_tag=f"invariant:{inv_name}",
                    obs_summary={"invariant": inv_name, "depth": depth},
                )

        if depth >= max_depth or len(violations) == len(invariants):
            continue

        for event_label, next_state in step_fn(state, policy_module):
            next_key = _canonical_key(next_state)
            if next_key in visited:
                continue
            visited.add(next_key)
            next_trace = [*trace, {"step": depth + 1, "event": event_label, "state": next_state}]
            queue.append((next_state, depth + 1, next_trace))

    outcomes: list[SampleOutcome] = []
    for inv_name in invariants:
        if inv_name in violations:
            outcomes.append(violations[inv_name])
        else:
            outcomes.append(
                SampleOutcome(
                    sample_id=f"inv:state:{inv_name}",
                    passed=True,
                    score=1.0,
                    prediction="invariant_holds",
                    target="invariant_holds",
                    diagnostics={"states_explored": explored, "max_depth": max_depth},
                    latency_ms=0.0,
                    obs_summary={"invariant": inv_name},
                )
            )
    return outcomes


class BranchDisallowedError(ValueError):
    """Raised when a branch-free EoP policy performs data-dependent comparisons."""


class TrackedInt(int):
    """Integer proxy counting primitive arithmetic/bitwise ops for EoP complexity contracts."""

    _counter: list[int]
    _ban_comparisons: bool

    def __new__(
        cls,
        value: int,
        counter: list[int] | None = None,
        *,
        ban_comparisons: bool = False,
    ) -> Self:
        obj = super().__new__(cls, int(value))
        obj._counter = counter if counter is not None else [0]
        obj._ban_comparisons = ban_comparisons
        return obj

    def _op(self, val: int) -> TrackedInt:
        self._counter[0] += 1
        return TrackedInt(val, self._counter, ban_comparisons=self._ban_comparisons)

    def _cmp(self, op_name: str, result: bool) -> bool:
        if self._ban_comparisons:
            raise BranchDisallowedError(f"Forbidden comparison '{op_name}' in branch-free kernel")
        self._counter[0] += 1
        return result

    def __add__(self, other: int) -> TrackedInt:
        return self._op(int.__add__(self, other))

    def __radd__(self, other: int) -> TrackedInt:
        return self._op(int.__radd__(self, other))

    def __sub__(self, other: int) -> TrackedInt:
        return self._op(int.__sub__(self, other))

    def __rsub__(self, other: int) -> TrackedInt:
        return self._op(int.__rsub__(self, other))

    def __mul__(self, other: int) -> TrackedInt:
        return self._op(int.__mul__(self, other))

    def __rmul__(self, other: int) -> TrackedInt:
        return self._op(int.__rmul__(self, other))

    def __floordiv__(self, other: int) -> TrackedInt:
        return self._op(int.__floordiv__(self, other))

    def __rfloordiv__(self, other: int) -> TrackedInt:
        return self._op(int.__rfloordiv__(self, other))

    def __mod__(self, other: int) -> TrackedInt:
        return self._op(int.__mod__(self, other))

    def __rmod__(self, other: int) -> TrackedInt:
        return self._op(int.__rmod__(self, other))

    def __and__(self, other: int) -> TrackedInt:
        return self._op(int.__and__(self, other))

    def __rand__(self, other: int) -> TrackedInt:
        return self._op(int.__rand__(self, other))

    def __or__(self, other: int) -> TrackedInt:
        return self._op(int.__or__(self, other))

    def __ror__(self, other: int) -> TrackedInt:
        return self._op(int.__ror__(self, other))

    def __xor__(self, other: int) -> TrackedInt:
        return self._op(int.__xor__(self, other))

    def __rxor__(self, other: int) -> TrackedInt:
        return self._op(int.__rxor__(self, other))

    def __lshift__(self, other: int) -> TrackedInt:
        return self._op(int.__lshift__(self, other))

    def __rlshift__(self, other: int) -> TrackedInt:
        return self._op(int.__rlshift__(self, other))

    def __rshift__(self, other: int) -> TrackedInt:
        return self._op(int.__rshift__(self, other))

    def __rrshift__(self, other: int) -> TrackedInt:
        return self._op(int.__rrshift__(self, other))

    def __invert__(self) -> TrackedInt:
        return self._op(int.__invert__(self))

    def __neg__(self) -> TrackedInt:
        return self._op(int.__neg__(self))

    def __pos__(self) -> TrackedInt:
        return self._op(int.__pos__(self))

    def __abs__(self) -> TrackedInt:
        if self._ban_comparisons:
            raise BranchDisallowedError("Forbidden abs() in branch-free kernel")
        return self._op(int.__abs__(self))

    def __lt__(self, other: object) -> bool:
        return self._cmp("<", super().__lt__(other))  # type: ignore[arg-type]

    def __le__(self, other: object) -> bool:
        return self._cmp("<=", super().__le__(other))  # type: ignore[arg-type]

    def __gt__(self, other: object) -> bool:
        return self._cmp(">", super().__gt__(other))  # type: ignore[arg-type]

    def __ge__(self, other: object) -> bool:
        return self._cmp(">=", super().__ge__(other))  # type: ignore[arg-type]


def wrap_tracked_ints(
    obj: Any, counter: list[int], *, ban_comparisons: bool = False
) -> Any:
    """Recursively wrap int leaves (excluding bool) in TrackedInt sharing `counter`."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return TrackedInt(obj, counter, ban_comparisons=ban_comparisons)
    if isinstance(obj, list):
        return [wrap_tracked_ints(x, counter, ban_comparisons=ban_comparisons) for x in obj]
    if isinstance(obj, tuple):
        return tuple(wrap_tracked_ints(x, counter, ban_comparisons=ban_comparisons) for x in obj)
    if isinstance(obj, dict):
        return {
            k: wrap_tracked_ints(v, counter, ban_comparisons=ban_comparisons)
            for k, v in obj.items()
        }
    return obj


def _find_forbidden_branch_node(source: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, _BRANCH_NODES):
            return f"{type(node).__name__} at line {getattr(node, 'lineno', '?')}"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _BRANCH_CALLS
        ):
            return f"{node.func.id}() at line {getattr(node, 'lineno', '?')}"
    return None


def check_equivalence_and_ops(
    policy_module: ModuleType,
    reference_fn: Callable[[dict[str, Any]], Any],
    test_inputs: Sequence[dict[str, Any]],
    *,
    max_ops: int | None = None,
    ban_branches: bool = False,
    policy_source: str | None = None,
) -> list[SampleOutcome]:
    """Verify exact equivalence against reference_fn plus optional EoP op/branch contracts."""
    outcomes: list[SampleOutcome] = []
    branch_violation: str | None = None
    if ban_branches:
        src = policy_source
        if src is None:
            try:
                src = inspect.getsource(policy_module)
            except (OSError, TypeError):
                src = None
        if src is not None:
            branch_violation = _find_forbidden_branch_node(src)

    equiv_fail: SampleOutcome | None = None
    max_observed_ops = 0
    cmp_violation: str | None = None
    cmp_witness: dict[str, Any] | None = None

    for idx, inp in enumerate(test_inputs):
        expected = reference_fn(inp)
        counter = [0]
        wrapped_inp = wrap_tracked_ints(inp, counter, ban_comparisons=ban_branches)
        try:
            actual = _primary_decision(policy_module.decide(wrapped_inp, {}))
        except BranchDisallowedError as exc:
            cmp_violation = str(exc)
            cmp_witness = inp
            break
        actual_val = int(actual) if isinstance(actual, TrackedInt) else actual
        max_observed_ops = max(max_observed_ops, counter[0])
        if actual_val != expected and equiv_fail is None:
            pred_hex = hex(actual_val) if isinstance(actual_val, int) else repr(actual_val)
            exp_hex = hex(expected) if isinstance(expected, int) else repr(expected)
            equiv_fail = SampleOutcome(
                sample_id="inv:equiv",
                passed=False,
                score=0.0,
                prediction={"val": actual_val, "hex": pred_hex},
                target={"val": expected, "hex": exp_hex},
                diagnostics={"index": idx, "input": inp},
                latency_ms=0.0,
                failure_tag="equiv_mismatch",
                obs_summary={"index": idx, "pred": pred_hex, "target": exp_hex},
            )

    if equiv_fail is not None:
        outcomes.append(equiv_fail)
    elif cmp_violation is not None:
        outcomes.append(
            SampleOutcome(
                sample_id="inv:equiv",
                passed=False,
                score=0.0,
                prediction=cmp_violation,
                target="exact_branch_free_match",
                diagnostics={"input": cmp_witness},
                latency_ms=0.0,
                failure_tag="eop_branch_forbidden",
                obs_summary={"reason": cmp_violation},
            )
        )
    else:
        outcomes.append(
            SampleOutcome(
                sample_id="inv:equiv",
                passed=True,
                score=1.0,
                prediction="exact_match",
                target="exact_match",
                diagnostics={"checked_inputs": len(test_inputs)},
                latency_ms=0.0,
                obs_summary={"checked_inputs": len(test_inputs)},
            )
        )

    if max_ops is not None or ban_branches:
        reasons: list[str] = []
        if branch_violation is not None:
            reasons.append(f"forbidden_branch:{branch_violation}")
        if cmp_violation is not None:
            reasons.append(cmp_violation)
        if max_ops is not None and max_observed_ops > max_ops:
            reasons.append(f"ops={max_observed_ops}>{max_ops}")
        if reasons:
            outcomes.append(
                SampleOutcome(
                    sample_id="inv:eop_contract",
                    passed=False,
                    score=0.0,
                    prediction={"max_ops": max_observed_ops, "violations": reasons},
                    target={"max_ops": f"<={max_ops}" if max_ops is not None else "unbounded", "branch_free": ban_branches},
                    diagnostics={"violations": reasons, "max_ops": max_observed_ops},
                    latency_ms=0.0,
                    failure_tag="eop_contract_violation",
                    obs_summary={"max_ops": max_observed_ops, "reason": reasons[0]},
                )
            )
        else:
            outcomes.append(
                SampleOutcome(
                    sample_id="inv:eop_contract",
                    passed=True,
                    score=1.0,
                    prediction={"max_ops": max_observed_ops},
                    target={"max_ops": f"<={max_ops}" if max_ops is not None else "unbounded", "branch_free": ban_branches},
                    diagnostics={"max_ops": max_observed_ops},
                    latency_ms=0.0,
                    obs_summary={"max_ops": max_observed_ops},
                )
            )
    return outcomes

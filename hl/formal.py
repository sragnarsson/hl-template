"""Zero-dependency formal invariant combinators for Heuristic Learning (HL).

Unifies three formal verification traditions behind `check_invariants(policy_module)`:
  1. BFO / Olog symmetry (`check_bfo_symmetry`): relabel Independent Continuant IDs.
  2. Explicit-state BFS reachability (`check_state_invariants`): shortest counterexamples.
  3. EoP op-counting & equivalence (`TrackedInt`, `check_equivalence_and_ops`).
"""
from __future__ import annotations

import ast
import inspect
import json
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Literal, Self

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
        seen: set[str] = set()
        for s in samples:
            if ic_key in s.obs and (k := _canonical_key(s.obs[ic_key])) not in seen:
                seen.add(k)
                distinct_vals.append(s.obs[ic_key])
        violation: SampleOutcome | None = None
        for s in samples:
            if ic_key not in s.obs:
                continue
            orig_val = s.obs[ic_key]
            orig_pred = _primary_decision(policy_module.decide(dict(s.obs), {}))
            cands = [v for v in distinct_vals if v != orig_val][:1]
            if isinstance(orig_val, str):
                cands.append(f"{unseen_prefix}_{ic_key}")
            elif isinstance(orig_val, bool):
                cands.append(not orig_val)
            elif isinstance(orig_val, int):
                cands.append(orig_val + 100_003)
            for new_val in cands:
                swapped_obs = {**s.obs, ic_key: new_val}
                swapped_pred = _primary_decision(policy_module.decide(swapped_obs, {}))
                if swapped_pred != orig_pred:
                    summary = {"sample_id": s.sample_id, "ic_key": ic_key, "orig": orig_val, "swapped": new_val, "orig_pred": orig_pred, "swapped_pred": swapped_pred}
                    diag = {"witness_sample": s.sample_id, "orig_pred": orig_pred, "swapped_pred": swapped_pred}
                    violation = SampleOutcome(f"inv:bfo:{ic_key}", False, 0.0, swapped_pred, "ic_invariant", diag, 0.0, "bfo_ic_leakage", summary)
                    break
            if violation is not None:
                break
        outcomes.append(
            violation or SampleOutcome(f"inv:bfo:{ic_key}", True, 1.0, "invariant_holds", "invariant_holds", {"checked_samples": len(samples)}, 0.0, None, {"ic_key": ic_key})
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
        if (key := _canonical_key(init_state)) not in visited:
            visited.add(key)
            queue.append((init_state, 0, [{"step": 0, "event": f"init:{idx}", "state": init_state}]))
    while queue and explored < max_states and len(violations) < len(invariants):
        state, depth, trace = queue.popleft()
        explored += 1
        for inv_name, pred in invariants.items():
            if inv_name not in violations and not pred(state):
                violations[inv_name] = SampleOutcome(
                    f"inv:state:{inv_name}", False, 0.0, {"violating_state": state, "depth": depth}, "invariant_holds",
                    {"counterexample_trace": trace}, 0.0, f"invariant:{inv_name}", {"invariant": inv_name, "depth": depth},
                )
        if depth >= max_depth or len(violations) == len(invariants):
            continue
        for event_label, next_state in step_fn(state, policy_module):
            if (next_key := _canonical_key(next_state)) not in visited:
                visited.add(next_key)
                queue.append((next_state, depth + 1, [*trace, {"step": depth + 1, "event": event_label, "state": next_state}]))
    return [
        violations.get(name) or SampleOutcome(
            f"inv:state:{name}", True, 1.0, "invariant_holds", "invariant_holds",
            {"states_explored": explored, "max_depth": max_depth}, 0.0, None, {"invariant": name},
        )
        for name in invariants
    ]

class BranchDisallowedError(ValueError):
    """Raised when a branch-free EoP policy performs data-dependent comparisons."""

class TrackedInt(int):
    """Integer proxy counting primitive arithmetic/bitwise ops for EoP complexity contracts."""

    _counter: list[int]
    _ban_comparisons: bool

    def __new__(cls, value: int, counter: list[int] | None = None, *, ban_comparisons: bool = False) -> Self:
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

    def __abs__(self) -> TrackedInt:
        if self._ban_comparisons:
            raise BranchDisallowedError("Forbidden abs() in branch-free kernel")
        return self._op(int.__abs__(self))

def _bind_tracked_ops() -> None:
    bin_ops = (
        "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
        "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__and__", "__rand__",
        "__or__", "__ror__", "__xor__", "__rxor__", "__lshift__", "__rlshift__", "__rshift__", "__rrshift__",
    )
    for name in bin_ops:
        fn = getattr(int, name)
        setattr(TrackedInt, name, lambda self, other, _f=fn: self._op(_f(self, other)))
    for name in ("__invert__", "__neg__", "__pos__"):
        fn = getattr(int, name)
        setattr(TrackedInt, name, lambda self, _f=fn: self._op(_f(self)))
    for sym, name in (("<", "__lt__"), ("<=", "__le__"), (">", "__gt__"), (">=", "__ge__")):
        fn = getattr(int, name)
        setattr(TrackedInt, name, lambda self, other, _s=sym, _f=fn: self._cmp(_s, _f(self, other)))

_bind_tracked_ops()

def wrap_tracked_ints(obj: Any, counter: list[int], *, ban_comparisons: bool = False) -> Any:
    """Recursively wrap int leaves (excluding bool) in TrackedInt sharing `counter`."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return TrackedInt(obj, counter, ban_comparisons=ban_comparisons)
    if isinstance(obj, (list, tuple)):
        wrapped = [wrap_tracked_ints(x, counter, ban_comparisons=ban_comparisons) for x in obj]
        return tuple(wrapped) if isinstance(obj, tuple) else wrapped
    if isinstance(obj, dict):
        return {k: wrap_tracked_ints(v, counter, ban_comparisons=ban_comparisons) for k, v in obj.items()}
    return obj

def _find_forbidden_branch_node(source: str) -> str | None:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, _BRANCH_NODES):
            return f"{type(node).__name__} at line {getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _BRANCH_CALLS:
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
    max_ops_seen, cmp_err, cmp_in = 0, None, None
    for idx, inp in enumerate(test_inputs):
        expected = reference_fn(inp)
        counter = [0]
        try:
            actual = _primary_decision(policy_module.decide(wrap_tracked_ints(inp, counter, ban_comparisons=ban_branches), {}))
        except BranchDisallowedError as exc:
            cmp_err, cmp_in = str(exc), inp
            break
        actual_val = int(actual) if isinstance(actual, TrackedInt) else actual
        max_ops_seen = max(max_ops_seen, counter[0])
        if actual_val != expected and equiv_fail is None:
            ph = hex(actual_val) if isinstance(actual_val, int) else repr(actual_val)
            eh = hex(expected) if isinstance(expected, int) else repr(expected)
            equiv_fail = SampleOutcome("inv:equiv", False, 0.0, {"val": actual_val, "hex": ph}, {"val": expected, "hex": eh}, {"index": idx, "input": inp}, 0.0, "equiv_mismatch", {"index": idx, "pred": ph, "target": eh})
    if equiv_fail is not None:
        outcomes.append(equiv_fail)
    elif cmp_err is not None:
        outcomes.append(SampleOutcome("inv:equiv", False, 0.0, cmp_err, "exact_branch_free_match", {"input": cmp_in}, 0.0, "eop_branch_forbidden", {"reason": cmp_err}))
    else:
        outcomes.append(SampleOutcome("inv:equiv", True, 1.0, "exact_match", "exact_match", {"checked_inputs": len(test_inputs)}, 0.0, None, {"checked_inputs": len(test_inputs)}))
    if max_ops is not None or ban_branches:
        reasons = ([f"forbidden_branch:{branch_violation}"] if branch_violation else []) + ([cmp_err] if cmp_err else []) + ([f"ops={max_ops_seen}>{max_ops}"] if max_ops is not None and max_ops_seen > max_ops else [])
        target = {"max_ops": f"<={max_ops}" if max_ops is not None else "unbounded", "branch_free": ban_branches}
        if reasons:
            outcomes.append(SampleOutcome("inv:eop_contract", False, 0.0, {"max_ops": max_ops_seen, "violations": reasons}, target, {"violations": reasons, "max_ops": max_ops_seen}, 0.0, "eop_contract_violation", {"max_ops": max_ops_seen, "reason": reasons[0]}))
        else:
            outcomes.append(SampleOutcome("inv:eop_contract", True, 1.0, {"max_ops": max_ops_seen}, target, {"max_ops": max_ops_seen}, 0.0, None, {"max_ops": max_ops_seen}))
    return outcomes


class Mat2:
    """Non-commutative 2x2 integer matrix monoid with op counting for EoP concept tests."""

    __slots__ = ("_c", "m")

    def __init__(self, a: int, b: int, c: int, d: int, counter: list[int] | None = None) -> None:
        self.m = (a, b, c, d)
        self._c = counter if counter is not None else [0]

    @classmethod
    def identity(cls, counter: list[int] | None = None) -> Mat2:
        return cls(1, 0, 0, 1, counter)

    def __mul__(self, other: object) -> Mat2:
        if not isinstance(other, Mat2):
            return NotImplemented
        self._c[0] += 1
        a, b, c, d = self.m
        e, f, g, h = other.m
        return Mat2(a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h, self._c)

    __matmul__ = __mul__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mat2) and self.m == other.m

    def __repr__(self) -> str:
        return f"Mat2{self.m}"


class OrderedPair:
    """StrictWeakOrdering witness: orders by `key` only; `full_eq` checks `(key, tag)`."""

    __slots__ = ("_c", "key", "tag")

    def __init__(self, key: int, tag: str, counter: list[int] | None = None) -> None:
        self.key = key
        self.tag = tag
        self._c = counter if counter is not None else [0]

    def full_eq(self, other: OrderedPair) -> bool:
        return isinstance(other, OrderedPair) and self.key == other.key and self.tag == other.tag

    def _cmp(self, fn: Callable[[int, int], bool], other: object) -> bool:
        if not isinstance(other, OrderedPair):
            return NotImplemented
        self._c[0] += 1
        return fn(self.key, other.key)

    def __lt__(self, other: object) -> bool:
        return self._cmp(int.__lt__, other)

    def __le__(self, other: object) -> bool:
        return self._cmp(int.__le__, other)

    def __gt__(self, other: object) -> bool:
        return self._cmp(int.__gt__, other)

    def __ge__(self, other: object) -> bool:
        return self._cmp(int.__ge__, other)

    def __eq__(self, other: object) -> bool:
        return self._cmp(int.__eq__, other)

    def __repr__(self) -> str:
        return f"OrderedPair({self.key!r}, {self.tag!r})"


def check_eop_concept(
    policy_module: ModuleType,
    concept_cases: Sequence[tuple[str, dict[str, Any], Any, list[int], int | None]],
) -> list[SampleOutcome]:
    """Test a generic policy across non-`int` algebraic models (`Mat2`, `OrderedPair`, ...)."""
    outcomes: list[SampleOutcome] = []
    for case_id, obs, expected, counter_ref, max_ops in concept_cases:
        counter_ref[0] = 0
        try:
            pred = _primary_decision(policy_module.decide(dict(obs), {}))
        except (TypeError, AttributeError, ValueError) as exc:
            outcomes.append(SampleOutcome(f"inv:eop:{case_id}", False, 0.0, str(exc), repr(expected), {"error": repr(exc)}, 0.0, "eop_concept_violation", {"case": case_id}))
            continue
        ok = pred.full_eq(expected) if isinstance(expected, OrderedPair) and isinstance(pred, OrderedPair) else pred == expected
        if not ok:
            outcomes.append(SampleOutcome(f"inv:eop:{case_id}", False, 0.0, repr(pred), repr(expected), {"ops": counter_ref[0]}, 0.0, "eop_concept_violation", {"case": case_id, "ops": counter_ref[0]}))
        elif max_ops is not None and counter_ref[0] > max_ops:
            outcomes.append(SampleOutcome(f"inv:eop:{case_id}", False, 0.0, counter_ref[0], f"<={max_ops}", {"ops": counter_ref[0], "cap": max_ops}, 0.0, "eop_op_bound", {"case": case_id, "ops": counter_ref[0]}))
        else:
            outcomes.append(SampleOutcome(f"inv:eop:{case_id}", True, 1.0, "concept_ok", "concept_ok", {"ops": counter_ref[0]}, 0.0, None, {"case": case_id, "ops": counter_ref[0]}))
    return outcomes


BFOSort = Literal["IC", "Quality", "Role", "Process", "GDC"]


@dataclass(frozen=True)
class OlogSchema:
    """BFO-stratified Olog typing observations + commuting path equations."""

    fields: Mapping[str, tuple[BFOSort, type | tuple[type, ...]]]
    path_equations: Mapping[str, Callable[[dict[str, Any], Any], bool]] = field(default_factory=dict)


@dataclass(frozen=True)
class PolyMode:
    """Single position/mode in a Polynomial Functor (`Poly`) stateful policy interface."""

    allowed_actions: frozenset[Any]
    next_modes: frozenset[str]
    required_obs_keys: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PolySpec:
    """Mode-dependent `Poly` interface contract (`S y^S -> sum_m y^Obs_m`)."""

    initial_mode: str
    modes: Mapping[str, PolyMode]
    mode_key: str = "mode"


def check_olog_and_poly(
    policy_module: ModuleType,
    samples: Sequence[Sample],
    *,
    olog: OlogSchema | None = None,
    poly: PolySpec | None = None,
    episodes: Sequence[Sequence[dict[str, Any]]] = (),
) -> list[SampleOutcome]:
    """Verify typed BFO-Olog sorts/path laws and stateful `Poly` mode-transition contracts."""
    outcomes: list[SampleOutcome] = []
    if olog is not None:
        olog_err: str | None = None
        for s in samples:
            for k, (_sort, expected_t) in olog.fields.items():
                if k not in s.obs or not isinstance(s.obs[k], expected_t):
                    olog_err = f"{s.sample_id}: field '{k}' missing or wrong type"
                    break
            if olog_err:
                break
            pred = _primary_decision(policy_module.decide(dict(s.obs), {}))
            for eq_name, eq_fn in olog.path_equations.items():
                if not eq_fn(s.obs, pred):
                    olog_err = f"{s.sample_id}: path equation '{eq_name}' failed for pred={pred!r}"
                    break
            if olog_err:
                break
        if olog_err:
            outcomes.append(SampleOutcome("inv:olog:schema", False, 0.0, olog_err, "olog_valid", {"detail": olog_err}, 0.0, "olog_violation", {"reason": olog_err}))
        else:
            outcomes.append(SampleOutcome("inv:olog:schema", True, 1.0, "olog_valid", "olog_valid", {"samples": len(samples)}, 0.0, None, {"samples": len(samples)}))
        ic_keys = tuple(k for k, (sort, _t) in olog.fields.items() if sort == "IC")
        if ic_keys:
            outcomes.extend(check_bfo_symmetry(policy_module, samples, ic_keys=ic_keys))

    if poly is not None:
        poly_err: str | None = None
        for ep_idx, ep in enumerate(episodes):
            state: dict[str, Any] = {poly.mode_key: poly.initial_mode}
            prev_mode = poly.initial_mode
            for step_idx, obs in enumerate(ep):
                spec = poly.modes.get(prev_mode)
                if spec is None:
                    poly_err = f"ep{ep_idx}@{step_idx}: unknown mode '{prev_mode}'"
                    break
                missing = spec.required_obs_keys - set(obs.keys())
                if missing:
                    poly_err = f"ep{ep_idx}@{step_idx}: mode '{prev_mode}' missing obs {sorted(missing)}"
                    break
                pred = _primary_decision(policy_module.decide(dict(obs), state))
                if pred not in spec.allowed_actions:
                    poly_err = f"ep{ep_idx}@{step_idx}: action {pred!r} illegal in mode '{prev_mode}'"
                    break
                nxt_mode = state.get(poly.mode_key, prev_mode)
                if nxt_mode not in spec.next_modes:
                    poly_err = f"ep{ep_idx}@{step_idx}: illegal transition '{prev_mode}' -> '{nxt_mode}'"
                    break
                prev_mode = str(nxt_mode)
            if poly_err:
                break
        if poly_err:
            outcomes.append(SampleOutcome("inv:poly:modes", False, 0.0, poly_err, "poly_valid", {"detail": poly_err}, 0.0, "poly_mode_violation", {"reason": poly_err}))
        else:
            outcomes.append(SampleOutcome("inv:poly:modes", True, 1.0, "poly_valid", "poly_valid", {"episodes": len(episodes)}, 0.0, None, {"episodes": len(episodes)}))
    return outcomes


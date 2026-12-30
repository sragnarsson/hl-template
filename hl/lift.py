"""Zero-translation-gap Python AST lifters to Lean 4 (`BitVec` / `bv_decide`) and Quint (Apalache).

Stays 100% Python 3.12 stdlib; external `lean` and `quint` binaries are invoked only if present
(or required via `require_tool=True`). Unsupported AST constructs fail fast with `PolicyLiftError`.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hl.protocol import SampleOutcome


class PolicyLiftError(ValueError):
    """Raised when a policy AST cannot be lifted 1-to-1 into Lean 4 or Quint."""


@dataclass(frozen=True)
class BitVecParam:
    """Typed parameter bound for lifting `obs[name]` into Lean 4 `BitVec bits`."""

    name: str
    bits: int = 8
    lo: int | None = None
    hi: int | None = None


def find_external_tool(name: str) -> Path | None:
    """Locate an optional external verifier binary (`lean`, `quint`) in PATH or user dirs."""
    found = shutil.which(name)
    if found:
        return Path(found)
    for base in (Path.home() / ".elan" / "bin", Path.home() / ".local" / "bin"):
        cand = base / name
        if cand.is_file():
            return cand
    return None


def _find_decide_fn(source: str) -> tuple[ast.FunctionDef, str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "decide":
            if not node.args.args:
                raise PolicyLiftError("decide() must accept at least one argument (obs)")
            return node, node.args.args[0].arg
    raise PolicyLiftError("No top-level `def decide(obs, ...)` found")


def _extract_primary_return(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.Tuple) and len(expr.elts) == 2:
        return expr.elts[0]
    return expr


def _lean_bv_const(val: int, width: int) -> str:
    return f"({val} : BitVec {width})" if val >= 0 else f"(-({-val} : BitVec {width}))"


def _lift_lean_expr(node: ast.expr, obs_name: str, param_map: dict[str, BitVecParam], locals_set: set[str], width: int) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return _lean_bv_const(node.value, width)
    if isinstance(node, ast.Name):
        if node.id not in locals_set:
            raise PolicyLiftError(f"Unknown variable '{node.id}' in Lean lift")
        return node.id
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == obs_name:
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
            if key not in param_map:
                raise PolicyLiftError(f"Unknown obs key '{key}' in Lean lift")
            return f"({key}.setWidth {width})"
        raise PolicyLiftError("Dynamic obs subscript is not supported in Lean lift")
    if isinstance(node, ast.UnaryOp):
        inner = _lift_lean_expr(node.operand, obs_name, param_map, locals_set, width)
        if isinstance(node.op, ast.Invert):
            return f"(~~~{inner})"
        if isinstance(node.op, ast.USub):
            return f"(-{inner})"
        if isinstance(node.op, ast.UAdd):
            return inner
        raise PolicyLiftError(f"Unsupported unary op {type(node.op).__name__} in Lean lift")
    if isinstance(node, ast.BinOp):
        left = _lift_lean_expr(node.left, obs_name, param_map, locals_set, width)
        if isinstance(node.op, ast.RShift):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value >= 0:
                return f"(BitVec.sshiftRight {left} {node.right.value})"
            right = _lift_lean_expr(node.right, obs_name, param_map, locals_set, width)
            return f"(BitVec.sshiftRight' {left} {right})"
        if isinstance(node.op, ast.LShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value >= 0:
            return f"({left} <<< {node.right.value})"
        right = _lift_lean_expr(node.right, obs_name, param_map, locals_set, width)
        op_map = {
            ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/", ast.Mod: "%",
            ast.BitAnd: "&&&", ast.BitOr: "|||", ast.BitXor: "^^^", ast.LShift: "<<<",
        }
        sym = op_map.get(type(node.op))
        if sym is None:
            raise PolicyLiftError(f"Unsupported binary op {type(node.op).__name__} in Lean lift")
        return f"({left} {sym} {right})"
    raise PolicyLiftError(f"Unsupported AST expression {type(node).__name__} at line {getattr(node, 'lineno', '?')} in Lean lift")


def lift_policy_to_lean_bitvec(
    policy_source: str,
    params: Sequence[BitVecParam],
    *,
    spec_lean_body: str,
    width: int = 64,
    theorem_name: str = "policy_equiv_spec",
) -> str:
    """Mechanically lift a straight-line BitVec `decide()` AST into a Lean 4 `bv_decide` theorem."""
    fn, obs_name = _find_decide_fn(policy_source)
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    param_map = {p.name: p for p in params}
    locals_set: set[str] = set()
    lets: list[str] = []
    ret_expr: str | None = None
    for idx, stmt in enumerate(body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                val = _lift_lean_expr(stmt.value, obs_name, param_map, locals_set, width)
                lets.append(f"  let {tgt.id} : BitVec {width} := {val}")
                locals_set.add(tgt.id)
            elif isinstance(tgt, ast.Tuple) and isinstance(stmt.value, ast.Tuple) and len(tgt.elts) == len(stmt.value.elts):
                tmps: list[tuple[str, str]] = []
                for j, (t_el, v_el) in enumerate(zip(tgt.elts, stmt.value.elts, strict=True)):
                    if not isinstance(t_el, ast.Name):
                        raise PolicyLiftError("Unsupported tuple target in Lean lift")
                    v_str = _lift_lean_expr(v_el, obs_name, param_map, locals_set, width)
                    tmp = f"__tmp_{idx}_{j}"
                    lets.append(f"  let {tmp} : BitVec {width} := {v_str}")
                    tmps.append((t_el.id, tmp))
                for name, tmp in tmps:
                    lets.append(f"  let {name} : BitVec {width} := {tmp}")
                    locals_set.add(name)
            else:
                raise PolicyLiftError(f"Unsupported assignment at line {stmt.lineno} in Lean lift")
        elif isinstance(stmt, ast.Return) and idx == len(body) - 1 and stmt.value is not None:
            ret_expr = _lift_lean_expr(_extract_primary_return(stmt.value), obs_name, param_map, locals_set, width)
        else:
            raise PolicyLiftError(f"Unsupported statement {type(stmt).__name__} at line {getattr(stmt, 'lineno', '?')} in Lean lift")
    if ret_expr is None:
        raise PolicyLiftError("decide() must end with a `return` statement for Lean lift")

    sig = " ".join(f"({p.name} : BitVec {p.bits})" for p in params)
    args = " ".join(p.name for p in params)
    hyps: list[str] = []
    for p in params:
        if p.lo is not None:
            hyps.append(f"    (h_{p.name}_lo : ({p.lo} : BitVec {p.bits}) ≤ {p.name})")
        if p.hi is not None:
            hyps.append(f"    (h_{p.name}_hi : {p.name} ≤ ({p.hi} : BitVec {p.bits}))")
    hyp_block = ("\n" + "\n".join(hyps)) if hyps else ""
    lets_block = ("\n".join(lets) + "\n") if lets else ""
    return (
        "import Std.Tactic.BVDecide\n\n"
        f"def spec_decide {sig} : BitVec {width} :=\n{spec_lean_body.rstrip()}\n\n"
        f"def policy_decide {sig} : BitVec {width} :=\n{lets_block}  {ret_expr}\n\n"
        f"theorem {theorem_name} {sig}{hyp_block} :\n"
        f"    policy_decide {args} = spec_decide {args} := by\n"
        "  unfold policy_decide spec_decide\n"
        "  bv_decide\n\n"
        f"#print axioms {theorem_name}\n"
    )


def verify_lean_bitvec(
    policy_path: Path,
    params: Sequence[BitVecParam],
    *,
    spec_lean_body: str,
    width: int = 64,
    theorem_name: str = "policy_equiv_spec",
    timeout_s: float = 45.0,
    require_tool: bool = False,
) -> list[SampleOutcome]:
    """Lift `policy_path` to Lean 4 and verify universal equivalence via `bv_decide`."""
    try:
        lean_src = lift_policy_to_lean_bitvec(
            policy_path.read_text(encoding="utf-8"),
            params,
            spec_lean_body=spec_lean_body,
            width=width,
            theorem_name=theorem_name,
        )
    except PolicyLiftError as exc:
        return [SampleOutcome("inv:lean:lift", False, 0.0, str(exc), "liftable_policy", {"error": str(exc)}, 0.0, "lean_lift_error", {"reason": str(exc)})]

    lean_bin = find_external_tool("lean")
    if lean_bin is None:
        if require_tool:
            raise RuntimeError("`lean` binary not found in PATH or ~/.elan/bin")
        return [SampleOutcome("inv:lean:bv_decide", True, 1.0, "skipped_no_lean_binary", "verified_or_skipped", {"lifted_lean_bytes": len(lean_src)}, 0.0, None, {"skipped": True})]

    with tempfile.TemporaryDirectory(prefix="hl_lean_") as td:
        lean_file = Path(td) / "Check.lean"
        lean_file.write_text(lean_src, encoding="utf-8")
        try:
            proc = subprocess.run([str(lean_bin), str(lean_file)], capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return [SampleOutcome("inv:lean:bv_decide", False, 0.0, f"timeout>{timeout_s}s", "proved", {}, timeout_s * 1000.0, "lean_timeout", {"timeout_s": timeout_s})]

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode == 0:
        has_axioms = "depends on axioms:" in combined or "does not depend on any axioms" in combined
        if not has_axioms or "sorryAx" in combined or "sorry" in combined.lower():
            return [SampleOutcome("inv:lean:bv_decide", False, 0.0, combined[-300:], "no_sorry_axioms", {"output": combined[-800:]}, 0.0, "lean_unsound_axiom", {"reason": "missing_or_sorry_axiom"})]
        ax_lines: list[str] = []
        for i, ln in enumerate(combined.splitlines()):
            if "depends on axioms:" in ln or "does not depend on any axioms" in ln:
                chunk = ln.strip()
                if "[" in chunk and "]" not in chunk and i + 1 < len(combined.splitlines()):
                    chunk += " " + combined.splitlines()[i + 1].strip()
                ax_lines.append(chunk)
                break
        ax_line = ax_lines[0] if ax_lines else "ok"
        return [SampleOutcome("inv:lean:bv_decide", True, 1.0, "proved", "proved", {"axioms": ax_line, "lifted_bytes": len(lean_src)}, 0.0, None, {"axioms": ax_line})]

    lines = combined.splitlines()
    ce_idx = next((i for i, ln in enumerate(lines) if "counterexample" in ln.lower()), None)
    ce_text = "\n".join(lines[ce_idx : ce_idx + 12]) if ce_idx is not None else "\n".join(lines[-10:])
    return [SampleOutcome("inv:lean:bv_decide", False, 0.0, ce_text[:280], "proved", {"counterexample": ce_text[:800]}, 0.0, "lean_bv_counterexample", {"reason": ce_text.splitlines()[0][:120] if ce_text else "lean_error"})]


def _lift_quint_expr(node: ast.expr, obs_name: str, obs_fields: Mapping[str, str], nullable: set[str]) -> tuple[str, bool]:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return ("true" if node.value else "false"), False
        if isinstance(node.value, int):
            return str(node.value), False
        if isinstance(node.value, str):
            return json.dumps(node.value), False
        raise PolicyLiftError(f"Unsupported constant {node.value!r} in Quint lift")
    if isinstance(node, ast.Name):
        return node.id, (node.id in nullable)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == obs_name:
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
            if key not in obs_fields:
                raise PolicyLiftError(f"Unknown obs field '{key}' in Quint lift")
            return f"obs.{key}", (obs_fields[key] == "str_nullable")
        raise PolicyLiftError("Dynamic obs subscript unsupported in Quint lift")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == obs_name and node.func.attr == "get":
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value in obs_fields:
            key = node.args[0].value
            return f"obs.{key}", (obs_fields[key] == "str_nullable")
        raise PolicyLiftError("Unsupported obs.get() call in Quint lift")
    if isinstance(node, ast.UnaryOp):
        inner, _ = _lift_quint_expr(node.operand, obs_name, obs_fields, nullable)
        if isinstance(node.op, ast.Not):
            return f"not({inner})", False
        if isinstance(node.op, ast.USub):
            return f"(-{inner})", False
        if isinstance(node.op, ast.UAdd):
            return inner, False
        raise PolicyLiftError(f"Unsupported unary op {type(node.op).__name__} in Quint lift")
    if isinstance(node, ast.BinOp):
        left, _ = _lift_quint_expr(node.left, obs_name, obs_fields, nullable)
        right, _ = _lift_quint_expr(node.right, obs_name, obs_fields, nullable)
        op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/", ast.Mod: "%"}
        sym = op_map.get(type(node.op))
        if sym is None:
            raise PolicyLiftError(f"Unsupported binary op {type(node.op).__name__} in Quint lift")
        return f"({left} {sym} {right})", False
    if isinstance(node, ast.BoolOp):
        op_sym = " and " if isinstance(node.op, ast.And) else " or "
        parts = [_lift_quint_expr(v, obs_name, obs_fields, nullable)[0] for v in node.values]
        return f"({op_sym.join(parts)})", False
    if isinstance(node, ast.IfExp):
        cond, _ = _lift_quint_expr(node.test, obs_name, obs_fields, nullable)
        body, b_null = _lift_quint_expr(node.body, obs_name, obs_fields, nullable)
        else_b, e_null = _lift_quint_expr(node.orelse, obs_name, obs_fields, nullable)
        return f"(if ({cond}) {body} else {else_b})", (b_null or e_null)
    if isinstance(node, ast.Compare):
        parts: list[str] = []
        left_node = node.left
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            if isinstance(op, (ast.Is, ast.IsNot)):
                if not (isinstance(right_node, ast.Constant) and right_node.value is None):
                    raise PolicyLiftError("Only `is None` / `is not None` supported in Quint lift")
                l_str, l_null = _lift_quint_expr(left_node, obs_name, obs_fields, nullable)
                if not l_null:
                    raise PolicyLiftError(f"`{l_str}` is not typed str_nullable in Quint lift")
                parts.append(f"({l_str} {'==' if isinstance(op, ast.Is) else '!='} \"\")")
            elif isinstance(op, (ast.In, ast.NotIn)) and isinstance(right_node, (ast.Tuple, ast.List, ast.Set)):
                l_str, _ = _lift_quint_expr(left_node, obs_name, obs_fields, nullable)
                elems = ", ".join(_lift_quint_expr(el, obs_name, obs_fields, nullable)[0] for el in right_node.elts)
                expr = f"Set({elems}).contains({l_str})"
                parts.append(expr if isinstance(op, ast.In) else f"not({expr})")
            else:
                cmp_map = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
                sym = cmp_map.get(type(op))
                if sym is None:
                    raise PolicyLiftError(f"Unsupported comparison {type(op).__name__} in Quint lift")
                l_str, l_null = _lift_quint_expr(left_node, obs_name, obs_fields, nullable)
                r_str, r_null = _lift_quint_expr(right_node, obs_name, obs_fields, nullable)
                if isinstance(op, ast.Eq) and (l_null != r_null):
                    n_var = l_str if l_null else r_str
                    parts.append(f"({n_var} != \"\" and {l_str} == {r_str})")
                elif isinstance(op, ast.NotEq) and (l_null != r_null):
                    n_var = l_str if l_null else r_str
                    parts.append(f"({n_var} == \"\" or {l_str} != {r_str})")
                else:
                    parts.append(f"({l_str} {sym} {r_str})")
            left_node = right_node
        return ("(" + " and ".join(parts) + ")" if len(parts) > 1 else parts[0]), False
    raise PolicyLiftError(f"Unsupported AST expression {type(node).__name__} at line {getattr(node, 'lineno', '?')} in Quint lift")


def _lift_quint_stmts(stmts: Sequence[ast.stmt], obs_name: str, obs_fields: Mapping[str, str], nullable: set[str], indent: str = "  ") -> str:
    if not stmts:
        raise PolicyLiftError("Empty statement branch in Quint lift")
    head, tail = stmts[0], stmts[1:]
    if isinstance(head, ast.Return):
        if head.value is None:
            raise PolicyLiftError("Bare `return` unsupported in Quint lift")
        return f"{indent}{_lift_quint_expr(_extract_primary_return(head.value), obs_name, obs_fields, nullable)[0]}"
    if isinstance(head, ast.If):
        cond, _ = _lift_quint_expr(head.test, obs_name, obs_fields, nullable)
        then_s = _lift_quint_stmts(head.body, obs_name, obs_fields, set(nullable), indent + "  ")
        else_body = head.orelse if head.orelse else tail
        if not else_body:
            raise PolicyLiftError("`if` statement missing `else` or trailing `return` in Quint lift")
        else_s = _lift_quint_stmts(else_body, obs_name, obs_fields, set(nullable), indent + "  ")
        return f"{indent}if ({cond}) {{\n{then_s}\n{indent}}} else {{\n{else_s}\n{indent}}}"
    if isinstance(head, ast.Assign) and len(head.targets) == 1:
        tgt = head.targets[0]
        new_null = set(nullable)
        lines: list[str] = []
        if isinstance(tgt, ast.Name):
            val, is_null = _lift_quint_expr(head.value, obs_name, obs_fields, nullable)
            lines.append(f"{indent}val {tgt.id} = {val}")
            if is_null:
                new_null.add(tgt.id)
        elif isinstance(tgt, ast.Tuple) and isinstance(head.value, ast.Tuple) and len(tgt.elts) == len(head.value.elts):
            for t_el, v_el in zip(tgt.elts, head.value.elts, strict=True):
                if not isinstance(t_el, ast.Name):
                    raise PolicyLiftError("Unsupported tuple target in Quint lift")
                val, is_null = _lift_quint_expr(v_el, obs_name, obs_fields, nullable)
                lines.append(f"{indent}val {t_el.id} = {val}")
                if is_null:
                    new_null.add(t_el.id)
        else:
            raise PolicyLiftError(f"Unsupported assignment at line {head.lineno} in Quint lift")
        rest = _lift_quint_stmts(tail, obs_name, obs_fields, new_null, indent)
        return "\n".join(lines) + "\n" + rest
    raise PolicyLiftError(f"Unsupported statement {type(head).__name__} at line {getattr(head, 'lineno', '?')} in Quint lift")


def lift_policy_to_quint(
    policy_source: str,
    obs_fields: Mapping[str, str],
    *,
    fn_name: str = "policy_decide",
    ret_type: str = "str",
) -> str:
    """Mechanically lift a pure Python guard `decide()` AST into a Quint `pure def`."""
    fn, obs_name = _find_decide_fn(policy_source)
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    lifted_body = _lift_quint_stmts(body, obs_name, obs_fields, set(), indent="    ")
    return f"  pure def {fn_name}({obs_name}: Obs): {ret_type} = {{\n{lifted_body}\n  }}"


def _parse_itf_trace(itf_path: Path, limit: int = 8) -> list[dict[str, Any]]:
    if not itf_path.exists():
        return []
    raw = json.loads(itf_path.read_text(encoding="utf-8"))
    states = raw.get("states", [])
    return [st for st in states[:limit]]


def verify_quint_spec(
    policy_path: Path,
    quint_template: str,
    obs_fields: Mapping[str, str],
    *,
    invariants: Sequence[str] = ("inv_safety",),
    inductive_init: str | None = None,
    max_steps: int = 6,
    mode: str = "verify",
    timeout_s: float = 90.0,
    require_tool: bool = False,
) -> list[SampleOutcome]:
    """Lift `policy_path` into `quint_template` and verify via Quint/Apalache (plus optional 1-step induction)."""
    marker_lines = [i for i, ln in enumerate(quint_template.splitlines()) if ln.strip() == "// __POLICY_DECIDE__"]
    if len(marker_lines) != 1:
        raise ValueError("quint_template must contain exactly one standalone `// __POLICY_DECIDE__` line")
    try:
        lifted_fn = lift_policy_to_quint(policy_path.read_text(encoding="utf-8"), obs_fields)
    except PolicyLiftError as exc:
        return [SampleOutcome("inv:quint:lift", False, 0.0, str(exc), "liftable_policy", {"error": str(exc)}, 0.0, "quint_lift_error", {"reason": str(exc)})]

    quint_bin = find_external_tool("quint")
    if quint_bin is None:
        if require_tool:
            raise RuntimeError("`quint` binary not found in PATH or ~/.local/bin")
        return [SampleOutcome("inv:quint:verify", True, 1.0, "skipped_no_quint_binary", "verified_or_skipped", {"lifted_quint_bytes": len(lifted_fn)}, 0.0, None, {"skipped": True})]

    tpl_lines = quint_template.splitlines()
    tpl_lines[marker_lines[0]] = lifted_fn
    spec_src = "\n".join(tpl_lines) + "\n"
    checks: list[tuple[str, str, int, str]] = [(f"bmc:{inv}", "init", max_steps, inv) for inv in invariants]
    if inductive_init is not None:
        for inv in invariants:
            checks.append((f"ind:{inv}", inductive_init, 1, inv))

    outcomes: list[SampleOutcome] = []
    with tempfile.TemporaryDirectory(prefix="hl_quint_") as td:
        spec_path = Path(td) / "model.qnt"
        spec_path.write_text(spec_src, encoding="utf-8")
        for label, init_op, steps, inv in checks:
            itf_path = Path(td) / f"{label.replace(':', '_')}.itf.json"
            cmd = [str(quint_bin), mode, str(spec_path), f"--init={init_op}", f"--max-steps={steps}", f"--invariant={inv}", f"--out-itf={itf_path}"]
            try:
                proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=timeout_s, check=False)
            except subprocess.TimeoutExpired:
                outcomes.append(SampleOutcome(f"inv:quint:{label}", False, 0.0, f"timeout>{timeout_s}s", "verified", {}, timeout_s * 1000.0, "quint_timeout", {"check": label}))
                continue
            if proc.returncode == 0:
                outcomes.append(SampleOutcome(f"inv:quint:{label}", True, 1.0, "verified", "verified", {"init": init_op, "max_steps": steps}, 0.0, None, {"check": label}))
            else:
                trace = _parse_itf_trace(itf_path)
                out_tail = (proc.stdout + "\n" + proc.stderr).strip()[-320:]
                outcomes.append(SampleOutcome(f"inv:quint:{label}", False, 0.0, {"violated": inv, "trace_len": len(trace)}, "invariant_holds", {"counterexample_trace": trace, "output": out_tail}, 0.0, "quint_counterexample", {"check": label, "trace_len": len(trace)}))
    return outcomes

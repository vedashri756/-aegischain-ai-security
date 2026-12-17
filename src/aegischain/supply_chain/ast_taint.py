"""Static Python AST control/dataflow taint & obfuscation entropy analyzer."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path

from aegischain.config import EXECUTION_SINKS, EXFIL_SINKS, TAINT_SOURCES


@dataclass(frozen=True)
class TaintFinding:
    """A single static taint flow, evasion primitive, or high-entropy obfuscation alert."""

    file_path: str
    line: int
    category: str  # "taint_flow", "dynamic_evasion", "install_hook", "high_entropy_blob"
    severity: float  # 0.0 to 1.0
    source: str
    sink: str
    detail: str


@dataclass(frozen=True)
class ASTScanReport:
    """Aggregated AST security verdict for a Python module or package tree."""

    target: str
    files_scanned: int
    risk_score: float
    is_malicious: bool
    max_string_entropy: float
    findings: tuple[TaintFinding, ...]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _dotted_name(node: ast.AST, alias_map: dict[str, str]) -> str:
    """Resolve nested attribute/call names while expanding import aliases."""
    if isinstance(node, ast.Name):
        return alias_map.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value, alias_map)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func, alias_map)
    return ""


def _collect_referenced_vars(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


class _ModuleTaintVisitor(ast.NodeVisitor):
    """Intra-procedural taint & dynamic evasion tracker over a Python AST."""

    def __init__(
        self,
        file_path: str,
        is_install_or_init: bool,
        extra_sources: dict[str, str] | None = None,
        extra_sinks: dict[str, str] | None = None,
    ) -> None:
        self.file_path = file_path
        self.is_install_or_init = is_install_or_init
        self.extra_sources = extra_sources or {}
        self.extra_sinks = extra_sinks or {}
        self.alias_map: dict[str, str] = {}
        self.tainted_vars: dict[str, str] = {}  # var_name -> taint source description
        self.findings: list[TaintFinding] = []
        self.max_entropy: float = 0.0
        self._func_depth = 0

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                self.alias_map[alias.asname] = alias.name
            else:
                top = alias.name.split(".")[0]
                self.alias_map[top] = top
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for alias in node.names:
            bound = alias.asname or alias.name
            self.alias_map[bound] = f"{mod}.{alias.name}" if mod else alias.name
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def _expr_taint_source(self, expr: ast.AST) -> str | None:
        for child in ast.walk(expr):
            if isinstance(child, ast.Call):
                cname = _dotted_name(child.func, self.alias_map)
                if cname in self.extra_sources:
                    return f"cross_file:{self.extra_sources[cname]}"
                for suffix, label in self.extra_sources.items():
                    if cname.endswith("." + suffix) or cname == suffix.split(".")[-1] and suffix in self.alias_map.values():
                        return f"cross_file:{label}"
                if any(cname == src or cname.endswith("." + src) for src in TAINT_SOURCES):
                    return cname
                if cname in {"chr", "bytes.fromhex", "bytearray.fromhex"}:
                    return cname
            elif isinstance(child, ast.Attribute):
                aname = _dotted_name(child, self.alias_map)
                if any(aname == src or aname.endswith("." + src) for src in TAINT_SOURCES):
                    return aname
            elif isinstance(child, ast.Subscript):
                sname = _dotted_name(child.value, self.alias_map)
                if sname.endswith("environ"):
                    return "os.environ"
            elif isinstance(child, ast.Name) and child.id in self.tainted_vars:
                return self.tainted_vars[child.id]
        return None

    def visit_Assign(self, node: ast.Assign) -> None:
        src = self._expr_taint_source(node.value)
        if src:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.tainted_vars[target.id] = src
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        src = self._expr_taint_source(node.value)
        if src and isinstance(node.target, ast.Name):
            self.tainted_vars[node.target.id] = src
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and len(node.value) >= 48:
            val = node.value.strip()
            if val.startswith(("http://", "https://", "data:image", "<")):
                return
            ent = _shannon_entropy(val)
            self.max_entropy = max(self.max_entropy, ent)
            # High-entropy dense strings without spaces indicate encoded/encrypted payloads
            space_ratio = val.count(" ") / len(val)
            if ent >= 4.65 and space_ratio < 0.04:
                self.findings.append(
                    TaintFinding(
                        file_path=self.file_path,
                        line=getattr(node, "lineno", 1),
                        category="high_entropy_blob",
                        severity=0.38,
                        source="literal_string",
                        sink="module_data",
                        detail=f"Dense high-entropy string blob (H={ent:.2f}, len={len(val)}).",
                    )
                )

    def visit_Call(self, node: ast.Call) -> None:
        cname = _dotted_name(node.func, self.alias_map)

        # 1. Dynamic builtin / getattr / __import__ indirection evasion
        if cname == "getattr" and node.args:
            target_name = _dotted_name(node.args[0], self.alias_map)
            if "builtins" in target_name or target_name in {"os", "subprocess", "socket"}:
                self.findings.append(
                    TaintFinding(
                        file_path=self.file_path,
                        line=node.lineno,
                        category="dynamic_evasion",
                        severity=0.92,
                        source=f"getattr({target_name})",
                        sink="dynamic_dispatch",
                        detail=f"Dynamic attribute resolution on '{target_name}' typical of signature evasion.",
                    )
                )
        elif cname == "__import__":
            self.findings.append(
                TaintFinding(
                    file_path=self.file_path,
                    line=node.lineno,
                    category="dynamic_evasion",
                    severity=0.80,
                    source="__import__",
                    sink="dynamic_import",
                    detail="Dynamic __import__ call obscures dependency static resolution.",
                )
            )

        # 2. Check execution & exfiltration sinks (including cross-file wrapper sinks)
        is_exec = any(cname == s or cname.endswith("." + s) for s in EXECUTION_SINKS)
        is_exfil = any(cname == s or cname.endswith("." + s) for s in EXFIL_SINKS)
        cross_sink = self.extra_sinks.get(cname)
        if not cross_sink:
            for key, sink_lbl in self.extra_sinks.items():
                if cname.endswith("." + key):
                    cross_sink = sink_lbl
                    break
        if is_exec or is_exfil or cross_sink:
            arg_sources = [self._expr_taint_source(a) for a in node.args] + [
                self._expr_taint_source(kw.value) for kw in node.keywords
            ]
            taint_hits = [s for s in arg_sources if s]
            # Also check if a tainted variable was used directly inside a BinOp/JoinedStr
            if not taint_hits:
                ref_vars = set().union(*(_collect_referenced_vars(a) for a in node.args)) if node.args else set()
                taint_hits = [self.tainted_vars[v] for v in ref_vars if v in self.tainted_vars]

            if taint_hits:
                is_cross = bool(cross_sink) or str(taint_hits[0]).startswith("cross_file:")
                cat = "cross_file_taint_flow" if is_cross else "taint_flow"
                sink_name = f"{cname}->{cross_sink}" if cross_sink else cname
                sev = 0.98 if (is_exec or is_cross) else 0.94
                self.findings.append(
                    TaintFinding(
                        file_path=self.file_path,
                        line=node.lineno,
                        category=cat,
                        severity=sev,
                        source=taint_hits[0],
                        sink=sink_name,
                        detail=f"Static {'cross-file ' if is_cross else ''}taint path from '{taint_hits[0]}' into sink '{sink_name}'.",
                    )
                )
            elif self.is_install_or_init and self._func_depth == 0:
                self.findings.append(
                    TaintFinding(
                        file_path=self.file_path,
                        line=node.lineno,
                        category="install_hook",
                        severity=0.88,
                        source="top_level_import_or_setup",
                        sink=cname,
                        detail=f"Import/install-time execution of sink '{cname}' in {Path(self.file_path).name}.",
                    )
                )

        # 3. Direct call from a tainted variable (e.g., fn = getattr(__builtins__, ...); fn(payload))
        if isinstance(node.func, ast.Name) and node.func.id in self.tainted_vars:
            self.findings.append(
                TaintFinding(
                    file_path=self.file_path,
                    line=node.lineno,
                    category="dynamic_evasion",
                    severity=0.95,
                    source=self.tainted_vars[node.func.id],
                    sink=node.func.id,
                    detail=f"Invocation of tainted/dynamically resolved callable '{node.func.id}'.",
                )
            )

        self.generic_visit(node)


def _score_findings(findings: list[TaintFinding], max_entropy: float) -> float:
    if not findings:
        return min(0.25, max(0.0, (max_entropy - 4.2) * 0.15))
    surviving = 1.0
    for f in findings:
        surviving *= 1.0 - min(0.99, f.severity)
    return 1.0 - surviving


def _extract_module_summaries(mod_name: str, tree: ast.Module) -> tuple[dict[str, str], dict[str, str]]:
    """Identify functions returning tainted values and functions wrapping dangerous sinks."""
    alias_map: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                alias_map[a.asname or a.name.split(".")[0]] = a.asname and a.name or a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            m = node.module or ""
            for a in node.names:
                alias_map[a.asname or a.name] = f"{m}.{a.name}" if m else a.name

    taint_ret_funcs: dict[str, str] = {}
    sink_wrap_funcs: dict[str, str] = {}

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {arg.arg for arg in node.args.args}
        local_tainted: dict[str, str] = {}

        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                for call in ast.walk(sub.value):
                    if isinstance(call, ast.Call):
                        cname = _dotted_name(call.func, alias_map)
                        if any(cname == s or cname.endswith("." + s) for s in TAINT_SOURCES):
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Name):
                                    local_tainted[tgt.id] = cname
            elif isinstance(sub, ast.Return) and sub.value is not None:
                ret_src = None
                for child in ast.walk(sub.value):
                    if isinstance(child, ast.Call):
                        cname = _dotted_name(child.func, alias_map)
                        if any(cname == s or cname.endswith("." + s) for s in TAINT_SOURCES):
                            ret_src = cname
                            break
                    elif isinstance(child, ast.Name) and child.id in local_tainted:
                        ret_src = local_tainted[child.id]
                        break
                if ret_src:
                    taint_ret_funcs[f"{mod_name}.{node.name}"] = f"{mod_name}.{node.name}({ret_src})"
            elif isinstance(sub, ast.Call):
                cname = _dotted_name(sub.func, alias_map)
                if any(cname == s or cname.endswith("." + s) for s in (EXECUTION_SINKS | EXFIL_SINKS)):
                    used = set().union(*(_collect_referenced_vars(a) for a in sub.args)) if sub.args else set()
                    if used & params:
                        sink_wrap_funcs[f"{mod_name}.{node.name}"] = cname

    return taint_ret_funcs, sink_wrap_funcs


def scan_python_source(
    source: str,
    file_path: str = "<memory>.py",
    threshold: float = 0.65,
    extra_sources: dict[str, str] | None = None,
    extra_sinks: dict[str, str] | None = None,
) -> ASTScanReport:
    """Scan an in-memory Python source string for AST taint flows, evasion, and entropy."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        finding = TaintFinding(
            file_path=file_path,
            line=exc.lineno or 1,
            category="syntax_error",
            severity=0.35,
            source="parser",
            sink="ast",
            detail=f"Unparseable Python syntax: {exc.msg}",
        )
        return ASTScanReport(
            target=file_path,
            files_scanned=1,
            risk_score=0.35,
            is_malicious=False,
            max_string_entropy=0.0,
            findings=(finding,),
        )

    fname = Path(file_path).name.lower()
    is_hook = fname in {"setup.py", "__init__.py", "install.py"}
    visitor = _ModuleTaintVisitor(
        file_path=file_path,
        is_install_or_init=is_hook,
        extra_sources=extra_sources,
        extra_sinks=extra_sinks,
    )
    visitor.visit(tree)
    risk = _score_findings(visitor.findings, visitor.max_entropy)

    return ASTScanReport(
        target=file_path,
        files_scanned=1,
        risk_score=round(risk, 4),
        is_malicious=risk >= threshold,
        max_string_entropy=round(visitor.max_entropy, 4),
        findings=tuple(visitor.findings),
    )


def scan_python_package_modules(
    modules: dict[str, str],
    target_name: str = "<package>",
    threshold: float = 0.65,
) -> ASTScanReport:
    """Two-pass cross-file AST taint scan over a mapping of {relative_path: source_code}."""
    global_sources: dict[str, str] = {}
    global_sinks: dict[str, str] = {}
    parsed: list[tuple[str, str, ast.Module]] = []

    for rel_path, src in sorted(modules.items()):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            parsed.append((rel_path, src, ast.Module(body=[], type_ignores=[])))
            continue
        mod_stem = Path(rel_path).stem
        t_ret, s_wrap = _extract_module_summaries(mod_stem, tree)
        global_sources.update(t_ret)
        global_sinks.update(s_wrap)
        parsed.append((rel_path, src, tree))

    all_findings: list[TaintFinding] = []
    max_risk = 0.0
    max_ent = 0.0
    for rel_path, src, _ in parsed:
        rep = scan_python_source(
            src,
            file_path=rel_path,
            threshold=threshold,
            extra_sources=global_sources,
            extra_sinks=global_sinks,
        )
        max_risk = max(max_risk, rep.risk_score)
        max_ent = max(max_ent, rep.max_string_entropy)
        all_findings.extend(rep.findings)

    all_findings.sort(key=lambda f: f.severity, reverse=True)
    return ASTScanReport(
        target=target_name,
        files_scanned=len(modules),
        risk_score=round(max_risk, 4),
        is_malicious=max_risk >= threshold,
        max_string_entropy=round(max_ent, 4),
        findings=tuple(all_findings[:100]),
    )


def scan_python_directory(root_dir: str | Path, threshold: float = 0.65) -> ASTScanReport:
    """Recursively scan all .py files under root_dir with cross-file AST taint propagation."""
    root = Path(root_dir)
    skip_dirs = {".git", "__pycache__", "venv", ".venv", "node_modules", ".pytest_cache", "build", "dist"}
    modules: dict[str, str] = {}

    for py_file in sorted(root.rglob("*.py")):
        if any(part in skip_dirs for part in py_file.parts):
            continue
        try:
            modules[str(py_file)] = py_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

    return scan_python_package_modules(modules, target_name=str(root), threshold=threshold)

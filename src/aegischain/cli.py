"""Command-line scanner for Python repositories, dependency manifests, and agent prompts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from aegischain.config import AegisConfig, IntegrityLevel
from aegischain.data.security_datasets import load_real_prompt_injection_benchmark
from aegischain.firewall.taint_lattice import ProvenanceGraph
from aegischain.firewall.topo_boundary import TopoInjectionBoundary
from aegischain.supply_chain.ast_taint import scan_python_directory
from aegischain.supply_chain.live_auditor import audit_project_dependencies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aegis-scan",
        description="AegisChain CLI: AST Taint, Live OSV/PyPI Supply-Chain Audit & Agentic Firewall.",
    )
    parser.add_argument("--path", type=str, default=".", help="Python repo directory to scan.")
    parser.add_argument("--prompt", type=str, default=None, help="Optional untrusted prompt/README text to inspect.")
    parser.add_argument("--offline", action="store_true", help="Disable live OSV.dev/PyPI HTTP queries.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report.")
    args = parser.parse_args(argv)

    target = Path(args.path).resolve()
    ast_rep = scan_python_directory(target)

    manifest = None
    for candidate in ("pyproject.toml", "requirements.txt"):
        if (target / candidate).exists():
            manifest = target / candidate
            break
    dep_rep = (
        audit_project_dependencies(manifest, allow_live_network=not args.offline)
        if manifest
        else None
    )

    prompt_verdict = None
    if args.prompt is not None:
        cfg = AegisConfig()
        split = load_real_prompt_injection_benchmark(cfg.data_dir / "raw", allow_live_download=not args.offline)
        boundary = TopoInjectionBoundary(backend="structural_svd", seed=cfg.seed).fit(
            split.benign_train, split.benign_cal
        )
        v = boundary.score_batch([args.prompt])[0]
        pg = ProvenanceGraph()
        pg.add_node("ext", "cli_prompt", args.prompt, IntegrityLevel.UNTRUSTED_EXTERNAL)
        if v.decision == "BLOCK":
            pg.promote_taint("ext", IntegrityLevel.TAINTED_HIJACK)
        auth = pg.authorize_tool_call("pip_install", ["ext"])
        prompt_verdict = {"topology": asdict(v), "ifc_pip_install": asdict(auth)}

    if args.as_json:
        payload = {
            "ast_scan": asdict(ast_rep),
            "dependency_audit": asdict(dep_rep) if dep_rep else None,
            "prompt_inspection": prompt_verdict,
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print(f"=== AegisChain Scan: {target} ===")
    print(f"AST Files Scanned : {ast_rep.files_scanned}")
    print(f"AST Max Risk Score: {ast_rep.risk_score} (malicious={ast_rep.is_malicious})")
    for f in ast_rep.findings[:10]:
        print(f"  - [{f.category}] {f.file_path}:{f.line} | {f.source} -> {f.sink} (sev={f.severity})")

    if dep_rep is not None:
        print(f"\nManifest Audited  : {dep_rep.manifest_path} ({dep_rep.source_mode})")
        print(f"Dependencies      : {len(dep_rep.packages)}")
        vuln_pkgs = [p for p in dep_rep.packages if p.advisory_ids]
        print(f"Advisories Found  : {len(vuln_pkgs)} packages")
        for p in vuln_pkgs[:10]:
            print(f"  - {p.package} ({p.declared_version} -> {p.latest_version}): {', '.join(p.advisory_ids)}")
        plan = dep_rep.remediation_plan
        print(
            f"MILP Patch Plan   : {len(plan.selected_patches)} upgrades | "
            f"risk reduction={plan.risk_reduction_pct}% | breaking cost={plan.total_breaking_cost}"
        )

    if prompt_verdict is not None:
        tv = prompt_verdict["topology"]
        ifc = prompt_verdict["ifc_pip_install"]
        print(f"\nPrompt Boundary   : {tv['decision']} (p={tv['conformal_pvalue']}, score={tv['anomaly_score']})")
        print(f"IFC pip_install   : allowed={ifc['allowed']} | {ifc['reason']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

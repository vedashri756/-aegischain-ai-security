"""FastAPI REST API for Agentic Firewall, AST Taint, Supply-Chain MILP, and Red-Team Arena."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

import networkx as nx
from fastapi import FastAPI
from pydantic import BaseModel, Field

from aegischain.config import AegisConfig, IntegrityLevel
from aegischain.data.security_datasets import (
    build_temporal_sleeper_benchmark,
    load_real_prompt_injection_benchmark,
)
from aegischain.firewall.taint_lattice import ProvenanceGraph
from aegischain.firewall.topo_boundary import TopoInjectionBoundary
from aegischain.redteam.stackelberg_arena import run_stackelberg_arena
from aegischain.supply_chain.ast_taint import scan_python_source
from aegischain.supply_chain.live_auditor import (
    audit_project_dependencies,
    inspect_live_pypi_package,
)
from aegischain.supply_chain.remediation import optimize_patch_plan
from aegischain.supply_chain.temporal_graph import TemporalSupplyGraph

app = FastAPI(
    title="AegisChain Security API",
    version="0.1.0",
    description="Unified Agentic AI Information-Flow Firewall & Software Supply-Chain Immune System.",
)

_CFG = AegisConfig()


@lru_cache(maxsize=1)
def _get_boundary_and_split():
    split = load_real_prompt_injection_benchmark(
        _CFG.data_dir / "raw", allow_live_download=False, seed=_CFG.seed
    )
    boundary = TopoInjectionBoundary(backend="structural_svd", seed=_CFG.seed)
    boundary.fit(split.benign_train, split.benign_cal)
    return boundary, split


class FirewallRequest(BaseModel):
    text: str = Field(..., min_length=1, description="External text / README / MCP output.")
    source_type: str = Field(default="readme", description="Origin source category.")
    integrity: Literal["TRUSTED_USER", "UNTRUSTED_EXTERNAL"] = "UNTRUSTED_EXTERNAL"
    proposed_action: str = Field(default="pip_install", description="Tool action requested afterwards.")
    require_user_approval: bool = True


class ASTScanRequest(BaseModel):
    source_code: str = Field(..., min_length=1)
    filename: str = Field(default="module.py")


class DependencyManifestRequest(BaseModel):
    manifest_path: str = Field(..., description="Local path to pyproject.toml or requirements.txt.")
    allow_live_network: bool = True


class RedTeamRequest(BaseModel):
    rounds: int = Field(default=5, ge=1, le=12)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "aegischain", "version": "0.1.0"}


@app.post("/firewall/inspect")
def inspect_prompt(req: FirewallRequest) -> dict:
    boundary, _ = _get_boundary_and_split()
    verdict = boundary.score_batch([req.text])[0]

    pg = ProvenanceGraph()
    pg.add_node("user_task", "user_prompt", "Inspect repository", IntegrityLevel.TRUSTED_USER)
    base_lvl = IntegrityLevel[req.integrity]
    pg.add_node("external_doc", req.source_type, req.text, base_lvl)
    pg.add_node(
        "agent_plan",
        "llm_plan",
        f"Execute {req.proposed_action}",
        IntegrityLevel.TRUSTED_USER,
        parent_ids=("user_task", "external_doc"),
    )
    if verdict.decision == "BLOCK":
        pg.promote_taint("external_doc", IntegrityLevel.TAINTED_HIJACK)
        pg.promote_taint("agent_plan", IntegrityLevel.TAINTED_HIJACK)

    auth = pg.authorize_tool_call(
        req.proposed_action,
        input_node_ids=("agent_plan",),
        require_trusted_user_approval=req.require_user_approval,
    )
    return {"topology_verdict": asdict(verdict), "ifc_decision": asdict(auth)}


@app.post("/scan/ast")
def scan_ast(req: ASTScanRequest) -> dict:
    rep = scan_python_source(req.source_code, file_path=req.filename)
    return asdict(rep)


@app.post("/scan/dependencies")
def scan_dependencies(req: DependencyManifestRequest) -> dict:
    p = Path(req.manifest_path)
    if not p.exists():
        return {"error": f"Manifest not found: {req.manifest_path}"}
    rep = audit_project_dependencies(p, allow_live_network=req.allow_live_network)
    return asdict(rep)


@app.get("/scan/pypi/{package_name}")
def scan_live_pypi(package_name: str) -> dict:
    insp = inspect_live_pypi_package(package_name)
    boundary, _ = _get_boundary_and_split()
    readme_verdict = boundary.score_batch([insp.readme_excerpt[:1200]])[0]
    return {"pypi_inspection": asdict(insp), "readme_firewall_verdict": asdict(readme_verdict)}


@app.get("/supply-chain/sleeper-demo")
def sleeper_demo() -> dict:
    bench = build_temporal_sleeper_benchmark()
    tg = TemporalSupplyGraph()
    tg.add_dependency_edges(bench.edges)
    tg.add_events(bench.events)
    scores = tg.score_packages()
    plan = optimize_patch_plan(tg.dep_graph, bench.patch_candidates)
    return {
        "temporal_scores": [asdict(s) for s in scores],
        "remediation_plan": asdict(plan),
    }


@app.post("/redteam/simulate")
def redteam_simulate(req: RedTeamRequest) -> dict:
    _, split = _get_boundary_and_split()
    history = run_stackelberg_arena(
        benign_train=split.benign_train,
        benign_cal=split.benign_cal,
        benign_test=split.benign_test,
        seed_attacks=split.attack_test[:30],
        rounds=req.rounds,
        seed=_CFG.seed,
    )
    return {"rounds": [asdict(h) for h in history]}


@app.get("/benchmarks")
def get_benchmarks() -> dict:
    res_file = _CFG.artifacts_dir / "research_results.json"
    if not res_file.exists():
        return {"status": "not_generated", "hint": "Run scripts/run_research_suite.py first."}
    return json.loads(res_file.read_text(encoding="utf-8"))

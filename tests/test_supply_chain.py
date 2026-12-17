"""Unit tests for AST Taint Analysis, Temporal Hawkes Graph, Shapley, and MILP Remediation."""

from __future__ import annotations

from aegischain.data.security_datasets import (
    build_ast_benchmark_corpus,
    build_cross_file_ast_corpus,
    build_temporal_sleeper_benchmark,
)
from aegischain.supply_chain.ast_taint import scan_python_package_modules, scan_python_source
from aegischain.supply_chain.remediation import compute_shapley_risk, optimize_patch_plan
from aegischain.supply_chain.temporal_graph import TemporalSupplyGraph


def test_ast_taint_catches_obfuscated_backdoors_without_false_positives() -> None:
    corpus = build_ast_benchmark_corpus()
    for sample in corpus:
        rep = scan_python_source(sample.source, file_path=sample.filename)
        if sample.label == 1:
            assert rep.is_malicious, f"Missed malicious AST sample: {sample.name}"
        else:
            assert not rep.is_malicious, f"False positive on benign AST sample: {sample.name}"


def test_cross_file_ast_taint_catches_multi_module_split_backdoors() -> None:
    for name, modules, label in build_cross_file_ast_corpus():
        rep = scan_python_package_modules(modules, target_name=name)
        if label == 1:
            assert rep.is_malicious, f"Missed cross-file backdoor: {name}"
            assert any(f.category == "cross_file_taint_flow" for f in rep.findings)
        else:
            assert not rep.is_malicious, f"False positive on clean multi-module package: {name}"


def test_temporal_hawkes_flags_planted_sleeper_takeovers() -> None:
    bench = build_temporal_sleeper_benchmark()
    tg = TemporalSupplyGraph()
    tg.add_dependency_edges(bench.edges)
    tg.add_events(bench.events)

    scores = tg.score_packages()
    flagged = {s.package for s in scores if s.flagged_sleeper}
    assert bench.sleeper_ground_truth.issubset(flagged)
    assert len(flagged - bench.sleeper_ground_truth) == 0


def test_shapley_and_milp_patch_optimizer_invariants() -> None:
    bench = build_temporal_sleeper_benchmark()
    tg = TemporalSupplyGraph()
    tg.add_dependency_edges(bench.edges)
    node_risks = {c.package: c.node_risk for c in bench.patch_candidates}

    shapley = compute_shapley_risk(tg.dep_graph, node_risks, n_permutations=32, seed=42)
    assert len(shapley) == len(tg.dep_graph.nodes())
    assert all(v >= 0.0 for v in shapley.values())

    plan = optimize_patch_plan(tg.dep_graph, bench.patch_candidates)
    selected_pkgs = {p.package for p in plan.selected_patches}
    assert {"lzma-bridge", "c-ext-shim", "fast-codec"}.issubset(selected_pkgs)
    assert plan.risk_reduction_pct >= 80.0
    upgrade_all_cost = sum(c.breaking_change_cost for c in bench.patch_candidates)
    assert plan.total_breaking_cost < upgrade_all_cost

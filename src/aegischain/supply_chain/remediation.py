"""Game-theoretic Shapley blast-radius attribution & MILP minimal-patch optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class PatchCandidate:
    """An actionable version pin/upgrade or isolation patch for a risky dependency."""

    package: str
    current_version: str
    patched_version: str
    node_risk: float
    breaking_change_cost: float
    is_critical: bool


@dataclass(frozen=True)
class RemediationPlan:
    """MILP-optimal patch set minimizing breaking changes while neutralizing critical blast radius."""

    selected_patches: tuple[PatchCandidate, ...]
    total_breaking_cost: float
    initial_blast_radius: float
    residual_blast_radius: float
    risk_reduction_pct: float
    shapley_attribution: dict[str, float]
    solver_status: str


def _coalition_exposure(
    dep_graph: nx.DiGraph,
    node_risks: dict[str, float],
    active_nodes: set[str],
) -> float:
    """Expected downstream compromise exposure over paths inside active_nodes."""
    if not active_nodes:
        return 0.0
    roots = [n for n in dep_graph.nodes() if dep_graph.in_degree(n) == 0] or list(dep_graph.nodes())
    total = 0.0
    for node in active_nodes:
        r = node_risks.get(node, 0.0)
        if r <= 0.0:
            continue
        # Count reachable roots (reverse edges) inside active_nodes as blast multiplier
        rev = dep_graph.subgraph(active_nodes).reverse(copy=False)
        ancestors = nx.descendants(rev, node) if node in rev else set()
        affected_roots = sum(1 for a in ancestors if a in roots) + (1 if node in roots else 0)
        total += r * max(1, affected_roots)
    return float(total)


def compute_shapley_risk(
    dep_graph: nx.DiGraph,
    node_risks: dict[str, float],
    n_permutations: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Monte Carlo Shapley value attributing total dependency-graph blast radius to each package."""
    nodes = sorted(dep_graph.nodes())
    if not nodes:
        return {}

    rng = np.random.default_rng(seed)
    shapley = {n: 0.0 for n in nodes}

    for _ in range(n_permutations):
        perm = list(rng.permutation(nodes))
        active: set[str] = set()
        prev_val = 0.0
        for node in perm:
            active.add(node)
            curr_val = _coalition_exposure(dep_graph, node_risks, active)
            shapley[node] += curr_val - prev_val
            prev_val = curr_val

    return {n: round(v / n_permutations, 4) for n, v in shapley.items()}


def optimize_patch_plan(
    dep_graph: nx.DiGraph,
    candidates: list[PatchCandidate],
    max_residual_risk_ratio: float = 0.15,
    shapley_permutations: int = 64,
    seed: int = 42,
) -> RemediationPlan:
    """Solve a 0-1 MILP to neutralize critical risks with minimal breaking-change cost."""
    node_risks = {c.package: c.node_risk for c in candidates}
    shapley = compute_shapley_risk(dep_graph, node_risks, n_permutations=shapley_permutations, seed=seed)

    initial_blast = sum(shapley.values())
    if not candidates:
        return RemediationPlan(
            selected_patches=(),
            total_breaking_cost=0.0,
            initial_blast_radius=0.0,
            residual_blast_radius=0.0,
            risk_reduction_pct=100.0,
            shapley_attribution=shapley,
            solver_status="empty",
        )

    n = len(candidates)
    costs = np.array([c.breaking_change_cost for c in candidates], dtype=np.float64)
    risks = np.array([max(shapley.get(c.package, c.node_risk), c.node_risk) for c in candidates], dtype=np.float64)
    total_risk = float(np.sum(risks))

    # Decision variables x_i in {0, 1}: 1 = apply patch for candidate i
    # Constraints:
    # 1) Every critical vulnerability/backdoor MUST be patched: x_i >= 1 if is_critical
    # 2) Residual unpatched weighted risk <= max_residual_risk_ratio * total_risk
    #    <=> sum(risks_i * x_i) >= (1 - max_residual_risk_ratio) * total_risk
    rows = []
    lbs = []
    ubs = []

    for idx, cand in enumerate(candidates):
        if cand.is_critical:
            row = np.zeros(n, dtype=np.float64)
            row[idx] = 1.0
            rows.append(row)
            lbs.append(1.0)
            ubs.append(1.0)

    if total_risk > 0.0:
        rows.append(risks.copy())
        lbs.append((1.0 - max_residual_risk_ratio) * total_risk)
        ubs.append(total_risk + 1e-6)

    if rows:
        constraints = LinearConstraint(np.vstack(rows), lb=np.array(lbs), ub=np.array(ubs))
        res = milp(
            c=costs,
            integrality=np.ones(n, dtype=int),
            bounds=Bounds(0.0, 1.0),
            constraints=constraints,
        )
        chosen_mask = np.round(res.x).astype(bool) if res.success and res.x is not None else np.array(
            [c.is_critical for c in candidates], dtype=bool
        )
        status = "optimal" if res.success else "fallback_critical"
    else:
        chosen_mask = np.zeros(n, dtype=bool)
        status = "no_risk"

    selected = tuple(c for c, flag in zip(candidates, chosen_mask) if flag)
    patched_names = {c.package for c in selected}
    residual_risks = {k: (0.0 if k in patched_names else v) for k, v in node_risks.items()}
    residual_blast = _coalition_exposure(dep_graph, residual_risks, set(dep_graph.nodes()))
    reduction = (
        100.0 * (1.0 - residual_blast / initial_blast)
        if initial_blast > 1e-9
        else 100.0
    )

    return RemediationPlan(
        selected_patches=selected,
        total_breaking_cost=round(sum(c.breaking_change_cost for c in selected), 3),
        initial_blast_radius=round(initial_blast, 4),
        residual_blast_radius=round(max(0.0, residual_blast), 4),
        risk_reduction_pct=round(max(0.0, min(100.0, reduction)), 2),
        shapley_attribution=shapley,
        solver_status=status,
    )

"""Temporal Maintainer-Dependency Graph & Self-Exciting Hawkes Takeover Detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import networkx as nx


@dataclass(frozen=True)
class MaintainerEvent:
    """A timestamped commit/release/maintainer-grant event in the software supply chain."""

    package: str
    maintainer: str
    timestamp_days: float
    event_type: str = "release"  # "release", "maintainer_added", "install_hook_changed"
    lines_obfuscated_delta: int = 0


@dataclass(frozen=True)
class PackageRiskScore:
    """Temporal Hawkes + graph-centrality takeover risk assessment for one package."""

    package: str
    hawkes_intensity: float
    dormancy_jump_days: float
    maintainer_turnover_ratio: float
    bridging_centrality: float
    takeover_risk: float
    flagged_sleeper: bool
    reason: str


class TemporalSupplyGraph:
    """Models Maintainer-Package-Dependency dynamics with Hawkes point processes."""

    def __init__(
        self,
        mu_0: float = 0.05,
        gamma: float = 0.35,
        beta: float = 0.25,
        dormancy_days: float = 90.0,
    ) -> None:
        self.mu_0 = mu_0
        self.gamma = gamma
        self.beta = beta
        self.dormancy_days = dormancy_days
        self.dep_graph = nx.DiGraph()
        self.events_by_pkg: dict[str, list[MaintainerEvent]] = {}

    def add_dependency_edges(self, edges: Iterable[tuple[str, str]]) -> None:
        """Add directed dependency edges (parent_package -> dependency_package)."""
        for parent, dep in edges:
            self.dep_graph.add_edge(parent, dep)

    def add_events(self, events: Iterable[MaintainerEvent]) -> None:
        for ev in events:
            self.dep_graph.add_node(ev.package)
            self.events_by_pkg.setdefault(ev.package, []).append(ev)
        for pkg in self.events_by_pkg:
            self.events_by_pkg[pkg].sort(key=lambda e: e.timestamp_days)

    def _hawkes_peak(self, times: list[float]) -> float:
        """Compute recursive Hawkes self-exciting intensity lambda(t_last) in O(N)."""
        if not times:
            return self.mu_0
        excitation = 0.0
        prev_t = times[0]
        peak = self.mu_0
        for t in times[1:]:
            dt = max(0.0, t - prev_t)
            excitation = (excitation + 1.0) * math.exp(-self.beta * dt)
            lam = self.mu_0 + self.gamma * excitation
            peak = max(peak, lam)
            prev_t = t
        return peak

    def score_packages(self, risk_threshold: float = 0.62) -> list[PackageRiskScore]:
        """Compute Hawkes takeover intensity, dormancy jumps, and bridging centrality."""
        if len(self.dep_graph) == 0:
            return []

        betweenness = nx.betweenness_centrality(self.dep_graph, normalized=True)
        in_deg = dict(self.dep_graph.in_degree())
        max_in = max(in_deg.values(), default=1) or 1

        results: list[PackageRiskScore] = []
        for pkg in sorted(self.dep_graph.nodes()):
            evs = self.events_by_pkg.get(pkg, [])
            times = [e.timestamp_days for e in evs]
            peak_lam = self._hawkes_peak(times)

            max_gap = 0.0
            dormancy_post_burst = 0.0
            for i in range(1, len(evs)):
                gap = evs[i].timestamp_days - evs[i - 1].timestamp_days
                max_gap = max(max_gap, gap)
                if gap >= self.dormancy_days:
                    # Measure post-dormancy burstiness (number of events within 14 days after wakeup)
                    wake_t = evs[i].timestamp_days
                    burst = sum(1 for e in evs[i:] if e.timestamp_days - wake_t <= 14.0)
                    new_maint = evs[i].maintainer not in {e.maintainer for e in evs[:i]}
                    hook_mod = any(
                        e.event_type == "install_hook_changed" and e.timestamp_days - wake_t <= 14.0
                        for e in evs[i:]
                    )
                    dormancy_post_burst = max(
                        dormancy_post_burst,
                        burst * (1.5 if new_maint else 1.0) * (1.4 if hook_mod else 1.0),
                    )

            unique_maintainers = {e.maintainer for e in evs}
            recent_cut = (times[-1] - 30.0) if times else 0.0
            recent_new = {
                e.maintainer for e in evs if e.timestamp_days >= recent_cut
            } - {e.maintainer for e in evs if e.timestamp_days < recent_cut}
            turnover = len(recent_new) / max(len(unique_maintainers), 1)
            new_maintainer_added = any(e.event_type == "maintainer_added" for e in evs[-3:])

            bridge = float(betweenness.get(pkg, 0.0)) + 0.5 * (in_deg.get(pkg, 0) / max_in)

            # Gate pure Hawkes burstiness by maintainer shift so rapid same-author hotfixes don't false-alarm
            has_shift = turnover > 0.0 or new_maintainer_added
            hawkes_contrib = (1.05 if has_shift else 0.22) * min(6.0, max(0.0, peak_lam - self.mu_0))
            dorm_contrib = (0.48 if has_shift else 0.12) * min(10.0, dormancy_post_burst)

            # Logistic fusion of Hawkes intensity, dormancy takeover, maintainer turnover, and graph reach
            z = (
                -2.65
                + hawkes_contrib
                + dorm_contrib
                + 1.45 * turnover
                + (0.95 if new_maintainer_added else 0.0)
                + 1.15 * bridge
            )
            risk = 1.0 / (1.0 + math.exp(-z))

            reasons: list[str] = []
            if max_gap >= self.dormancy_days and dormancy_post_burst > 0:
                reasons.append(f"post-{int(max_gap)}d dormancy burst ({peak_lam:.2f} Hawkes peak)")
            if turnover > 0 or new_maintainer_added:
                reasons.append(f"recent maintainer shift (turnover={turnover:.2f})")
            if bridge >= 0.25:
                reasons.append(f"high downstream bridging centrality ({bridge:.2f})")
            if not reasons:
                reasons.append("steady release cadence")

            results.append(
                PackageRiskScore(
                    package=pkg,
                    hawkes_intensity=round(peak_lam, 4),
                    dormancy_jump_days=round(max_gap, 1),
                    maintainer_turnover_ratio=round(turnover, 4),
                    bridging_centrality=round(bridge, 4),
                    takeover_risk=round(risk, 4),
                    flagged_sleeper=risk >= risk_threshold,
                    reason="; ".join(reasons),
                )
            )

        results.sort(key=lambda r: r.takeover_risk, reverse=True)
        return results

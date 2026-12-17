"""Live PyPI & OSV.dev dependency auditor with local manifest parsing and offline fallback."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
import networkx as nx

from aegischain.supply_chain.remediation import PatchCandidate, RemediationPlan, optimize_patch_plan
from aegischain.supply_chain.temporal_graph import MaintainerEvent, PackageRiskScore, TemporalSupplyGraph

_REQ_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]+\])?\s*(?:(==|>=|<=|~=|!=)\s*([A-Za-z0-9_.*+\-]+))?")


@dataclass(frozen=True)
class DependencyFinding:
    """Vulnerability, malware advisory, and release metadata for a declared dependency."""

    package: str
    declared_version: str
    latest_version: str
    advisory_ids: tuple[str, ...]
    has_malware_advisory: bool
    maintainer_count: int
    release_count: int
    risk_score: float


@dataclass(frozen=True)
class DependencyAuditReport:
    """Complete live + MILP remediation audit for a Python project manifest."""

    manifest_path: str
    source_mode: str  # "live_api" or "cached_offline"
    packages: tuple[DependencyFinding, ...]
    remediation_plan: RemediationPlan


def parse_dependency_specs(manifest_path: str | Path) -> list[tuple[str, str]]:
    """Parse package name & pinned version (if any) from requirements.txt or pyproject.toml."""
    path = Path(manifest_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    specs: list[tuple[str, str]] = []

    if path.name.lower() == "pyproject.toml":
        data = tomllib.loads(text)
        raw_deps = list(data.get("project", {}).get("dependencies", []))
        for extra in data.get("project", {}).get("optional-dependencies", {}).values():
            raw_deps.extend(extra)
    else:
        raw_deps = text.splitlines()

    seen: set[str] = set()
    for line in raw_deps:
        clean = line.split("#", 1)[0].strip()
        if not clean or clean.startswith("-"):
            continue
        m = _REQ_LINE_RE.match(clean)
        if not m:
            continue
        pkg = m.group(1).lower().replace("_", "-")
        ver = m.group(3) if (m.group(2) == "==" and m.group(3)) else ""
        if pkg not in seen:
            seen.add(pkg)
            specs.append((pkg, ver))
    return specs


def audit_project_dependencies(
    manifest_path: str | Path,
    timeout_seconds: float = 10.0,
    allow_live_network: bool = True,
) -> DependencyAuditReport:
    """Query OSV.dev + PyPI metadata for declared dependencies and compute MILP patch plan."""
    specs = parse_dependency_specs(manifest_path)
    if not specs:
        empty_plan = optimize_patch_plan(nx.DiGraph(), [])
        return DependencyAuditReport(
            manifest_path=str(manifest_path),
            source_mode="empty",
            packages=(),
            remediation_plan=empty_plan,
        )

    findings: list[DependencyFinding] = []
    source_mode = "live_api"

    if allow_live_network:
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                queries = [
                    {"package": {"name": pkg, "ecosystem": "PyPI"}, **({"version": ver} if ver else {})}
                    for pkg, ver in specs
                ]
                osv_resp = client.post("https://api.osv.dev/v1/querybatch", json={"queries": queries})
                osv_resp.raise_for_status()
                batch_results = osv_resp.json().get("results", [])

                for (pkg, ver), res in zip(specs, batch_results):
                    vulns = res.get("vulns", [])
                    adv_ids = tuple(v.get("id", "UNKNOWN") for v in vulns[:8])
                    has_mal = any(aid.startswith("MAL-") for aid in adv_ids)

                    latest = ver or "latest"
                    maint_count = 1
                    rel_count = 1
                    try:
                        pypi_r = client.get(f"https://pypi.org/pypi/{pkg}/json")
                        if pypi_r.status_code == 200:
                            pdata = pypi_r.json()
                            info = pdata.get("info", {})
                            latest = info.get("version", latest)
                            rel_count = len(pdata.get("releases", {}))
                            author_str = f"{info.get('author', '')} {info.get('maintainer', '')}".strip()
                            maint_count = max(1, len([x for x in author_str.split(",") if x.strip()]))
                    except httpx.HTTPError:
                        pass

                    risk = min(
                        1.0,
                        (0.95 if has_mal else 0.0)
                        + 0.18 * len(adv_ids)
                        + (0.12 if rel_count <= 2 else 0.0),
                    )
                    findings.append(
                        DependencyFinding(
                            package=pkg,
                            declared_version=ver or "unpinned",
                            latest_version=latest,
                            advisory_ids=adv_ids,
                            has_malware_advisory=has_mal,
                            maintainer_count=maint_count,
                            release_count=rel_count,
                            risk_score=round(risk, 4),
                        )
                    )
        except httpx.HTTPError:
            source_mode = "cached_offline"
            findings = []

    if not findings:
        source_mode = "cached_offline"
        for pkg, ver in specs:
            risk = 0.05 if ver else 0.15
            findings.append(
                DependencyFinding(
                    package=pkg,
                    declared_version=ver or "unpinned",
                    latest_version=ver or "latest",
                    advisory_ids=(),
                    has_malware_advisory=False,
                    maintainer_count=1,
                    release_count=1,
                    risk_score=risk,
                )
            )

    dep_graph = nx.DiGraph()
    root_name = Path(manifest_path).parent.name or "root_app"
    dep_graph.add_node(root_name)
    candidates: list[PatchCandidate] = []
    for f in findings:
        dep_graph.add_edge(root_name, f.package)
        if f.risk_score >= 0.15 or f.advisory_ids:
            major_bump = (
                f.declared_version.split(".")[0] != f.latest_version.split(".")[0]
                if f.declared_version not in {"unpinned", ""}
                else False
            )
            candidates.append(
                PatchCandidate(
                    package=f.package,
                    current_version=f.declared_version,
                    patched_version=f.latest_version,
                    node_risk=f.risk_score,
                    breaking_change_cost=2.5 if major_bump else 1.0,
                    is_critical=f.has_malware_advisory or len(f.advisory_ids) > 0,
                )
            )

    plan = optimize_patch_plan(dep_graph, candidates)
    return DependencyAuditReport(
        manifest_path=str(manifest_path),
        source_mode=source_mode,
        packages=tuple(findings),
        remediation_plan=plan,
    )


@dataclass(frozen=True)
class LivePyPIInspection:
    """Real-time PyPI package README, Hawkes release-cadence score, and OSV advisories."""

    package: str
    latest_version: str
    summary: str
    readme_excerpt: str
    author: str
    release_count: int
    advisory_ids: tuple[str, ...]
    requires_dist: tuple[str, ...]
    temporal_score: PackageRiskScore
    release_days: tuple[float, ...]
    source_mode: str


def inspect_live_pypi_package(
    package_name: str,
    timeout_seconds: float = 10.0,
) -> LivePyPIInspection:
    """Fetch live PyPI JSON + OSV advisories for any package and score its release Hawkes cadence."""
    pkg = package_name.strip().lower()
    latest = "unknown"
    summary = ""
    readme_full = ""
    author = "unknown"
    requires_dist: list[str] = []
    release_timestamps: list[datetime] = []
    adv_ids: list[str] = []
    source_mode = "live_api"

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            pr = client.get(f"https://pypi.org/pypi/{pkg}/json")
            pr.raise_for_status()
            pdata = pr.json()
            info = pdata.get("info", {})
            latest = str(info.get("version", "unknown"))
            summary = str(info.get("summary") or "")
            readme_full = str(info.get("description") or summary)[:4000]
            author = str(info.get("author") or info.get("maintainer") or "unknown")
            for req in info.get("requires_dist") or []:
                dep_name = str(req).split(";")[0].split("(")[0].split("[")[0].split()[0].strip()
                if dep_name and dep_name not in requires_dist:
                    requires_dist.append(dep_name)

            for files in (pdata.get("releases") or {}).values():
                if not files:
                    continue
                iso = files[0].get("upload_time_iso_8601")
                if iso:
                    try:
                        release_timestamps.append(datetime.fromisoformat(iso.replace("Z", "+00:00")))
                    except ValueError:
                        pass

            osv_r = client.post(
                "https://api.osv.dev/v1/query",
                json={"package": {"name": pkg, "ecosystem": "PyPI"}},
            )
            if osv_r.status_code == 200:
                adv_ids = [str(v.get("id", "")) for v in osv_r.json().get("vulns", [])[:15] if v.get("id")]
    except httpx.HTTPError:
        source_mode = "offline_fallback"
        readme_full = f"Package {pkg} metadata unavailable offline."

    release_timestamps.sort()
    if release_timestamps:
        t0 = release_timestamps[0]
        rel_days = [round((dt - t0).total_seconds() / 86400.0, 2) for dt in release_timestamps]
    else:
        rel_days = [0.0]

    tg = TemporalSupplyGraph()
    for dep in requires_dist[:10]:
        tg.add_dependency_edges([(pkg, dep)])
    if pkg not in tg.dep_graph:
        tg.dep_graph.add_node(pkg)
    events = [
        MaintainerEvent(pkg, author or "maint", float(d), "release")
        for d in rel_days[-60:]
    ]
    tg.add_events(events)
    scores = [s for s in tg.score_packages() if s.package == pkg]
    t_score = scores[0]

    return LivePyPIInspection(
        package=pkg,
        latest_version=latest,
        summary=summary,
        readme_excerpt=readme_full or summary,
        author=author,
        release_count=len(release_timestamps),
        advisory_ids=tuple(adv_ids),
        requires_dist=tuple(requires_dist[:12]),
        temporal_score=t_score,
        release_days=tuple(rel_days),
        source_mode=source_mode,
    )

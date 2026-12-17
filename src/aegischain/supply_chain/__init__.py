"""Plane 2: Python AST Taint Analysis, Temporal Hawkes Graphs, and MILP Remediation."""

from aegischain.supply_chain.ast_taint import (
    ASTScanReport,
    TaintFinding,
    scan_python_directory,
    scan_python_package_modules,
    scan_python_source,
)
from aegischain.supply_chain.live_auditor import (
    DependencyAuditReport,
    LivePyPIInspection,
    audit_project_dependencies,
    inspect_live_pypi_package,
    parse_dependency_specs,
)
from aegischain.supply_chain.remediation import (
    PatchCandidate,
    RemediationPlan,
    compute_shapley_risk,
    optimize_patch_plan,
)
from aegischain.supply_chain.temporal_graph import (
    MaintainerEvent,
    PackageRiskScore,
    TemporalSupplyGraph,
)

__all__ = [
    "ASTScanReport",
    "DependencyAuditReport",
    "LivePyPIInspection",
    "MaintainerEvent",
    "PackageRiskScore",
    "PatchCandidate",
    "RemediationPlan",
    "TaintFinding",
    "TemporalSupplyGraph",
    "audit_project_dependencies",
    "compute_shapley_risk",
    "inspect_live_pypi_package",
    "optimize_patch_plan",
    "parse_dependency_specs",
    "scan_python_directory",
    "scan_python_package_modules",
    "scan_python_source",
]

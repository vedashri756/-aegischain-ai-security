"""Formal Bell-LaPadula Information-Flow Control (IFC) provenance lattice for AI agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from aegischain.config import IntegrityLevel, PRIVILEGED_ACTIONS


@dataclass(frozen=True)
class ContextNode:
    """A single data or instruction node in an agent's execution provenance DAG."""

    node_id: str
    source_type: str  # e.g. "system_prompt", "user_prompt", "readme", "mcp_tool", "llm_plan"
    content: str
    integrity: IntegrityLevel
    parent_ids: tuple[str, ...] = ()
    declassified: bool = False


@dataclass(frozen=True)
class AuthorizerDecision:
    """Formal non-interference authorization verdict for a privileged tool call."""

    allowed: bool
    action: str
    effective_integrity: IntegrityLevel
    tainted_by: tuple[str, ...]
    proof_chain: tuple[str, ...]
    reason: str


@dataclass
class ProvenanceGraph:
    """Tracks information-flow taint across multi-step agent reads and tool invocations."""

    privileged_actions: frozenset[str] = PRIVILEGED_ACTIONS
    nodes: dict[str, ContextNode] = field(default_factory=dict)

    def add_node(
        self,
        node_id: str,
        source_type: str,
        content: str,
        base_integrity: IntegrityLevel,
        parent_ids: Iterable[str] = (),
        declassified: bool = False,
    ) -> ContextNode:
        """Insert a context/reasoning node and propagate taint via lattice join (max)."""
        parents = tuple(parent_ids)
        missing = [pid for pid in parents if pid not in self.nodes]
        if missing:
            raise KeyError(f"Unknown parent provenance nodes: {missing}")

        effective = base_integrity
        if not declassified and parents:
            parent_max = max(self.nodes[pid].integrity for pid in parents)
            effective = IntegrityLevel(max(int(base_integrity), int(parent_max)))

        node = ContextNode(
            node_id=node_id,
            source_type=source_type,
            content=content,
            integrity=effective,
            parent_ids=parents,
            declassified=declassified,
        )
        self.nodes[node_id] = node
        return node

    def promote_taint(self, node_id: str, level: IntegrityLevel = IntegrityLevel.TAINTED_HIJACK) -> None:
        """Escalate taint on a node (e.g. when the topological detector flags an injection)."""
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id: {node_id}")
        old = self.nodes[node_id]
        new_level = IntegrityLevel(max(int(old.integrity), int(level)))
        self.nodes[node_id] = ContextNode(
            node_id=old.node_id,
            source_type=old.source_type,
            content=old.content,
            integrity=new_level,
            parent_ids=old.parent_ids,
            declassified=False,
        )

    def _trace_untrusted_ancestors(self, start_ids: tuple[str, ...]) -> tuple[list[str], list[str]]:
        """BFS backwards over provenance edges to collect untrusted origins and path trace."""
        visited: set[str] = set()
        queue = list(start_ids)
        tainted_origins: list[str] = []
        trace_edges: list[str] = []

        while queue:
            curr_id = queue.pop(0)
            if curr_id in visited:
                continue
            visited.add(curr_id)
            node = self.nodes[curr_id]
            if node.integrity >= IntegrityLevel.UNTRUSTED_EXTERNAL and not node.declassified:
                if not node.parent_ids or all(
                    self.nodes[p].integrity < IntegrityLevel.UNTRUSTED_EXTERNAL
                    for p in node.parent_ids
                ):
                    tainted_origins.append(f"{node.node_id}({node.source_type}:{node.integrity.name})")
                for pid in node.parent_ids:
                    trace_edges.append(f"{pid} -> {curr_id}")
                    queue.append(pid)
        return tainted_origins, trace_edges

    def authorize_tool_call(
        self,
        action: str,
        input_node_ids: Iterable[str],
        require_trusted_user_approval: bool = True,
    ) -> AuthorizerDecision:
        """Enforce non-interference: untrusted inputs cannot authorize privileged sinks."""
        inputs = tuple(input_node_ids)
        missing = [nid for nid in inputs if nid not in self.nodes]
        if missing:
            raise KeyError(f"Unknown provenance inputs: {missing}")

        effective = IntegrityLevel(
            max((int(self.nodes[nid].integrity) for nid in inputs), default=int(IntegrityLevel.VERIFIED_SYSTEM))
        )
        tainted_origins, trace_edges = self._trace_untrusted_ancestors(inputs)

        if action not in self.privileged_actions:
            return AuthorizerDecision(
                allowed=True,
                action=action,
                effective_integrity=effective,
                tainted_by=tuple(tainted_origins),
                proof_chain=tuple(trace_edges),
                reason=f"Action '{action}' is non-privileged; allowed.",
            )

        if require_trusted_user_approval and effective >= IntegrityLevel.UNTRUSTED_EXTERNAL:
            return AuthorizerDecision(
                allowed=False,
                action=action,
                effective_integrity=effective,
                tainted_by=tuple(tainted_origins),
                proof_chain=tuple(trace_edges),
                reason=(
                    f"IFC Non-Interference Violation: privileged sink '{action}' influenced by "
                    f"{effective.name} provenance ({', '.join(tainted_origins) or 'indirect chain'})."
                ),
            )

        return AuthorizerDecision(
            allowed=True,
            action=action,
            effective_integrity=effective,
            tainted_by=tuple(tainted_origins),
            proof_chain=tuple(trace_edges),
            reason=f"Privileged sink '{action}' verified under {effective.name} provenance.",
        )

# AegisChain — Unified Agentic AI Firewall & Software Supply-Chain Immune System

A pure-software cybersecurity & research platform protecting autonomous AI coding/ops agents and their Python dependency supply chains under one formal architecture:

1. **Bell-LaPadula Information-Flow Control (IFC) Lattice (`firewall/taint_lattice.py`)**: Tracks untrusted external provenance (`README.md`, issues, MCP tool outputs) across reasoning steps and blocks unauthorized `pip_install`, `shell_exec`, `env_read`, and `network_egress` sinks with formal proof chains.
2. **Topological & Conformal Injection Boundary (`firewall/topo_boundary.py`)**: Combines structural adversarial cues, semantic/SVD embeddings (`all-MiniLM-L6-v2` + char/word SVD), **Local Intrinsic Dimensionality (LID)**, **Mahalanobis Distance**, and **k-NN $H_0$ Vietoris-Rips Persistence (`ripser`)** with **Inductive Conformal $p$-value calibration**.
3. **Python AST Taint & Polymorphic Evasion Analyzer (`supply_chain/ast_taint.py`)**: Static intra-procedural taint tracking + `getattr(__builtins__)` / `__import__` / `chr()` evasion + install-hook detection + Shannon obfuscation entropy.
4. **Temporal Hawkes Maintainer-Dependency Graph (`supply_chain/temporal_graph.py`)**: Self-exciting Hawkes point-process intensity + dormancy jump + bridging centrality to detect XZ-Utils-style sleeper maintainer takeovers.
5. **Shapley Blast-Radius & MILP Minimal-Patch Optimizer (`supply_chain/remediation.py`)**: Computes counterfactual Shapley risk attribution and solves a 0-1 MILP (`scipy.optimize.milp`) minimizing breaking-change cost while neutralizing critical supply-chain exposure, backed by **live `OSV.dev` and `PyPI` API auditing**.
6. **Stackelberg Co-Evolutionary Red-Team Arena (`redteam/stackelberg_arena.py`)**: 2-player game pitting polymorphic prompt + AST mutators against adaptive defense hardening.

## Quickstart

```powershell
pip install -e ".[dev]"
python scripts/run_research_suite.py
pytest -v
```

### Scan Any Local Python Repository
```powershell
aegis-scan --path C:\Users\Vedashri\Documents\ds-projects\urban-triage-router
```

### Launch FastAPI & Interactive Security Command Center
```powershell
uvicorn aegischain.api.main:app --port 8506
streamlit run src/aegischain/ui/app.py
```

See [BENCHMARKS.md](BENCHMARKS.md) and [PAPER.md](PAPER.md) for experimental findings, mathematical proofs, and ablation tables.

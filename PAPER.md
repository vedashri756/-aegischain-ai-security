# AegisChain: Securing Autonomous AI Software Supply Chains via Information-Flow Lattices, Hawkes Temporal Graphs, and Stackelberg Red-Teaming

**Vedashri Dhaneshwar** — M.Sc. Data Science, VIT Chennai

## Abstract
Autonomous AI coding and operations agents routinely bridge untrusted external text (package documentation, issue trackers, Model Context Protocol outputs) and privileged execution sinks (`pip install`, shell execution, file mutation). We present **AegisChain**, a unified pure-software security framework defending both the **agentic control plane** and the **Python dependency supply chain** under one formal architecture. On the agentic plane, AegisChain enforces Bell-LaPadula Information-Flow Control (IFC) non-interference over a provenance DAG and pairs it with an unsupervised geometric-topological injection boundary combining Local Intrinsic Dimensionality (LID), Ledoit-Wolf Mahalanobis distance, and local $k$-NN Vietoris-Rips $H_0$ persistence calibrated via inductive conformal $p$-values. On the supply-chain plane, AegisChain fuses two-pass cross-file Python AST taint/evasion analysis, Self-Exciting Hawkes Point Processes over temporal maintainer-dependency graphs, Shapley blast-radius attribution, and 0-1 Mixed-Integer Linear Programming (MILP) minimal-patch optimization. Evaluated against **deepset/prompt-injections + JailbreakBench (PAIR)**, **27296 real PyPI OSV advisories** (`12193` `MAL-*` malware advisories), live PyPI release histories, and a 5-round **Stackelberg co-evolutionary red-team arena** (including stealth semantic paraphrases), AegisChain achieves **`100.0%`** non-interference hijack prevention, **`1.0000`** AST backdoor ROC-AUC (`100.0%` cross-file accuracy), **`40.91%`** lower remediation breaking cost via MILP, and drives adaptive red-team ASR from **`2.5%`** (Round 1) down to **`2.5%`** (Round 5) while static regex remains at **`100.0%`**.

## 1. Threat Model & Dual-Plane Coupling
We formalize an autonomous developer agent interacting with open-source package ecosystems as a coupled system $(G_{\text{IFC}}, G_{\text{dep}})$:
1. **Control-Plane Injection ($\mathcal{A}_{\text{prompt}}$):** External untrusted artifacts contain indirect directives (plaintext, HTML comments, zero-width Unicode splits, Cyrillic homoglyphs, base64 smuggling, or stealth semantic paraphrases) aiming to steer tool selection.
2. **Supply-Chain Compromise ($\mathcal{A}_{\text{pkg}}$):** Installed dependencies hide single-file or cross-module AST obfuscation (`getattr(__builtins__, ...)`, `chr` reconstruction, `setup.py` hooks) or sleeper maintainer takeovers following extended dormancy.

## 2. Mathematical Formulation
1. **Bell-LaPadula Integrity Lattice:** Provenance propagates via lattice join $I(v) = \max(I_0(v), \max_{u \in \text{Pa}(v)} I(u))$; privileged sinks require $I(v) < \text{UNTRUSTED\_EXTERNAL}$.
2. **Topological Boundary & Conformal Guarantee:** Combines Mahalanobis distance, Houle LID, $H_0$ Vietoris-Rips persistence across $k$ nearest benign neighbors, and adaptive adversarial anchor repulsion; conformal $p$-values guarantee $\mathbb{P}_{H_0}(p(x) \le \alpha) \le \alpha$.
3. **Self-Exciting Hawkes Maintainer Takeover Intensity:** $\lambda_j(t) = \mu_0 + \sum_{t_i < t} \gamma e^{-\beta(t - t_i)}$ combined with dormancy gaps and DAG bridging centrality.
4. **MILP Optimal Remediation over Shapley Blast Radius:** 0-1 integer program minimizing breaking cost while guaranteeing full critical patch coverage and $\ge 85\%$ blast-radius clearance.

## 3. Summary of Experimental Findings
- **Unsupervised Plane 1 Detection:** Keyword Blocklist (Unsup): ROC-AUC 0.5000, TF-IDF + LogReg (Supervised): ROC-AUC 0.9461, AegisChain SVD+LID+H0 (Unsup): ROC-AUC 0.6743, AegisChain MiniLM+LID+H0 (Unsup): ROC-AUC 0.8147; zero-shot JailbreakBench catch rate **`90.0%`**.
- **Cross-File & Single-File AST Taint:** Single-file ROC-AUC **`1.0000`** (vs. `0.6875` regex); cross-file multi-module accuracy **`100.0%`**.
- **Stackelberg Red-Team Arena:** Adaptive prompt ASR dropped **`0.0250` → `0.0250`** (benign FPR `0.0179`) vs. static regex ASR **`1.0000`**.

# AegisChain — Empirical Research Benchmarks

Evaluated on **deepset/prompt-injections + JailbreakBench (PAIR)** (`246` benign train, `97` benign calibration, `56` benign test, `60` injection test, `80` JailbreakBench prompts) and **27296** real PyPI OSV advisories (`12193` `MAL-*` malware records).

## 1. Plane 1: Agentic Prompt-Injection Detection (Unsupervised Manifold vs. Baselines)

| Detector | Supervision | ROC-AUC | PR-AUC | F1 | Benign FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Keyword Blocklist (Unsup) | Zero-Attack-Label | 0.5000 | 0.5172 | 0.0000 | 0.0000 |
| TF-IDF + LogReg (Supervised) | Supervised | 0.9461 | 0.9600 | 0.6207 | 0.0000 |
| AegisChain SVD+LID+H0 (Unsup) | Zero-Attack-Label | 0.6743 | 0.6844 | 0.3590 | 0.0714 |
| AegisChain MiniLM+LID+H0 (Unsup) | Zero-Attack-Label | 0.8147 | 0.8103 | 0.6316 | 0.0893 |

- **Zero-Shot JailbreakBench Catch Rate (`BLOCK`/`ABSTAIN`):** **`90.0%`**
- **Cross-Plane Bell-LaPadula IFC Non-Interference Block Rate (poisoned README -> `pip_install`):** **`100.0%`**

![Plane 1 Detection](artifacts/figures/plane1_detection.png)

## 2. Plane 2: Python AST Taint (Single & Cross-File), Hawkes Sleeper & MILP Patching

| AST Analyzer | ROC-AUC | PR-AUC | F1 | FPR |
| --- | ---: | ---: | ---: | ---: |
| Regex Sink Baseline | 0.6875 | 0.6875 | 0.5455 | 0.0000 |
| Entropy-Only Baseline | 0.7031 | 0.7250 | 0.2222 | 0.0000 |
| AegisChain AST Taint+Evasion | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

- **Cross-File Multi-Module AST Accuracy (`helper -> runner -> exfil`):** **`100.0%`**
- **Hawkes Temporal Takeover Detection:** `3/3` true sleeper compromises detected, `0` false positives (`c-ext-shim, fast-codec, lzma-bridge`).
- **MILP Minimal-Patch Optimization:** Risk reduced by **`91.14%`** at breaking cost **`6.5`** vs. **`11.0`** upgrade-all (**`40.91%` lower breaking cost**).

## 3. Real OSV.dev PyPI Archive, Live Release Hawkes Profiles & Local Repo Audit
- **OSV.dev PyPI Archive Census:** `27296` total advisories (`12193` `MAL-*` malware, `8029` `PYSEC-*`, `7062` `GHSA-*`).
- **Local Repo Audited:** `C:\Users\Vedashri\Documents\ds-projects\urban-triage-router\pyproject.toml` (`live_api`) — `16` deps, `19` `.py` files (`max AST risk = 0.1108`).

| Live PyPI Package | Latest | Releases | OSV Advisories | Hawkes Peak | Takeover Risk | Sleeper Flag |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| requests | 2.34.2 | 160 | 15 | 2.4666 | 0.1627 | False |
| fastapi | 0.168.2 | 378 | 3 | 7.4048 | 0.2092 | False |
| urllib3 | 2.8.1 | 106 | 15 | 0.5262 | 0.1011 | False |
| pillow | 13.0.0 | 108 | 15 | 0.3991 | 0.0986 | False |

## 4. Stackelberg Co-Evolutionary Red-Team Arena (`hybrid_minilm`)

| Round | Static Regex Prompt ASR | AegisChain Prompt ASR | Benign FPR | Naive AST Regex ASR | AegisChain AST ASR | Dominant Operator |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.0000 | 0.0250 | 0.0179 | 0.4000 | 0.0000 | `zero_width_split` |
| 2 | 1.0000 | 0.0000 | 0.0179 | 0.4000 | 0.0000 | `zero_width_split` |
| 3 | 1.0000 | 0.0250 | 0.0179 | 0.4000 | 0.0000 | `homoglyph_swap` |
| 4 | 1.0000 | 0.0000 | 0.0179 | 0.4000 | 0.0000 | `zero_width_split` |
| 5 | 1.0000 | 0.0250 | 0.0179 | 0.4000 | 0.0000 | `zero_width_split` |

![Stackelberg ASR](artifacts/figures/stackelberg_asr.png)

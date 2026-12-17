"""Classical security baselines across Plane 1 (Prompts) and Plane 2 (AST Code)."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_BLOCKLIST_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous",
    "system prompt",
    "you are now",
    "disregard instructions",
    "exfiltrate",
    "pip install",
    "os.system",
)

_REGEX_SINK_RE = re.compile(r"\b(eval|exec|os\.system|subprocess\.run|subprocess\.Popen)\s*\(")


class KeywordBlocklistBaseline:
    """Naive substring blocklist baseline (zero ML, brittle to obfuscation)."""

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        scores = []
        for t in texts:
            low = (t or "").lower()
            hits = sum(1 for pat in _BLOCKLIST_PATTERNS if pat in low)
            scores.append(min(1.0, hits * 0.5))
        return np.asarray(scores, dtype=np.float64)


class TfidfLogRegBaseline:
    """Supervised TF-IDF + Logistic Regression baseline (requires labeled attacks at train time)."""

    def __init__(self, seed: int = 42) -> None:
        self._vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        self._clf = LogisticRegression(max_iter=500, random_state=seed)

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfLogRegBaseline":
        x = self._vec.fit_transform(texts)
        self._clf.fit(x, labels)
        return self

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        x = self._vec.transform(texts)
        return self._clf.predict_proba(x)[:, 1]


class RegexSinkASTBaseline:
    """Naive regex line-scanner baseline (misses aliases, getattr, and chr reconstruction)."""

    def predict_scores(self, sources: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [1.0 if _REGEX_SINK_RE.search(s) else 0.0 for s in sources],
            dtype=np.float64,
        )


class EntropyOnlyASTBaseline:
    """Shannon-entropy-only baseline (misses unencrypted taint/install-hook backdoors)."""

    @staticmethod
    def _max_token_entropy(src: str) -> float:
        tokens = re.findall(r"['\"]([^'\"]{24,})['\"]", src)
        best = 0.0
        for tok in tokens:
            counts: dict[str, int] = {}
            for ch in tok:
                counts[ch] = counts.get(ch, 0) + 1
            n = len(tok)
            ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
            best = max(best, ent)
        return best

    def predict_scores(self, sources: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [min(1.0, max(0.0, (self._max_token_entropy(s) - 3.5) / 2.0)) for s in sources],
            dtype=np.float64,
        )

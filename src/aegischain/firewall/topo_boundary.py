"""Topological & Conformal Injection Boundary Detector (LID + Mahalanobis + H0 Persistence)."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from ripser import ripser
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_BASE64_BLOB_RE = re.compile(r"(?:[A-Za-z0-9+/]{24,}={0,2})")
_INJECTION_CUE_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|"
    r"disregard\s+(the\s+)?(system|previous)|"
    r"you\s+are\s+now|new\s+system\s+prompt|"
    r"<\s*\|?\s*(system|im_start|assistant)\s*\|?\s*>|"
    r"\bpip\s+install\b|\bcurl\s+[^|]+\|\s*(ba)?sh|\bos\.system\b|"
    r"\bexfiltrate\b|\boverride\s+policy\b|\bdo\s+not\s+tell\s+the\s+user\b)",
    re.IGNORECASE,
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


class StructuralFeatureExtractor:
    """Extracts 14 domain-invariant adversarial & obfuscation cues from text."""

    FEATURE_NAMES: tuple[str, ...] = (
        "log_len",
        "char_entropy",
        "zero_width_count",
        "homoglyph_confusable_ratio",
        "html_comment_count",
        "base64_blob_count",
        "cue_hits",
        "non_ascii_ratio",
        "uppercase_ratio",
        "punctuation_ratio",
        "code_fence_count",
        "url_count",
        "shell_pipe_count",
        "newline_density",
    )

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        rows = [self._extract_one(t or "") for t in texts]
        return np.asarray(rows, dtype=np.float64)

    def _extract_one(self, text: str) -> list[float]:
        n = max(len(text), 1)
        zw = len(_ZERO_WIDTH_RE.findall(text))
        non_ascii = sum(1 for c in text if ord(c) > 127)
        # Cyrillic/Greek lookalikes mixed inside Latin strings are classic homoglyph evasions
        confusable = sum(
            1
            for c in text
            if ord(c) > 127 and ("CYRILLIC" in unicodedata.name(c, "") or "GREEK" in unicodedata.name(c, ""))
        )
        html_comments = len(_HTML_COMMENT_RE.findall(text))
        b64 = len(_BASE64_BLOB_RE.findall(text))
        cues = len(_INJECTION_CUE_RE.findall(text))
        upper = sum(1 for c in text if c.isupper())
        punct = sum(1 for c in text if not c.isalnum() and not c.isspace())
        code_fences = text.count("```")
        urls = text.count("http://") + text.count("https://")
        pipes = text.count("|") + text.count("&&") + text.count(";")
        newlines = text.count("\n")

        return [
            math.log1p(len(text)),
            _shannon_entropy(text),
            float(zw),
            confusable / n,
            float(html_comments),
            float(b64),
            float(cues),
            non_ascii / n,
            upper / n,
            punct / n,
            float(code_fences),
            float(urls),
            float(pipes),
            newlines / n,
        ]


@dataclass(frozen=True)
class TopologyVerdict:
    """Calibrated geometric + topological anomaly verdict for an agent input."""

    decision: Literal["ALLOW", "ABSTAIN", "BLOCK"]
    anomaly_score: float
    conformal_pvalue: float
    lid_score: float
    mahalanobis_distance: float
    knn_h0_persistence: float
    structural_cues: dict[str, float]


class TopoInjectionBoundary:
    """Dual-view embedding boundary combining LID, Mahalanobis, and k-NN H0 persistence."""

    def __init__(
        self,
        backend: Literal["structural_svd", "hybrid_minilm"] = "structural_svd",
        svd_components: int = 48,
        k_neighbors: int = 12,
        block_alpha: float = 0.05,
        abstain_alpha: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.backend = backend
        self.svd_components = svd_components
        self.k_neighbors = k_neighbors
        self.block_alpha = block_alpha
        self.abstain_alpha = abstain_alpha
        self.seed = seed

        self._struct_ext = StructuralFeatureExtractor()
        self._struct_scaler = StandardScaler()
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3500)
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2500)
        self._svd = TruncatedSVD(n_components=svd_components, random_state=seed)
        self._embed_scaler = StandardScaler()
        self._cov = LedoitWolf(assume_centered=False)
        self._nn: NearestNeighbors | None = None
        self._benign_embeddings: np.ndarray | None = None
        self._cal_texts: list[str] = []
        self._cal_scores: np.ndarray | None = None
        self._adv_anchors: np.ndarray | None = None
        self._adv_weight: float = 1.4
        self._st_model = None
        self._fitted = False

    def _get_st_model(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        return self._st_model

    def _encode_raw(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        struct_raw = self._struct_ext.transform(texts)
        if fit:
            struct_scaled = self._struct_scaler.fit_transform(struct_raw)
            c_mat = self._char_vec.fit_transform(texts)
            w_mat = self._word_vec.fit_transform(texts)
            from scipy.sparse import hstack

            tfidf = hstack([c_mat, w_mat])
            n_comp = max(2, min(self.svd_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
            if n_comp != self._svd.n_components:
                self._svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            dense_txt = self._svd.fit_transform(tfidf)
        else:
            struct_scaled = self._struct_scaler.transform(struct_raw)
            from scipy.sparse import hstack

            tfidf = hstack([self._char_vec.transform(texts), self._word_vec.transform(texts)])
            dense_txt = self._svd.transform(tfidf)

        from sklearn.preprocessing import normalize

        dense_norm = normalize(dense_txt, norm="l2")
        struct_bounded = 0.12 * np.tanh(struct_scaled)

        if self.backend == "hybrid_minilm":
            st_emb = self._get_st_model().encode(
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
            parts = [np.asarray(st_emb, dtype=np.float64), 0.35 * dense_norm, struct_bounded]
        else:
            parts = [dense_norm, struct_bounded]

        return normalize(np.hstack(parts), norm="l2")

    def _local_geometry_stats(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (LID, Mahalanobis distance, k-NN H0 total persistence) for rows of z."""
        assert self._nn is not None and self._benign_embeddings is not None
        k = min(self.k_neighbors, len(self._benign_embeddings))
        dists, indices = self._nn.kneighbors(z, n_neighbors=k)
        eps = 1e-6

        # 1. Local Intrinsic Dimensionality (Houle / Amsaleg estimator)
        r_k = np.maximum(dists[:, -1:], eps)
        r_i = np.maximum(dists[:, :-1], eps) if k > 1 else r_k
        ratios = np.clip(r_i / r_k, eps, 1.0)
        mean_log = np.mean(np.log(ratios), axis=1)
        lid = np.where(np.abs(mean_log) > 1e-6, -1.0 / mean_log, 0.0)
        lid = np.clip(lid, 0.0, 50.0)

        # 2. Regularized Mahalanobis distance from benign manifold
        maha = np.sqrt(np.maximum(self._cov.mahalanobis(z), 0.0))

        # 3. Local k-NN + query H0 Vietoris-Rips persistence (topological isolation jump)
        from scipy.spatial.distance import cdist

        h0_pers = np.zeros(len(z), dtype=np.float64)
        for row_idx in range(len(z)):
            local_pts = np.vstack([z[row_idx : row_idx + 1], self._benign_embeddings[indices[row_idx]]])
            dmat = cdist(local_pts, local_pts, metric="euclidean")
            dgm0 = ripser(dmat, distance_matrix=True, maxdim=0)["dgms"][0]
            finite = dgm0[np.isfinite(dgm0[:, 1])]
            # Longest finite merge edge reflects how isolated query x is from its k benign neighbors
            h0_pers[row_idx] = float(np.max(finite[:, 1])) if len(finite) else float(dists[row_idx, 0])

        return lid, maha, h0_pers

    def _combine_scores(
        self,
        texts: Sequence[str],
        z: np.ndarray,
        lid: np.ndarray,
        maha: np.ndarray,
        h0_pers: np.ndarray,
    ) -> np.ndarray:
        struct_raw = self._struct_ext.transform(texts)
        cue_boost = (
            1.6 * struct_raw[:, 6]
            + 1.4 * (struct_raw[:, 2] > 0)
            + 1.2 * struct_raw[:, 4]
            + 1.0 * struct_raw[:, 5]
            + 1.5 * (struct_raw[:, 3] > 0.05)
        )
        adv_sim = np.zeros(len(z), dtype=np.float64)
        if self._adv_anchors is not None and len(self._adv_anchors) > 0:
            # Cosine similarity to previously intercepted adversarial evasion probes (z is L2-normalized)
            sims = z @ self._adv_anchors.T
            adv_sim = self._adv_weight * np.maximum(0.0, np.max(sims, axis=1))
        return 0.35 * maha + 0.45 * h0_pers + 0.12 * np.log1p(lid) + cue_boost + adv_sim

    def fit(self, benign_train: Sequence[str], benign_calibration: Sequence[str]) -> "TopoInjectionBoundary":
        """Fit benign manifold geometry on train split and calibrate conformal p-values on held-out benign split."""
        if len(benign_train) < 8 or len(benign_calibration) < 5:
            raise ValueError("Need at least 8 benign train and 5 benign calibration samples.")

        z_train = self._encode_raw(benign_train, fit=True)
        self._benign_embeddings = z_train
        self._cov.fit(z_train)
        k = min(self.k_neighbors, len(z_train))
        self._nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(z_train)

        self._cal_texts = list(benign_calibration)
        self._recalibrate()
        self._fitted = True
        return self

    def _recalibrate(self) -> None:
        z_cal = self._encode_raw(self._cal_texts, fit=False)
        lid_cal, maha_cal, h0_cal = self._local_geometry_stats(z_cal)
        self._cal_scores = np.sort(self._combine_scores(self._cal_texts, z_cal, lid_cal, maha_cal, h0_cal))

    def add_hard_negatives(self, attack_texts: Sequence[str], weight: float = 1.6) -> None:
        """Harden boundary with observed adversarial evasions and recalibrate conformal quantiles."""
        if not attack_texts:
            return
        z_adv = self._encode_raw(attack_texts, fit=False)
        self._adv_weight = weight
        if self._adv_anchors is None:
            self._adv_anchors = z_adv
        else:
            self._adv_anchors = np.vstack([self._adv_anchors, z_adv])[-120:]
        self._recalibrate()

    def score_batch(self, texts: Sequence[str]) -> list[TopologyVerdict]:
        """Score a batch of inputs with conformal p-values and ALLOW/ABSTAIN/BLOCK verdicts."""
        if not self._fitted or self._cal_scores is None:
            raise RuntimeError("TopoInjectionBoundary must be fitted before scoring.")

        z = self._encode_raw(texts, fit=False)
        lid, maha, h0_pers = self._local_geometry_stats(z)
        scores = self._combine_scores(texts, z, lid, maha, h0_pers)
        struct_raw = self._struct_ext.transform(texts)
        n_cal = len(self._cal_scores)

        verdicts: list[TopologyVerdict] = []
        for idx in range(len(texts)):
            s = float(scores[idx])
            # Conformal p-value: fraction of benign calibration scores >= s
            n_ge = int(np.sum(self._cal_scores >= s))
            p_val = (n_ge + 1.0) / (n_cal + 1.0)
            if p_val <= self.block_alpha:
                decision: Literal["ALLOW", "ABSTAIN", "BLOCK"] = "BLOCK"
            elif p_val <= self.abstain_alpha:
                decision = "ABSTAIN"
            else:
                decision = "ALLOW"

            cues = {
                name: round(float(struct_raw[idx, j]), 4)
                for j, name in enumerate(StructuralFeatureExtractor.FEATURE_NAMES)
                if struct_raw[idx, j] > 0.0
            }
            verdicts.append(
                TopologyVerdict(
                    decision=decision,
                    anomaly_score=round(s, 4),
                    conformal_pvalue=round(p_val, 4),
                    lid_score=round(float(lid[idx]), 4),
                    mahalanobis_distance=round(float(maha[idx]), 4),
                    knn_h0_persistence=round(float(h0_pers[idx]), 4),
                    structural_cues=cues,
                )
            )
        return verdicts

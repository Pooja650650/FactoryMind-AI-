"""Retrieval over the external maintenance knowledge base (the "R" in RAG).

Two retrieval backends, selected automatically:

1. **NVIDIA embeddings (semantic)** — when a NIM API key is configured, every
   document is embedded once with an NVIDIA retrieval embedding model
   (`nvidia/nv-embedqa-e5-v5` by default) and ranked by cosine similarity.
   Asymmetric `input_type` is used correctly: `passage` for documents,
   `query` for the search query.

2. **Local BM25 (lexical)** — the zero-credential fallback. BM25 is the standard
   lexical ranking function; it is implemented here in pure Python so the
   prototype retrieves real, relevant documents with no API key, no vector
   database and no third-party library.

The active backend is always reported in the retrieval result, so a demo can
never misrepresent which one ran.

**Production note:** at this corpus size (12 documents) an in-memory index is
correct and a vector database would be overhead. At plant scale — thousands of
manuals, SOPs and incident reports — the embedding path would be backed by a
persistent vector store with chunking and an approximate-nearest-neighbour index.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

from integrations.nvidia_client import NvidiaNIMClient

# Resolved against the repository root so the knowledge base is found regardless
# of the working directory the app or tests are launched from.
DEFAULT_KB_PATH = Path(__file__).resolve().parents[1] / "data" / "maintenance_knowledge.json"

# BM25 parameters: k1 controls term-frequency saturation, b controls length
# normalisation. These are the standard defaults from the literature.
BM25_K1 = 1.5
BM25_B = 0.75

# Very common English words carry no retrieval signal in this domain.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "with", "which", "when", "than", "then", "there", "their", "they", "but", "not", "no",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class RetrievedDocument:
    doc_id: str
    title: str
    type: str
    source: str
    score: float
    excerpt: str
    text: str
    machine_ids: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


class MaintenanceKnowledgeRetriever:
    """Loads the maintenance knowledge base and retrieves relevant documents."""

    def __init__(
        self,
        kb_path: str | Path = DEFAULT_KB_PATH,
        llm_client: Optional[NvidiaNIMClient] = None,
    ):
        self.kb_path = Path(kb_path)
        self.client = llm_client if llm_client is not None else NvidiaNIMClient()
        self.documents: List[Dict] = self._load()

        # Lexical index (always built -- it is the fallback and costs nothing).
        self._doc_tokens: List[List[str]] = [tokenize(self._indexable_text(d)) for d in self.documents]
        self._doc_freqs: List[Counter] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lengths: List[int] = [len(toks) for toks in self._doc_tokens]
        self._avg_doc_length: float = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )
        self._inverse_doc_freq: Dict[str, float] = self._build_idf()

        # Semantic index: built lazily on first use, only if NIM is configured.
        self._doc_vectors: Optional[List[List[float]]] = None
        self._embedding_failed = False
        # Model name as reported by the API response, so the backend label
        # reflects what actually produced the vectors rather than config intent.
        self._embedding_model_used: Optional[str] = None

    # ------------------------------------------------------------------ load
    def _load(self) -> List[Dict]:
        if not self.kb_path.exists():
            return []
        try:
            data = json.loads(self.kb_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        documents = data.get("documents", []) if isinstance(data, dict) else []
        return [d for d in documents if isinstance(d, dict) and d.get("text")]

    @staticmethod
    def _indexable_text(doc: Dict) -> str:
        """Title and tags are repeated so they carry extra weight in the index."""
        tags = " ".join(doc.get("tags", []))
        return f"{doc.get('title', '')} {tags} {tags} {doc.get('text', '')}"

    @property
    def document_count(self) -> int:
        return len(self.documents)

    # ------------------------------------------------------------------ bm25
    def _build_idf(self) -> Dict[str, float]:
        n_docs = len(self.documents)
        if n_docs == 0:
            return {}
        containing: Counter = Counter()
        for tokens in self._doc_tokens:
            containing.update(set(tokens))
        # Standard BM25 IDF with +1 smoothing to keep scores non-negative.
        return {
            term: math.log(1 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in containing.items()
        }

    def _bm25_scores(self, query: str) -> List[float]:
        query_terms = tokenize(query)
        scores = [0.0] * len(self.documents)
        if not query_terms or self._avg_doc_length == 0:
            return scores

        for index, freqs in enumerate(self._doc_freqs):
            length = self._doc_lengths[index]
            total = 0.0
            for term in query_terms:
                term_freq = freqs.get(term, 0)
                if term_freq == 0:
                    continue
                idf = self._inverse_doc_freq.get(term, 0.0)
                numerator = term_freq * (BM25_K1 + 1)
                denominator = term_freq + BM25_K1 * (
                    1 - BM25_B + BM25_B * length / self._avg_doc_length
                )
                total += idf * numerator / denominator
            scores[index] = total
        return scores

    # -------------------------------------------------------------- semantic
    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _ensure_doc_vectors(self) -> bool:
        """Embed the corpus once. Returns False if the semantic path is unavailable."""
        if self._embedding_failed or not self.client.is_configured() or not self.documents:
            return False
        if self._doc_vectors is not None:
            return True

        result = self.client.embed(
            [self._indexable_text(d) for d in self.documents], input_type="passage"
        )
        if not result.ok:
            self._embedding_failed = True  # do not retry on every query
            return False
        self._doc_vectors = result.vectors
        self._embedding_model_used = result.model or self.client.embedding_model
        return True

    def _semantic_scores(self, query: str) -> Optional[List[float]]:
        if not self._ensure_doc_vectors():
            return None
        query_result = self.client.embed([query], input_type="query")
        if not query_result.ok or not query_result.vectors:
            self._embedding_failed = True
            return None
        query_vector = query_result.vectors[0]
        return [self._cosine(query_vector, doc_vector) for doc_vector in self._doc_vectors]

    # ------------------------------------------------------------- retrieval
    def retrieve(
        self,
        query: str,
        machine_id: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> Dict:
        """Retrieve the most relevant knowledge-base documents for a query.

        Documents scoped to other machines are excluded; plant-wide documents
        (listing every machine) remain eligible for all of them.
        """
        if not self.documents:
            return {
                "ok": False,
                "backend": "unavailable",
                "query": query,
                "documents": [],
                "error": f"Knowledge base not found or empty at {self.kb_path}",
            }

        scores = self._semantic_scores(query)
        if scores is not None:
            backend = f"NVIDIA embeddings ({self._embedding_model_used})"
            backend_kind = "semantic"
        else:
            scores = self._bm25_scores(query)
            backend = "Local BM25 lexical ranking"
            backend_kind = "lexical"
            if self.client.is_configured() and self._embedding_failed:
                backend = "Local BM25 lexical ranking (NVIDIA embeddings unavailable, fallback applied)"

        candidates = []
        for index, document in enumerate(self.documents):
            if machine_id:
                scoped = document.get("machine_ids") or []
                if scoped and machine_id not in scoped:
                    continue
            score = scores[index]
            if score <= min_score:
                continue
            candidates.append((score, index))

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        top = candidates[:top_k]

        documents = [
            RetrievedDocument(
                doc_id=self.documents[i].get("doc_id", ""),
                title=self.documents[i].get("title", ""),
                type=self.documents[i].get("type", ""),
                source=self.documents[i].get("source", ""),
                score=round(float(score), 4),
                excerpt=self._excerpt(self.documents[i].get("text", "")),
                text=self.documents[i].get("text", ""),
                machine_ids=self.documents[i].get("machine_ids", []),
            ).to_dict()
            for score, i in top
        ]

        return {
            "ok": True,
            "backend": backend,
            "backend_kind": backend_kind,
            "query": query,
            "corpus_size": len(self.documents),
            "documents": documents,
        }

    @staticmethod
    def _excerpt(text: str, max_chars: int = 240) -> str:
        text = " ".join(text.split())
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars].rsplit(" ", 1)[0]
        return f"{cut}…"

    # ------------------------------------------------------- query building
    @staticmethod
    def build_query(monitoring_report: Dict, prior_anomaly_count: int = 0) -> str:
        """Turn a Monitoring Agent report into a natural-language retrieval query.

        Symptom words are emitted only for readings that are actually abnormal, so
        the query describes the fault rather than every sensor on the machine.
        """
        parts: List[str] = [
            f"{monitoring_report.get('machine_name', '')} {monitoring_report.get('machine_id', '')}"
        ]

        temperature = float(monitoring_report.get("temperature_c") or 0)
        vibration = float(monitoring_report.get("vibration_mm_s") or 0)
        pressure = float(monitoring_report.get("pressure_bar") or 0)

        if temperature >= 75:
            parts.append(f"overheating high temperature {temperature} C thermal cooling")
        if vibration >= 6:
            parts.append(f"high vibration {vibration} mm/s bearing alignment")
        if pressure > 7.0:
            parts.append(f"high pressure {pressure} bar blockage seal")
        elif pressure < 1.5:
            parts.append(f"low pressure {pressure} bar leak cavitation")

        if temperature >= 75 and vibration >= 6:
            parts.append("combined thermal and vibration compound failure signature")

        if prior_anomaly_count > 0:
            parts.append("repeat recurring anomaly history escalation policy")

        severity = monitoring_report.get("severity")
        if severity == "CRITICAL":
            parts.append("critical alert shutdown inspection procedure")

        if len(parts) == 1:  # nothing abnormal detected
            parts.append("normal operation routine preventive maintenance")

        return " ".join(parts)

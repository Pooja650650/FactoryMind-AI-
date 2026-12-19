"""Optional NVIDIA NIM / Nemotron integration for FactoryMind AI.

Design principle: the prototype must work with ZERO external dependencies and
ZERO credentials. This client is an *optional reasoning augmentation layer*.

- If no API key is configured -> `is_configured()` is False and every call
  returns a disabled result. Agents fall back to deterministic rule-based logic.
- If an API key IS configured -> agents additionally request a natural-language
  reasoning narrative from a Nemotron model served via NVIDIA NIM.

Safety guardrail (important for the assignment):
  The LLM NEVER decides the corrective action. Business rules remain the single
  source of truth for the action, priority and approval requirement. The model
  only produces an explanatory advisory that is shown to the human operator.
  This mirrors the NeMo Guardrails pattern of constraining model authority.

Only Python standard library is used (urllib), so `requirements.txt` stays small.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

# NVIDIA-hosted NIM endpoint (OpenAI-compatible chat completions API).
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Nemotron reasoning model. Verify the exact ID in your NIM catalog
# (https://build.nvidia.com) and override via NVIDIA_NIM_MODEL if needed.
DEFAULT_MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"

# NVIDIA retrieval embedding model, used for RAG over the maintenance knowledge base.
DEFAULT_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"

DEFAULT_TIMEOUT_SECONDS = 20


@dataclass
class LLMResult:
    ok: bool
    mode: str  # "nim" | "disabled" | "error"
    content: str
    model: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class EmbeddingResult:
    ok: bool
    mode: str  # "nim" | "disabled" | "error"
    vectors: List[List[float]]
    model: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class NvidiaNIMClient:
    """Thin client for a Nemotron reasoning model served through NVIDIA NIM."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ):
        self.api_key = api_key or os.getenv("NVIDIA_NIM_API_KEY") or os.getenv("NVIDIA_API_KEY")
        self.base_url = (base_url or os.getenv("NVIDIA_NIM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("NVIDIA_NIM_MODEL") or DEFAULT_MODEL
        self.embedding_model = (
            embedding_model or os.getenv("NVIDIA_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        )
        self.timeout = timeout

    def is_configured(self) -> bool:
        """True only when a real API key is present. Drives the fallback path."""
        return bool(self.api_key and self.api_key.strip())

    def status(self) -> Dict:
        return {
            "configured": self.is_configured(),
            "base_url": self.base_url,
            "model": self.model if self.is_configured() else None,
            "embedding_model": self.embedding_model if self.is_configured() else None,
            "mode": "NVIDIA NIM (Nemotron)" if self.is_configured() else "Local rule-based fallback",
            "retrieval_mode": (
                "NVIDIA embeddings (semantic)" if self.is_configured() else "Local BM25 (lexical)"
            ),
        }

    def reason(self, system_prompt: str, user_prompt: str, max_tokens: int = 320) -> LLMResult:
        """Request a reasoning narrative. Never raises; always returns an LLMResult."""
        if not self.is_configured():
            return LLMResult(
                ok=False,
                mode="disabled",
                content="",
                error="NVIDIA NIM not configured (no API key). Using rule-based reasoning.",
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }

        body, error = self._post("/chat/completions", payload)
        if error:
            return LLMResult(ok=False, mode="error", content="", model=self.model, error=error)

        try:
            content = (body["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            return LLMResult(
                ok=False, mode="error", content="", model=self.model, error=f"Unexpected NIM response: {exc}"
            )
        return LLMResult(ok=True, mode="nim", content=content, model=self.model)

    def embed(self, texts: List[str], input_type: str = "passage") -> EmbeddingResult:
        """Embed texts with an NVIDIA retrieval embedding model served through NIM.

        `input_type` must be "passage" when indexing documents and "query" when
        embedding a search query -- asymmetric retrieval models score far better
        when this is set correctly. Never raises; always returns an EmbeddingResult.
        """
        if not self.is_configured():
            return EmbeddingResult(
                ok=False,
                mode="disabled",
                vectors=[],
                error="NVIDIA NIM not configured (no API key). Using local lexical retrieval.",
            )
        if not texts:
            return EmbeddingResult(ok=True, mode="nim", vectors=[], model=self.embedding_model)

        payload = {
            "model": self.embedding_model,
            "input": list(texts),
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }

        body, error = self._post("/embeddings", payload)
        if error:
            return EmbeddingResult(
                ok=False, mode="error", vectors=[], model=self.embedding_model, error=error
            )

        try:
            # Sort by index: the API does not guarantee response ordering.
            items = sorted(body["data"], key=lambda d: d.get("index", 0))
            vectors = [list(item["embedding"]) for item in items]
        except (KeyError, TypeError) as exc:
            return EmbeddingResult(
                ok=False,
                mode="error",
                vectors=[],
                model=self.embedding_model,
                error=f"Unexpected embedding response: {exc}",
            )

        if len(vectors) != len(texts):
            return EmbeddingResult(
                ok=False,
                mode="error",
                vectors=[],
                model=self.embedding_model,
                error=f"Embedding count mismatch: got {len(vectors)} for {len(texts)} inputs",
            )
        return EmbeddingResult(ok=True, mode="nim", vectors=vectors, model=self.embedding_model)

    # ------------------------------------------------------------------ http
    def _post(self, path: str, payload: Dict):
        """POST JSON to the NIM API. Returns (body, error_message); never raises."""
        request = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8")), None
        except urllib.error.HTTPError as exc:
            return None, f"NIM HTTP {exc.code}: {exc.reason}"
        except urllib.error.URLError as exc:
            return None, f"NIM connection error: {exc.reason}"
        except (ValueError, TimeoutError) as exc:
            return None, f"NIM response error: {exc}"


def get_default_client() -> NvidiaNIMClient:
    """Convenience factory used by agents."""
    return NvidiaNIMClient()

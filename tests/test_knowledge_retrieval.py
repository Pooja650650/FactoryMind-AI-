"""Tests for the maintenance knowledge base and RAG retrieval layer."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.workflow import FactoryMindWorkflow
from integrations.nvidia_client import NvidiaNIMClient
from knowledge.retriever import MaintenanceKnowledgeRetriever, tokenize

KB_PATH = ROOT / "data" / "maintenance_knowledge.json"


def _retriever(**kwargs) -> MaintenanceKnowledgeRetriever:
    return MaintenanceKnowledgeRetriever(kb_path=KB_PATH, **kwargs)


def _workflow(tmp_path, seed=5):
    return FactoryMindWorkflow(
        history_path=tmp_path / "history.json",
        seed=seed,
        usd_path=tmp_path / "factory_scene.usda",
    )


# ------------------------------------------------------------ knowledge base
def test_knowledge_base_is_valid_and_well_formed():
    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    documents = data["documents"]

    assert len(documents) >= 10
    doc_ids = [d["doc_id"] for d in documents]
    assert len(doc_ids) == len(set(doc_ids)), "document ids must be unique"

    for doc in documents:
        assert doc["type"] in {"manual", "sop", "incident"}
        assert doc["text"] and doc["title"] and doc["source"]
        assert doc["machine_ids"] and doc["tags"]


def test_tokenizer_strips_stopwords_and_punctuation():
    tokens = tokenize("The motor is overheating at 95 C, and the bearing failed!")
    assert "motor" in tokens
    assert "overheating" in tokens
    assert "95" in tokens
    assert "the" not in tokens
    assert "and" not in tokens


# -------------------------------------------------------------- retrieval
def test_retrieval_returns_symptom_relevant_documents():
    result = _retriever().retrieve("motor overheating high temperature cooling", machine_id="M-01")

    assert result["ok"] is True
    assert result["backend_kind"] == "lexical"  # no API key in the test environment
    assert len(result["documents"]) > 0

    returned = {d["doc_id"] for d in result["documents"]}
    # The overheating triage SOP and the repeated-overheating incident are the
    # documents a maintenance engineer would actually want here.
    assert "SOP-THERM-02" in returned or "INC-2024-0312" in returned


def test_retrieval_is_scoped_to_the_machine():
    """A conveyor fault must not surface motor-only documentation."""
    result = _retriever().retrieve("high vibration bearing", machine_id="M-03")

    for doc in result["documents"]:
        machine_ids = doc["machine_ids"]
        assert "M-03" in machine_ids, f"{doc['doc_id']} is not scoped to M-03"

    returned = {d["doc_id"] for d in result["documents"]}
    assert "MAN-M01-VIB" not in returned  # motor-only manual
    assert "MAN-M02-PRES" not in returned  # pump-only manual


def test_retrieval_discriminates_between_fault_types():
    retriever = _retriever()
    thermal = retriever.retrieve("overheating high temperature thermal", machine_id="M-01")
    pressure = retriever.retrieve("high pressure blockage seal rupture", machine_id="M-02")

    thermal_ids = {d["doc_id"] for d in thermal["documents"]}
    pressure_ids = {d["doc_id"] for d in pressure["documents"]}

    assert thermal_ids != pressure_ids
    assert "MAN-M02-PRES" in pressure_ids


def test_results_are_ranked_by_descending_score():
    result = _retriever().retrieve("motor overheating bearing vibration", machine_id="M-01")
    scores = [d["score"] for d in result["documents"]]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_top_k_limits_results():
    result = _retriever().retrieve("maintenance inspection", top_k=2)
    assert len(result["documents"]) <= 2


def test_missing_knowledge_base_degrades_gracefully(tmp_path):
    retriever = MaintenanceKnowledgeRetriever(kb_path=tmp_path / "does_not_exist.json")
    result = retriever.retrieve("motor overheating")

    assert result["ok"] is False
    assert result["backend"] == "unavailable"
    assert result["documents"] == []


# ---------------------------------------------------------- query building
def test_query_includes_only_abnormal_symptoms():
    retriever = _retriever()

    hot = retriever.build_query(
        {
            "machine_id": "M-01",
            "machine_name": "Industrial Motor",
            "temperature_c": 95.0,
            "vibration_mm_s": 2.0,
            "pressure_bar": 3.0,
            "severity": "CRITICAL",
        }
    )
    assert "overheating" in hot
    assert "vibration" not in hot  # vibration was normal
    assert "shutdown" in hot  # severity is critical

    normal = retriever.build_query(
        {
            "machine_id": "M-02",
            "machine_name": "Cooling Pump",
            "temperature_c": 60.0,
            "vibration_mm_s": 2.0,
            "pressure_bar": 3.0,
            "severity": "NORMAL",
        }
    )
    assert "overheating" not in normal
    assert "normal operation" in normal


def test_query_flags_compound_and_repeat_signatures():
    query = _retriever().build_query(
        {
            "machine_id": "M-01",
            "machine_name": "Industrial Motor",
            "temperature_c": 92.0,
            "vibration_mm_s": 7.5,
            "pressure_bar": 3.0,
            "severity": "CRITICAL",
        },
        prior_anomaly_count=2,
    )
    assert "compound failure signature" in query
    assert "repeat" in query


# ------------------------------------------------- integration with agents
def test_predictive_agent_attaches_knowledge_to_its_report(tmp_path):
    wf = _workflow(tmp_path)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    prediction = result["prediction_report"]

    assert len(prediction["knowledge_sources"]) > 0
    assert prediction["knowledge_backend"].startswith("Local BM25")
    assert len(prediction["knowledge_insights"]) == len(prediction["knowledge_sources"])
    assert any("knowledge-base document" in r for r in prediction["rationale"])


def test_retrieved_knowledge_reaches_the_decision_agent_prompt(tmp_path):
    """The Decision Agent must ground its reasoning prompt in retrieved docs."""
    from agents.decision_agent import DecisionMakingAgent

    wf = _workflow(tmp_path)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")

    prompt = DecisionMakingAgent._build_reasoning_prompt(
        result["monitoring_report"], result["prediction_report"], "Stop machine and inspect"
    )
    assert "Retrieved maintenance documentation:" in prompt
    first_doc = result["prediction_report"]["knowledge_sources"][0]["doc_id"]
    assert first_doc in prompt


def test_rag_does_not_alter_the_rule_based_action(tmp_path):
    """Retrieval is advisory evidence; it must not change the safety decision."""
    wf = _workflow(tmp_path)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")

    assert result["decision_report"]["recommended_action"] == "STOP_MACHINE_AND_INSPECT"
    assert result["decision_report"]["approval_required"] is True
    assert result["orchestration_report"]["workflow_status"] == "AWAITING_HUMAN_APPROVAL"


# ------------------------------------------- NVIDIA embedding path behaviour
def test_embed_is_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    outcome = NvidiaNIMClient().embed(["some text"])
    assert outcome.ok is False
    assert outcome.mode == "disabled"
    assert outcome.vectors == []


def test_semantic_path_used_when_embeddings_succeed():
    """With a stub embedding backend the retriever must switch to semantic ranking."""

    class StubClient(NvidiaNIMClient):
        def __init__(self):
            super().__init__(api_key="stub-key")
            self.calls = []

        def embed(self, texts, input_type="passage"):
            from integrations.nvidia_client import EmbeddingResult

            self.calls.append(input_type)
            # Deterministic toy embedding: [overheat-ness, vibration-ness, pressure-ness]
            vectors = []
            for text in texts:
                lowered = text.lower()
                vectors.append(
                    [
                        float(lowered.count("temperature") + lowered.count("overheating")),
                        float(lowered.count("vibration") + lowered.count("bearing")),
                        float(lowered.count("pressure") + lowered.count("cavitation")),
                    ]
                )
            return EmbeddingResult(ok=True, mode="nim", vectors=vectors, model="stub-embed")

    stub = StubClient()
    retriever = _retriever(llm_client=stub)
    result = retriever.retrieve("pressure cavitation pressure", machine_id="M-02")

    assert result["backend_kind"] == "semantic"
    assert "stub-embed" in result["backend"]
    assert "passage" in stub.calls and "query" in stub.calls
    assert "MAN-M02-PRES" in {d["doc_id"] for d in result["documents"]}


def test_falls_back_to_lexical_when_embeddings_fail():
    """An embedding outage must degrade to BM25, not break retrieval."""

    class FailingClient(NvidiaNIMClient):
        def __init__(self):
            super().__init__(api_key="stub-key")
            self.embed_calls = 0

        def embed(self, texts, input_type="passage"):
            from integrations.nvidia_client import EmbeddingResult

            self.embed_calls += 1
            return EmbeddingResult(
                ok=False, mode="error", vectors=[], model="stub-embed", error="simulated outage"
            )

    failing = FailingClient()
    retriever = _retriever(llm_client=failing)

    result = retriever.retrieve("motor overheating", machine_id="M-01")
    assert result["ok"] is True
    assert result["backend_kind"] == "lexical"
    assert "fallback applied" in result["backend"]
    assert len(result["documents"]) > 0

    # The failure is remembered, so a second query does not retry the outage.
    retriever.retrieve("motor overheating again", machine_id="M-01")
    assert failing.embed_calls == 1

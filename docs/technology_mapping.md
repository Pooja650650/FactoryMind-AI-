# NVIDIA Technology Mapping — FactoryMind AI

This document maps NVIDIA technologies mentioned in the internship challenge to the FactoryMind AI prototype.

> **Honesty note:** The current prototype is a local Python/Streamlit simulation with rule-based multi-agent logic. Each entry below states its **implementation status** explicitly. Nothing is claimed as "live-integrated" unless it genuinely runs.

## Status summary

| Technology | Status in this repository |
|---|---|
| NVIDIA NIM | **Client implemented**, activates when an API key is configured; graceful rule-based fallback otherwise |
| NVIDIA Nemotron | **Reached through the NIM client** as the reasoning model; advisory-only by design |
| OpenUSD | **Fully implemented** — generates a real, parseable `.usda` stage from agent state |
| NVIDIA Omniverse | **Consumption-ready** — the generated USD stage opens in Omniverse; no live Nucleus sync |
| NVIDIA Embedding Models | **RAG implemented** — embedding client + knowledge base; semantic ranking with a key, BM25 lexical ranking without |
| NVIDIA NeMo | Not implemented — equivalent orchestration/guardrail patterns written in plain Python |
| NVIDIA Isaac Sim | Not implemented (optional) |

## 1) NVIDIA NIM (Inference Microservices)
**Role in target system:** Deploy and serve AI models used by agents as scalable APIs.

**Where it fits:**
- **Predictive Intelligence Agent:** hosts a failure-prediction model or LLM endpoint for risk analysis.
- **Decision-Making Agent:** hosts a reasoning model endpoint for action recommendations.
- **Benefits:** containerized deployment, optimized inference, standard API interface.

**Prototype status: IMPLEMENTED (optional at runtime).** `integrations/nvidia_client.py` is a working client for NVIDIA's OpenAI-compatible NIM endpoint (`https://integrate.api.nvidia.com/v1/chat/completions`), built on the Python standard library so it adds no dependency.

- Set `NVIDIA_NIM_API_KEY` → the Decision-Making Agent calls a Nemotron model via NIM and attaches a reasoning advisory to its report.
- Leave it unset → `is_configured()` returns `False`, every call returns a disabled result, and the agent falls back to deterministic rules.
- The dashboard sidebar shows which mode is active, so a demo never misrepresents the backend.
- Network failures, HTTP errors and malformed responses are all caught and degrade to the fallback; the client never raises.

Covered by `tests/test_digital_twin.py::test_decision_agent_falls_back_without_nim_credentials` and `::test_nim_client_reports_configured_state`.

## 2) NVIDIA NeMo
**Role in target system:** Agent development, orchestration patterns, guardrails, and evaluation.

**Where it fits:**
- Define agent roles/prompts/tools.
- Add guardrails (e.g., never execute critical shutdown without human approval).
- Evaluate agent responses against test scenarios.
- Coordinate multi-agent workflows.

**Prototype status: NOT IMPLEMENTED (patterns reproduced in plain Python).** `OrchestrationAgent` performs the sequential agent coordination, the rule engine enforces the guardrail that no critical action executes without human approval, and `tests/` provides the evaluation harness. NeMo would replace this hand-rolled layer with a supported framework once the agent count and tool surface grow.

## 3) NVIDIA Nemotron
**Role in target system:** Reasoning/LLM model for decision support.

**Where it fits:**
- **Decision-Making Agent:** consumes monitoring + prediction context and generates explainable recommendations.
- Example prompt context: sensor readings, anomaly report, risk score, maintenance history, safety rules.
- Can produce structured JSON recommendations.

**Prototype status: REACHABLE via the NIM client (needs credentials to actually run).** The Decision-Making Agent builds a structured prompt from the monitoring report, prediction report and the machine's anomaly memory, then requests a 3-point engineering rationale.

**Critical design decision — the model has no authority.** The deterministic rule engine selects the action, priority and approval requirement *before* the model is called, and the system prompt instructs the model that it must not change that decision. Nemotron only explains the reasoning to the human operator. This is the guardrail pattern NeMo Guardrails would formalise, and it means a model outage, hallucination or prompt-injection attempt cannot alter a factory safety action.

Default model: `nvidia/llama-3.3-nemotron-super-49b-v1` (override with `NVIDIA_NIM_MODEL`; verify the exact ID in your build.nvidia.com catalog).

## 4) NVIDIA Embedding Models (RAG)
**Role in target system:** Knowledge retrieval for maintenance manuals, SOPs, and historical incidents.

**Where it fits:**
- **Predictive Intelligence Agent:** retrieves similar past failures ("motor overheating at >90°C with high vibration").
- **Decision-Making Agent:** retrieves SOPs for shutdown/inspection procedures.
- Vector store stores embeddings of manuals/logs; agent queries before recommending action.

**Prototype status: RAG PIPELINE IMPLEMENTED (semantic ranking needs credentials).**

**The knowledge base** (`data/maintenance_knowledge.json`) is a 12-document corpus of external knowledge sources — OEM manual excerpts, plant SOPs and historical incident reports — each tagged with the machines it applies to.

**The retrieval layer** (`knowledge/retriever.py`) has two backends and reports which one ran:

| Backend | When | How |
|---|---|---|
| NVIDIA embeddings (semantic) | API key configured | Corpus embedded once with `nvidia/nv-embedqa-e5-v5` via the NIM `/embeddings` endpoint, ranked by cosine similarity. Asymmetric `input_type` is set correctly: `passage` for documents, `query` for the search query. |
| Local BM25 (lexical) | No key, or embedding outage | BM25 ranking implemented in pure Python — no vector DB, no third-party library, no credentials. |

**How it is used.** The Monitoring Agent's report is converted into a natural-language query by `build_query()`, which emits symptom terms **only for readings that are actually abnormal**, plus markers for compound (heat + vibration) and repeat-fault signatures. Results are scoped to the machine, so a conveyor fault never surfaces motor-only documentation. Retrieved documents are attached to the Predictive Agent's report as `knowledge_sources`, raise its confidence, and are injected into the Decision Agent's Nemotron prompt with instructions to cite document ids.

**Retrieval quality, measured (BM25 backend, no credentials):**

| Fault | Top retrieved documents |
|---|---|
| M-01 overheat | `SOP-THERM-02` Overheating Triage Checklist · `INC-2024-0312` Winding failure after *repeated* overheating |
| M-03 vibration | `INC-2025-0204` Conveyor mistracking misdiagnosed as bearing fault · `MAN-M03-CONV` Drive roller & tracking faults |
| M-02 pressure | `INC-2024-0729` Pump seal rupture from downstream blockage · `MAN-M02-PRES` Pressure envelope & cavitation |
| M-01 repeat (heat + vibration) | `INC-2024-0518` Bearing seizure from *combined* heat and vibration · `KB-PRED-WINDOW` Repeat-fault escalation policy |

**Guardrail.** Retrieved knowledge is evidence shown to the operator and context for the reasoning model. It does **not** alter the rule engine's action — asserted by `test_rag_does_not_alter_the_rule_based_action`.

**Production evolution.** At 12 documents an in-memory index is the correct engineering choice and a vector database would be pure overhead. At plant scale — thousands of manuals and incident reports — the embedding path would be backed by a persistent vector store with document chunking and an approximate-nearest-neighbour index.

**Separately, contextual memory:** the Predictive Agent also queries the event history for prior anomalies on the *same* machine, raising the risk score and surfacing the previous diagnosis (`memory_context`). That is exact-match recall over structured events, distinct from the document retrieval above.

## 5) NVIDIA Omniverse
**Role in target system:** 3D digital twin of the factory.

**Where it fits:**
- Visualize machines (M-01 Motor, M-02 Pump, M-03 Conveyor) in a 3D scene.
- Change machine color/state when anomalies occur (green/yellow/red).
- Display alert overlays and maintenance markers.
- Reflect real/simulated operational state.

**Prototype status: CONSUMPTION-READY, NOT LIVE-SYNCED.** The prototype produces a valid OpenUSD stage that Omniverse can open directly, so the agent-detected event *is* representable in the twin today. What is **not** built is a live Nucleus connection — the scene is re-exported per request rather than streamed. A 2D status view in the dashboard mirrors the same state for demo purposes.

## 6) OpenUSD
**Role in target system:** Interoperable scene representation for the digital twin.

**Where it fits:**
- Represent factory assets (machines, lines, sensors) as USD prims.
- Store properties like `temperature`, `severity`, `status`.
- Update USD scene when Orchestration Agent emits an event.
- Enables interoperability across Omniverse tools/simulators.

**Prototype status: FULLY IMPLEMENTED.** `digital_twin/usd_exporter.py` writes a real `.usda` stage (committed sample: `digital_twin/factory_scene.usda`).

What the generated stage contains:
- `/Factory` assembly with a floor mesh and a distant light.
- Machines grouped under `ProductionLine_A` / `ProductionLine_B` Xforms, positioned in metres.
- Each machine prim carries agent output as USD attributes: `factorymind:severity`, `factorymind:failureRisk`, `factorymind:riskScore`, `factorymind:temperatureC`, `factorymind:recommendedAction`, `factorymind:workflowStatus`, `factorymind:approvalStatus`, `factorymind:lastEventId`, `factorymind:alertActive`.
- `primvars:displayColor` encodes severity: green = NORMAL, amber = WARNING, red = CRITICAL.
- An `AlertBeacon` sphere prim is authored **only** for machines an agent actually flagged, so the twin reflects the orchestration outcome rather than a static layout.

Verified against the real Pixar USD runtime: `tests/test_digital_twin.py::test_generated_usda_is_parseable_by_openusd` opens the file with `pxr.Usd.Stage`, traverses the prims and asserts the attribute values (skipped automatically if `usd-core` is not installed). Because `.usda` is plain text, generation needs no Omniverse install and no third-party library.

## 7) NVIDIA Isaac Sim (Optional)
**Role in target system:** Robotics and production-line simulation.

**Where it fits:**
- Simulate robotic arms/conveyor behavior.
- Generate synthetic sensor/failure scenarios for training/testing agents.
- Validate corrective actions in simulation before real-world execution.

**Prototype status:** Not implemented (optional).

## Proposed Production Data Flow
```text
Simulated/Real Sensors
        |
        v
Monitoring Agent -----> anomaly event
        |                     |
        v                     v
Predictive Agent (NIM/Nemotron optional) ---> RAG (Embedding Models + manuals/history)
        |
        v
Decision Agent (Nemotron/NIM optional, NeMo guardrails)
        |
        v
Orchestration Agent (NeMo workflow/evaluation)
        |                     \
        v                      v
Human Approval (UI)      Event/State Update
        |                      |
        v                      v
Simulated/Approved Action   OpenUSD Scene Update -> NVIDIA Omniverse Digital Twin
```

## What is actually implemented in this prototype
- 4 collaborating Python agents with structured, typed message passing.
- Simulated sensor data for 3 machines (normal + three fault types).
- Rule-based anomaly detection, risk scoring, and decision rules.
- **Contextual memory:** per-machine anomaly recall that adjusts risk and surfaces prior diagnoses.
- **RAG over an external knowledge base:** 12 manual/SOP/incident documents, symptom-driven query construction, machine-scoped retrieval, NVIDIA-embedding semantic ranking with a BM25 lexical fallback.
- **NVIDIA NIM client** with Nemotron reasoning advisory and automatic rule-based fallback.
- **OpenUSD export** producing a real, runtime-validated `.usda` digital-twin stage with severity colouring and conditional alert beacons.
- Human approval gate for critical simulated shutdown, with audit log.
- Event history logging (JSON).
- Streamlit dashboard: gauges, agent reports, approval controls, USD export + download, history table.
- 29 automated tests covering normal/critical flow, approval, rejection, memory scoping, retrieval relevance and machine scoping, USD structure, USD runtime validity, and both NIM fallback paths.

## What is deliberately NOT implemented
- No real machine control — every action is simulated.
- No live Omniverse Nucleus sync (file export only).
- No persistent vector database (in-memory index; appropriate at this corpus size).
- No NeMo framework dependency.
- No Isaac Sim robotics simulation.

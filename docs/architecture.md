# FactoryMind AI — Architecture

## High-Level Architecture

**Legend:** solid borders = implemented and tested in this repository · dashed borders = proposed production integration, not built.

```mermaid
flowchart LR
    subgraph Factory["🏭 Smart Factory Simulation"]
        direction TB
        S1["M-01 Industrial Motor"]
        S2["M-02 Cooling Pump"]
        S3["M-03 Conveyor Belt"]
        SIM["Factory Simulator<br/>temperature · vibration · pressure<br/>normal + 3 fault types"]
        S1 --> SIM
        S2 --> SIM
        S3 --> SIM
    end

    subgraph Agents["🤖 Multi-Agent Orchestration Layer (Python)"]
        MA["1 · Monitoring Agent<br/>threshold checks<br/>anomaly + severity"]
        PA["2 · Predictive Intelligence Agent<br/>risk score · probable cause<br/>contextual memory · RAG"]
        DA["3 · Decision-Making Agent<br/>business rules<br/>action · priority · approval gate"]
        OA["4 · Execution &amp; Orchestration Agent<br/>coordinates agents · alerts<br/>approval state · audit log"]
        MA -->|"anomaly report"| PA
        PA -->|"prediction report"| DA
        DA -->|"decision report"| OA
    end

    subgraph Knowledge["📚 State &amp; Knowledge"]
        LOG[("Event History<br/>JSON")]
        KB[("Maintenance Knowledge Base<br/>12 manuals · SOPs · incidents")]
        RET["Retriever<br/>BM25 lexical ranking"]
    end

    subgraph Human["👤 Human-in-the-Loop"]
        AP["Operator<br/>Approve / Reject<br/>critical actions only"]
    end

    subgraph UI["🖥️ User Interface"]
        ST["Streamlit Dashboard<br/>gauges · agent reports<br/>approval · history · USD export"]
    end

    subgraph Twin["🧊 Digital Twin"]
        USD["OpenUSD Exporter<br/>factory_scene.usda<br/>severity colours + alert beacons"]
        OV["NVIDIA Omniverse<br/>3D digital twin"]
    end

    subgraph NV["🟩 NVIDIA AI Infrastructure"]
        NIM["NVIDIA NIM<br/>model serving endpoint"]
        NEMOTRON["NVIDIA Nemotron<br/>reasoning advisory"]
        EMB["NVIDIA Embedding Models<br/>semantic retrieval"]
        NEMO["NVIDIA NeMo<br/>orchestration · guardrails · eval"]
        ISAAC["NVIDIA Isaac Sim<br/>robotics simulation"]
    end

    SIM -->|"sensor reading"| MA
    OA -->|"alert + workflow status"| ST
    ST -->|"simulate fault / run"| SIM
    ST -->|"approve / reject"| AP
    AP -->|"human decision"| OA
    OA <-->|"read / append"| LOG
    LOG -->|"prior anomalies"| PA
    PA -->|"symptom query"| RET
    RET -->|"top-k documents"| PA
    KB --> RET
    OA -->|"factory state"| USD
    USD -->|"open .usda"| OV
    ST -->|"export scene"| USD

    DA -->|"advisory request<br/>(optional, key-gated)"| NIM
    NIM --> NEMOTRON
    RET -->|"embed corpus + query<br/>(optional, key-gated)"| NIM
    NIM --> EMB

    OA -.->|"not built"| NEMO
    SIM -.->|"not built"| ISAAC
    USD -.->|"no live Nucleus sync"| OV

    classDef built fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
    classDef optional fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
    classDef notbuilt fill:#fafafa,stroke:#9e9e9e,stroke-width:1.5px,stroke-dasharray:6 4,color:#616161
    classDef human fill:#fff8e1,stroke:#f57c00,stroke-width:2px,color:#e65100

    class S1,S2,S3,SIM,MA,PA,DA,OA,LOG,KB,RET,ST,USD built
    class NIM,NEMOTRON,EMB optional
    class NEMO,ISAAC,OV notbuilt
    class AP human
```

| Style | Meaning |
|---|---|
| 🟢 Green | Implemented and covered by tests — runs with no credentials |
| 🔵 Blue | Implemented client, **activates only when a NIM API key is set**; automatic fallback otherwise |
| ⬜ Grey dashed | Not built — documented integration point only |
| 🟡 Amber | Human decision gate |

## Component Responsibilities

| Component | Module | Responsibility |
|---|---|---|
| Factory Simulator | `simulation/factory_simulator.py` | Generates normal and abnormal sensor readings for 3 machines across 3 fault types |
| Monitoring Agent | `agents/monitoring_agent.py` | Threshold checks on temperature/vibration/pressure; emits anomaly flag, severity and issue list |
| Predictive Intelligence Agent | `agents/predictive_agent.py` | Risk score and probable cause; recalls prior anomalies for the same machine; retrieves supporting documentation |
| Decision-Making Agent | `agents/decision_agent.py` | Applies business rules to select action, priority and approval requirement; optionally requests a Nemotron advisory |
| Orchestration Agent | `agents/orchestration_agent.py` | Runs the agent sequence, manages approval state, writes the audit log, simulates execution |
| Knowledge Retriever | `knowledge/retriever.py` | Builds a symptom query, retrieves machine-scoped documents via NVIDIA embeddings or BM25 |
| NVIDIA NIM Client | `integrations/nvidia_client.py` | Chat and embedding calls to NIM; reports configured state; never raises |
| OpenUSD Exporter | `digital_twin/usd_exporter.py` | Translates factory state into a `.usda` stage with severity colours and conditional alert beacons |
| Streamlit Dashboard | `dashboard/app.py` | Gauges, agent reports, retrieved knowledge, approval controls, history, USD export |
| Event History | `data/event_history.json` | Append-only workflow record used for audit and contextual memory |
| Knowledge Base | `data/maintenance_knowledge.json` | 12 manuals, SOPs and incident reports — the external knowledge source for RAG |

## Design Notes

**Modular agents.** Each agent is a separate class with a single responsibility and a typed
dataclass output. Agents can be tested, replaced or relocated behind an API independently.

**Real collaboration, not four names for one LLM.** The Monitoring Agent's report is the
Predictive Agent's input; both feed the Decision Agent; all three feed the Orchestration Agent.
Each stage consumes the previous stage's structured output.

**Deterministic core, advisory intelligence.** Business rules select the corrective action
*before* any model is called, and the system prompt forbids the model from changing it. A model
outage, hallucination or prompt-injection attempt cannot alter a factory safety action. Retrieved
documents are evidence shown to the operator, not authority.

**Graceful degradation by design.** Every external dependency has a local fallback: NIM reasoning
falls back to rules, NVIDIA embeddings fall back to BM25, a missing knowledge base returns an
empty result rather than an exception. The system runs fully with no credentials and no GPU, and
the dashboard always reports which backend is live.

**Human-in-the-loop.** Critical shutdown requires explicit approval and is recorded with the
reviewer's name in the audit log. The gate cannot be bypassed by any agent.

**Safe prototype.** No real hardware control. Every action is simulated.

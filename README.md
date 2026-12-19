# 🏭 FactoryMind AI

**An Agentic AI Orchestration System for an Intelligent Smart Factory**
*Internship Technical Challenge — Agentic AI · Multi-Agent Orchestration · NVIDIA AI Infrastructure · Digital Twins*

### 🚀 [**Try the live demo →**](https://factorymind-ai.streamlit.app/)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://factorymind-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-29%20passing-2e7d32)](tests/)
[![OpenUSD](https://img.shields.io/badge/OpenUSD-validated-76b900)](digital_twin/)

No installation required — open the link, pick a machine, and click **Run Agent Workflow**.
*(Free-tier apps sleep when idle; the first load may take ~30 seconds to wake.)*

Four specialized AI agents collaborate to detect abnormal machine conditions, assess failure
risk against retrieved maintenance knowledge, recommend corrective action under business rules,
and coordinate a response that **cannot execute a critical shutdown without human approval** —
with the resulting factory state exported as an OpenUSD digital twin for NVIDIA Omniverse.

```
Sensor anomaly → Monitoring → Predictive (+ memory + RAG) → Decision → Orchestration → Human approval → OpenUSD twin
```

**Runs with no credentials, no GPU and no NVIDIA account.** Optional NVIDIA NIM integration
upgrades reasoning and retrieval when an API key is present, and degrades gracefully when it is not.

---

## Honest implementation status

This project does not claim integrations it does not have.

| Capability | Status |
|---|---|
| Four collaborating agents with structured message passing | ✅ Implemented |
| Human-in-the-loop approval gate with audit log | ✅ Implemented |
| Contextual memory (per-machine anomaly recall) | ✅ Implemented |
| RAG over an external maintenance knowledge base | ✅ Implemented |
| **OpenUSD** digital-twin export | ✅ Implemented — validated against the Pixar USD runtime |
| **NVIDIA NIM** client (reasoning + embeddings) | ✅ Implemented — activates with an API key, falls back without |
| **NVIDIA Nemotron** reasoning advisory | ✅ Reachable via NIM — advisory only, cannot change decisions |
| **NVIDIA Embedding Models** semantic retrieval | ✅ Implemented — BM25 lexical fallback without a key |


**29 automated tests** cover the workflow, approval and rejection paths, memory scoping,
retrieval relevance, USD structure and runtime validity, and both NIM fallback paths.

---

## The problem

A conventional monitoring system raises one alert: *"Machine temperature high."* An operator
then has to work out whether it matters, what is likely failing, what to do, and whether it has
happened before.

FactoryMind AI distributes that reasoning across four agents that each own one decision and
hand their structured output to the next:

| # | Agent | Owns the question | Produces |
|---|---|---|---|
| 1 | **Monitoring** | *Is anything abnormal?* | Anomaly flag, severity, issue list |
| 2 | **Predictive Intelligence** | *What is failing, and how urgently?* | Risk score, probable cause, prior history, supporting documents |
| 3 | **Decision-Making** | *What should we do about it?* | Action, priority, approval requirement |
| 4 | **Execution & Orchestration** | *How do we carry it out safely?* | Workflow status, alert, approval gate, audit log |

---

## Architecture

![Architecture](docs/diagrams/architecture.png)

Source: [`docs/architecture.md`](docs/architecture.md) · Green = implemented · Blue = key-gated
NVIDIA integration · Grey dashed = documented but not built.

## Workflow

The six steps required by the brief, including the approval gate and both of its outcomes:

![Workflow](docs/diagrams/workflow.png)

## Agent communication sequence

How the agents actually exchange information — note that the rule engine selects the action
*before* the optional Nemotron advisory is requested:

![Sequence](docs/diagrams/sequence.png)

Source: [`docs/workflow.md`](docs/workflow.md)

> **Diagrams are generated from the Markdown sources**, so they cannot drift from the documentation.
> Regenerate them with:
> ```powershell
> npm install @mermaid-js/mermaid-cli
> node docs/render_diagrams.mjs
> ```
> Rendering is fully local (headless Chromium) — nothing is sent to an external diagram service.

---

## Quick Start

**Fastest route:** use the [live demo](https://factorymind-ai.streamlit.app/) — nothing to install.

To run it locally (Windows / PowerShell):

```powershell
cd C:\projects\FactoryMind.AI
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

The dashboard opens at <http://localhost:8501>. A virtual environment is recommended but not
required — the project depends only on `streamlit`, `pandas`, `plotly` and `pytest`.

If `streamlit` is not on your PATH, use `python -m streamlit run dashboard/app.py`.

### Run the tests

```powershell
python -m pytest -q
```

---

## Demo flow

1. Pick a machine in the sidebar — **M-01** Industrial Motor, **M-02** Cooling Pump, or **M-03** Conveyor Belt.
2. Leave **Simulate abnormal condition** on, choose a fault type (`overheat` / `vibration` / `pressure`).
3. Click **Run Agent Workflow** and watch the four agent reports populate in sequence.
4. Open the **📚 Retrieved maintenance knowledge** panel — the manuals, SOPs and past incidents
   the Predictive Agent pulled for this specific symptom pattern.
5. On a critical alert the workflow halts at `AWAITING_HUMAN_APPROVAL`. Click **Approve** or
   **Reject**; both outcomes are recorded with the reviewer's name.
6. **Run the same machine and fault again.** The 🧠 contextual memory banner appears, the risk
   score rises, and retrieval switches to the *repeat-fault* incident report and escalation policy.
7. Click **Export OpenUSD Scene**, then preview or download the generated `.usda` stage.
8. Review the event history table at the bottom.

> Step 6 is the strongest moment in a demo: the system responds differently to an identical
> fault because it remembers the first one.

Screenshots: [`docs/screenshots/`](docs/screenshots/)

---

## What makes this a multi-agent system

The brief warns against "connecting an LLM to an API" and calling it agentic. Three things
distinguish this implementation:

**Each agent owns a decision and a data contract.** Agents are separate classes returning typed
dataclasses. The Monitoring report *is* the Predictive Agent's input; the Predictive report
*is* part of the Decision Agent's input. Remove any agent and the chain breaks — they are not
four prompts wrapped around one model.

**The deterministic core holds authority; intelligence is advisory.** Business rules select the
action, priority and approval requirement **before** any model is called, and the system prompt
explicitly forbids the model from changing it. A model outage, hallucination or prompt-injection
attempt cannot alter a factory safety action. Retrieved documents are evidence shown to the
operator, never authority. This is the guardrail pattern NVIDIA NeMo Guardrails formalises,
asserted here by `test_rag_does_not_alter_the_rule_based_action`.

**Every external dependency degrades gracefully.** NIM reasoning falls back to rules, NVIDIA
embeddings fall back to BM25, a missing knowledge base returns an empty result instead of an
exception, and the dashboard always reports which backend is actually live — so a demo can never
misrepresent itself.

---

## 🧊 OpenUSD Digital Twin

`digital_twin/usd_exporter.py` translates agent output into a real OpenUSD stage
(sample committed at `digital_twin/factory_scene.usda`).

- Machines are grouped under production-line `Xform`s and positioned in metres.
- Each machine prim carries agent state as USD attributes: `factorymind:severity`,
  `factorymind:failureRisk`, `factorymind:riskScore`, `factorymind:recommendedAction`,
  `factorymind:workflowStatus`, `factorymind:approvalStatus`, `factorymind:alertActive`.
- `primvars:displayColor` encodes severity — green / amber / red.
- An `AlertBeacon` sphere is authored **only** for machines an agent actually flagged, so the
  twin reflects the orchestration outcome rather than a static layout.

Open the file in **NVIDIA Omniverse**, `usdview`, Isaac Sim, or any USD-aware tool. Because
`.usda` is a plain-text format, generating it needs no Omniverse installation and no
third-party library.

Optional — validate against the real Pixar USD runtime:

```powershell
python -m pip install usd-core     # optional dev dependency, not needed to run the app
python -m pytest tests/test_digital_twin.py -q
```

Without `usd-core` the runtime-validation test skips automatically; every other test still runs.

---

## 📚 RAG — Maintenance Knowledge Base

The Predictive Intelligence Agent retrieves from `data/maintenance_knowledge.json`: 12 external
knowledge sources comprising OEM manual excerpts, plant SOPs and historical incident reports.

The Monitoring report is converted into a search query naming **only the symptoms that are
actually abnormal**, plus markers for compound (heat + vibration) and repeat-fault signatures.
Retrieval is scoped to the machine, so a conveyor fault never returns motor-only documentation.

Measured retrieval with no credentials (BM25 backend):

| Fault | Top documents retrieved |
|---|---|
| M-01 overheat | Overheating Triage Checklist · *Winding failure after repeated overheating* |
| M-03 vibration | *Conveyor mistracking misdiagnosed as bearing fault* · Drive roller & tracking faults |
| M-02 pressure | *Pump seal rupture from downstream blockage* · Pressure envelope & cavitation |
| M-01 **repeat** run | *Bearing seizure from combined heat and vibration* · Repeat-fault escalation policy |

At 12 documents an in-memory index is the correct engineering choice; a vector database would be
overhead. At plant scale the embedding path would be backed by a persistent vector store with
chunking and an approximate-nearest-neighbour index.

---

## ⚙️ Optional: NVIDIA NIM / Nemotron

The app runs fully without credentials. To enable the Nemotron reasoning advisory and semantic
retrieval:

```powershell
$env:NVIDIA_NIM_API_KEY = "nvapi-..."   # free key at https://build.nvidia.com
streamlit run dashboard/app.py
```

| Env var | Default |
|---|---|
| `NVIDIA_NIM_API_KEY` | *(unset — fallback mode)* |
| `NVIDIA_NIM_BASE_URL` | `https://integrate.api.nvidia.com/v1` |
| `NVIDIA_NIM_MODEL` | `nvidia/llama-3.3-nemotron-super-49b-v1` |
| `NVIDIA_EMBEDDING_MODEL` | `nvidia/nv-embedqa-e5-v5` |

The sidebar shows which backends are live. The client is built on the Python standard library,
so enabling it adds no dependency. Any network or API failure silently degrades to the local path.

---

## Project structure

```text
FactoryMind.AI/
├── agents/                          # the four specialized agents
│   ├── monitoring_agent.py
│   ├── predictive_agent.py          # + contextual memory + RAG
│   ├── decision_agent.py            # + optional Nemotron advisory
│   └── orchestration_agent.py       # + approval gate + audit log
├── simulation/
│   └── factory_simulator.py         # 3 machines, 3 fault types
├── knowledge/
│   └── retriever.py                 # NVIDIA embeddings or BM25 fallback
├── integrations/
│   └── nvidia_client.py             # NIM: chat + embeddings, stdlib only
├── digital_twin/
│   ├── usd_exporter.py              # agent state → OpenUSD stage
│   └── factory_scene.usda           # generated sample scene
├── core/
│   └── workflow.py                  # facade over simulator + orchestrator
├── dashboard/
│   └── app.py                       # Streamlit UI
├── data/
│   ├── maintenance_knowledge.json   # RAG corpus: manuals, SOPs, incidents
│   └── event_history.json           # runtime-generated audit trail
├── docs/
│   ├── architecture.md              # architecture diagram + design notes
│   ├── workflow.md                  # workflow + sequence diagrams
│   ├── technology_mapping.md        # NVIDIA technology mapping
│   ├── render_diagrams.mjs          # regenerates the PNGs from the Markdown
│   ├── diagrams/                    # rendered PNG diagrams
│   └── screenshots/                 # dashboard screenshots
├── tests/                           # 29 tests
│   ├── test_workflow.py
│   ├── test_digital_twin.py
│   └── test_knowledge_retrieval.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## NVIDIA technology mapping (summary)

| Technology | Role in the architecture | Status |
|---|---|---|
| **NVIDIA NIM** | Serve reasoning and embedding models as scalable endpoints | Client implemented, key-gated |
| **NVIDIA Nemotron** | Reasoning advisory for the Decision Agent | Reachable via NIM, advisory-only |
| **NVIDIA Embedding Models** | Semantic retrieval over maintenance knowledge | Implemented, BM25 fallback |
| **OpenUSD** | Interoperable digital-twin scene representation | Implemented, runtime-validated |
| **NVIDIA Omniverse** | 3D digital twin visualization | Stage is Omniverse-ready; no live sync |
| **NVIDIA NeMo** | Agent orchestration, guardrails, evaluation | Patterns reproduced in Python |
| **NVIDIA Isaac Sim** | Robotics and production-line simulation | Not implemented (optional) |

Full rationale, integration points and production evolution path:
[`docs/technology_mapping.md`](docs/technology_mapping.md).

---

## Safety and scope

- **No real machine control.** Every action is simulated; no hardware or control API is connected.
- **Critical actions require human approval** and the gate cannot be bypassed by any agent.
- **No unverified NVIDIA claims.** Each technology's status is stated explicitly above.
- Sensor thresholds, knowledge-base documents and incident reports are **illustrative prototype
  data**, not real industrial specifications or safety limits.

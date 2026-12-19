# FactoryMind AI — Workflow

## Assignment Workflow (Implemented)

```mermaid
flowchart TD
    A["1 · Simulated machine generates<br/>an abnormal operating condition"] --> B

    B["2 · Monitoring Agent<br/>identifies the abnormality"] --> B1{"Anomaly<br/>detected?"}
    B1 -->|"No"| J["Continue monitoring<br/>no action required"]
    B1 -->|"Yes — severity assigned"| C

    C["3 · Predictive Intelligence Agent<br/>analyses the situation"] --> C1["Recall prior anomalies<br/>for this machine"]
    C1 --> C2["Retrieve manuals, SOPs<br/>and past incidents"]
    C2 --> C3["Risk score · probable cause<br/>· supporting evidence"]

    C3 --> D["4 · Decision-Making Agent<br/>applies business rules"]
    D --> D1["Action · priority<br/>· approval requirement"]
    D1 -.->|"optional advisory<br/>cannot change the action"| D2["Nemotron reasoning<br/>via NVIDIA NIM"]
    D2 -.-> E

    D1 --> E["5 · Orchestration Agent<br/>coordinates the response"]
    E --> E1["Generate alert · write audit log"]
    E1 --> F{"Critical action?<br/>Approval required?"}

    F -->|"No — medium risk"| J2["Schedule maintenance<br/>continue monitored operation"]
    F -->|"Yes"| G["Status: AWAITING_HUMAN_APPROVAL<br/>Dashboard shows Approve / Reject"]

    G -->|"👤 Approve"| H["SIMULATED_SHUTDOWN_EXECUTED<br/>reviewer recorded"]
    G -->|"👤 Reject"| I["NO_EXECUTION_HUMAN_REJECTED<br/>rejection logged"]

    H --> K["6 · Alert and recommendation visible to the user<br/>event logged · digital twin state updated"]
    I --> K
    J --> K
    J2 --> K
    K --> L["OpenUSD scene export<br/>→ NVIDIA Omniverse"]

    classDef agent fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
    classDef decision fill:#fff8e1,stroke:#f57c00,stroke-width:2px,color:#e65100
    classDef danger fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#b71c1c
    classDef safe fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
    classDef optional fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1.5px,stroke-dasharray:5 4,color:#4a148c

    class B,C,D,E,C1,C2,C3,D1,E1 agent
    class B1,F decision
    class G,H danger
    class I,J,J2,K,L safe
    class D2 optional
```

## Sequence View

```mermaid
sequenceDiagram
    participant U as Operator/User
    participant D as Streamlit Dashboard
    participant S as Factory Simulator
    participant M as Monitoring Agent
    participant P as Predictive Intelligence Agent
    participant X as Decision-Making Agent
    participant O as Orchestration Agent
    participant R as Knowledge Retriever
    participant L as Event History
    participant T as OpenUSD Twin

    U->>D: Select machine + simulate fault
    D->>S: Generate sensor reading
    S-->>D: temperature · vibration · pressure
    D->>O: run_workflow(sensor_reading)

    O->>M: analyze(sensor_reading)
    M-->>O: Monitoring report (anomaly, severity, issues)

    O->>P: analyze(monitoring_report, history)
    P->>L: Query prior anomalies for this machine
    L-->>P: memory_context
    P->>R: retrieve(symptom query, machine_id)
    R-->>P: Top-k manuals / SOPs / incidents
    P-->>O: Prediction report (risk, cause, evidence)

    O->>X: decide(monitoring_report, prediction_report)
    Note over X: Rules select the action FIRST
    opt NIM key configured
        X->>X: Nemotron advisory (explanatory only)
    end
    X-->>O: Decision report (action, priority, approval_required)

    O->>L: Append event
    O-->>D: Full workflow result
    D-->>U: 4 agent reports + retrieved knowledge + alert

    alt Critical action — approval required
        U->>D: Approve / Reject
        D->>O: apply_human_decision(event_id, approved)
        O->>L: Update event + audit log (reviewer recorded)
        O-->>D: Updated workflow status
        D-->>U: Simulated execution / rejection result
    end

    U->>D: Export OpenUSD scene
    D->>T: export(machines, events)
    T-->>U: factory_scene.usda (severity colours + alert beacons)
```

## Example Scenario (Demo)

**First run — M-01 Industrial Motor, overheat fault**

| Step | Output |
|---|---|
| Sensor | temperature 95 °C, vibration elevated |
| Monitoring | `CRITICAL` anomaly, temperature above 85 °C threshold |
| Predictive | risk `HIGH`, cause "motor overheating with possible bearing/mechanical stress" |
| Retrieval | `SOP-THERM-02` Overheating Triage · `INC-2024-0312` winding failure after repeated overheating |
| Decision | `STOP_MACHINE_AND_INSPECT`, priority `CRITICAL`, approval required |
| Orchestration | `AWAITING_HUMAN_APPROVAL`, alert generated, event logged |
| Human | approves |
| Result | `SIMULATED_SHUTDOWN_EXECUTED`, reviewer recorded in audit log |

**Second run on the same machine — the system behaves differently**

Run the identical fault again and the Predictive Agent now recalls the first event: the risk
score rises, `memory_context` carries the earlier diagnosis forward, and retrieval surfaces
`INC-2024-0518` (bearing seizure from *combined* heat and vibration) and `KB-PRED-WINDOW`
(repeat-fault escalation policy) instead of the generic triage checklist.

This is the clearest demonstration that the system reasons over accumulated context rather than
treating each alert in isolation — exactly the failure mode described in incident `INC-2024-0312`,
where repeated alerts were each cleared individually until the motor failed.

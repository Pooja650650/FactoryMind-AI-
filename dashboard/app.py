from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when running: streamlit run dashboard/app.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.workflow import FactoryMindWorkflow  # noqa: E402


st.set_page_config(page_title="FactoryMind AI", page_icon="🏭", layout="wide")

HISTORY_PATH = ROOT / "data" / "event_history.json"
USD_PATH = ROOT / "digital_twin" / "factory_scene.usda"


@st.cache_resource
def get_workflow() -> FactoryMindWorkflow:
    # Seed None for varied demo readings; workflow remains deterministic in rules.
    return FactoryMindWorkflow(history_path=HISTORY_PATH, seed=None, usd_path=USD_PATH)


def severity_color(severity: str) -> str:
    return {
        "NORMAL": "#1f9d55",
        "LOW": "#1f9d55",
        "WARNING": "#d97706",
        "MEDIUM": "#d97706",
        "CRITICAL": "#dc2626",
        "HIGH": "#dc2626",
    }.get((severity or "").upper(), "#6b7280")


def status_badge(label: str, value: str) -> str:
    color = severity_color(value)
    return f"**{label}:** <span style='color:{color}; font-weight:700'>{value}</span>"


def make_gauge(title: str, value: float, max_value: float, threshold: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            gauge={
                "axis": {"range": [0, max_value]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, threshold], "color": "#dcfce7"},
                    {"range": [threshold, max_value], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.75, "value": threshold},
            },
        )
    )
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def render_factory_layout(latest_by_machine: dict):
    st.subheader("Factory Digital Twin (Prototype View)")
    st.caption("Simple 2D status view for demo. Production version: NVIDIA Omniverse + OpenUSD scene updates.")
    cols = st.columns(3)
    for col, machine in zip(cols, get_workflow().list_machines()):
        mid = machine["machine_id"]
        mname = machine["machine_name"]
        event = latest_by_machine.get(mid)
        severity = "NORMAL"
        temp = "-"
        if event:
            severity = event["monitoring_report"]["severity"]
            temp = f"{event['sensor_reading']['temperature_c']}°C"
        color = severity_color(severity)
        with col:
            st.markdown(
                f"""
                <div style='border:2px solid {color}; border-radius:12px; padding:16px; min-height:140px; background:#fafafa'>
                  <div style='font-size:18px; font-weight:700'>{mid} — {mname}</div>
                  <div style='margin-top:8px'>Status: <span style='color:{color}; font-weight:700'>{severity}</span></div>
                  <div>Last temperature: <b>{temp}</b></div>
                  <div style='margin-top:10px; font-size:12px; color:#555'>Digital twin state: {"ALERT" if severity != "NORMAL" else "HEALTHY"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_digital_twin_section(workflow: FactoryMindWorkflow):
    """OpenUSD export panel — the hand-off point to NVIDIA Omniverse."""
    st.subheader("🧊 OpenUSD Digital Twin Export")
    st.caption(
        "The Orchestration Agent's factory state is translated into a real OpenUSD "
        "(`.usda`) stage: machines are coloured by severity and alert beacons are "
        "authored only for machines an agent flagged. Open the file in NVIDIA Omniverse, "
        "`usdview` or Isaac Sim."
    )

    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("Export OpenUSD Scene", width='stretch'):
            st.session_state["usd_export"] = workflow.export_digital_twin()

    export = st.session_state.get("usd_export")
    with col_b:
        if export and export.get("ok"):
            st.success(
                f"Exported {export['machines_exported']} machines → `{export['path']}`"
            )
            if export["critical"]:
                st.error(f"Alert beacons authored for CRITICAL: {', '.join(export['critical'])}")
            if export["warning"]:
                st.warning(f"Alert beacons authored for WARNING: {', '.join(export['warning'])}")
        else:
            st.info("Run a workflow, then export the scene to generate the USD stage.")

    if export and export.get("ok"):
        st.download_button(
            "⬇️ Download factory_scene.usda",
            data=export["usda"],
            file_name="factory_scene.usda",
            mime="text/plain",
        )
        with st.expander("Preview generated OpenUSD stage (.usda source)"):
            st.code(export["usda"], language="text")
        with st.expander("How this reaches NVIDIA Omniverse"):
            st.markdown(
                """
```text
Agents → Orchestration event → USDSceneExporter → factory_scene.usda → Omniverse / usdview / Isaac Sim
```
Each machine prim carries agent state as USD attributes:
`factorymind:severity`, `factorymind:failureRisk`, `factorymind:riskScore`,
`factorymind:recommendedAction`, `factorymind:workflowStatus`, `factorymind:approvalStatus`.

**Production evolution:** replace the file export with live stage edits over
Omniverse Nucleus (`pxr.Usd` + `omni.client`) so the twin updates in real time.
"""
            )


def render_agent_report(title: str, report: dict):
    with st.expander(title, expanded=True):
        st.json(report)


def main():
    workflow = get_workflow()

    st.title("🏭 FactoryMind AI")
    st.caption("Agentic AI Smart Factory Orchestration Prototype — simulated multi-agent monitoring, prediction, decision, and human-approved response.")

    # Sidebar controls
    st.sidebar.header("Simulation Controls")
    machines = workflow.list_machines()
    machine_options = {f"{m['machine_id']} — {m['machine_name']}": m["machine_id"] for m in machines}
    selected_label = st.sidebar.selectbox("Select machine", list(machine_options.keys()))
    machine_id = machine_options[selected_label]

    fault_type = st.sidebar.selectbox("Fault type (when simulating)", ["overheat", "vibration", "pressure"], index=0)
    simulate_fault = st.sidebar.toggle("Simulate abnormal condition", value=True)

    run = st.sidebar.button("Run Agent Workflow", type="primary", width='stretch')

    st.sidebar.markdown("---")
    st.sidebar.subheader("Reasoning Backend")
    llm_status = workflow.llm_status()
    if llm_status["configured"]:
        st.sidebar.success(
            f"NVIDIA NIM active\n\n"
            f"Reasoning: `{llm_status['model']}`\n\n"
            f"Retrieval: `{llm_status['embedding_model']}`"
        )
    else:
        st.sidebar.info(
            "NVIDIA NIM not configured.\n\n"
            f"Reasoning: {llm_status['mode']}\n\n"
            f"Retrieval: {llm_status['retrieval_mode']}\n\n"
            "Set `NVIDIA_NIM_API_KEY` to enable Nemotron advisories and semantic retrieval."
        )

    st.sidebar.markdown("---")
    st.sidebar.caption("No real machine control. Critical actions are simulated and require human approval.")

    # Load history
    events = workflow.get_recent_events(limit=20)
    latest_by_machine = {}
    for e in reversed(events):  # oldest to newest so latest overwrites
        latest_by_machine[e["machine_id"]] = e

    render_factory_layout(latest_by_machine)
    st.divider()
    render_digital_twin_section(workflow)
    st.divider()

    # Run workflow
    if run:
        result = workflow.run(machine_id=machine_id, simulate_fault=simulate_fault, fault_type=fault_type)
        st.session_state["latest_result"] = result
        st.session_state["latest_event_id"] = result["event_id"]
        # refresh local history view
        events = workflow.get_recent_events(limit=20)
        latest_by_machine = {}
        for e in reversed(events):
            latest_by_machine[e["machine_id"]] = e

    result = st.session_state.get("latest_result")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Latest Sensor Reading")
        if result:
            reading = result["sensor_reading"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Machine", reading["machine_id"])
            m2.metric("Temperature (°C)", reading["temperature_c"])
            m3.metric("Vibration (mm/s)", reading["vibration_mm_s"])
            m4.metric("Pressure (bar)", reading["pressure_bar"])

            g1, g2, g3 = st.columns(3)
            with g1:
                st.plotly_chart(make_gauge("Temperature (°C)", reading["temperature_c"], 120, 85), width='stretch')
            with g2:
                st.plotly_chart(make_gauge("Vibration (mm/s)", reading["vibration_mm_s"], 15, 8), width='stretch')
            with g3:
                st.plotly_chart(make_gauge("Pressure (bar)", reading["pressure_bar"], 10, 7), width='stretch')
        else:
            st.info("Run the agent workflow from the sidebar to generate a sensor reading and agent reports.")

    with right:
        st.subheader("Workflow Status")
        if result:
            mon = result["monitoring_report"]
            pred = result["prediction_report"]
            dec = result["decision_report"]
            orch = result["orchestration_report"]

            st.markdown(status_badge("Severity", mon["severity"]), unsafe_allow_html=True)
            st.markdown(status_badge("Failure risk", pred["failure_risk"]), unsafe_allow_html=True)
            st.markdown(status_badge("Priority", dec["priority"]), unsafe_allow_html=True)
            st.write(f"**Workflow:** {orch['workflow_status']}")
            st.write(f"**Approval:** {orch['approval_status']}")
            st.write(f"**Execution:** {orch['execution_result']}")

            level = orch.get("alert_level", "LOW")
            msg = f"**{dec['action_label']}** — {orch['message']}"
            if level == "CRITICAL":
                st.error(msg)
            elif level == "MEDIUM":
                st.warning(msg)
            else:
                st.success(msg)

            # Human approval controls
            if orch.get("human_approval_required") and orch.get("approval_status") == "PENDING":
                st.markdown("### Human Approval Required")
                st.write("Critical action recommended. Approve to execute a **simulated** shutdown/inspection workflow.")
                reviewer = st.text_input("Reviewer name", value="Operator", key="reviewer_name")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("✅ Approve Action", width='stretch'):
                        resp = workflow.apply_human_decision(result["event_id"], approved=True, reviewer=reviewer or "Operator")
                        st.session_state["approval_response"] = resp
                        if resp.get("ok"):
                            st.session_state["latest_result"] = {
                                **result,
                                "orchestration_report": resp["event"]["orchestration_report"],
                            }
                        st.rerun()
                with c2:
                    if st.button("❌ Reject Action", width='stretch'):
                        resp = workflow.apply_human_decision(result["event_id"], approved=False, reviewer=reviewer or "Operator")
                        st.session_state["approval_response"] = resp
                        if resp.get("ok"):
                            st.session_state["latest_result"] = {
                                **result,
                                "orchestration_report": resp["event"]["orchestration_report"],
                            }
                        st.rerun()
            elif orch.get("human_approval_required"):
                st.info(f"Human decision recorded: {orch.get('approval_status')}.")
        else:
            st.info("No workflow run yet.")

    st.divider()
    st.subheader("Agent Reports (Agent-to-Agent Collaboration)")
    if result:
        pred = result["prediction_report"]
        dec = result["decision_report"]

        mem = pred.get("memory_context") or []
        if mem:
            st.info(
                f"🧠 **Contextual memory:** {pred.get('prior_anomaly_count')} prior anomaly event(s) "
                f"recalled for {pred.get('machine_id')} — risk score adjusted upward. "
                f"Last diagnosis: _{mem[-1].get('previous_cause')}_"
            )

        sources = pred.get("knowledge_sources") or []
        if sources:
            with st.expander(
                f"📚 Retrieved maintenance knowledge — {len(sources)} document(s) "
                f"({pred.get('knowledge_backend')})",
                expanded=True,
            ):
                st.caption(
                    "The Predictive Intelligence Agent queried an external knowledge base of OEM "
                    "manuals, SOPs and past incident reports for this machine's symptom pattern."
                )
                for doc in sources:
                    st.markdown(
                        f"**[{doc['doc_id']}] {doc['title']}**  \n"
                        f"<span style='color:#666; font-size:12px'>{doc['type'].upper()} · "
                        f"{doc['source']} · relevance {doc['score']}</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"> {doc['excerpt']}")

        if dec.get("llm_advisory"):
            st.markdown("**🤖 NVIDIA Nemotron advisory (via NIM):**")
            st.markdown(dec["llm_advisory"])
            st.caption(
                "Advisory is explanatory only — the corrective action is set by the "
                "deterministic rule engine, not the model."
            )
        else:
            st.caption(f"Reasoning source: {dec.get('reasoning_source', 'rule-based')}")

        a1, a2 = st.columns(2)
        with a1:
            render_agent_report("1) Monitoring Agent Report", result["monitoring_report"])
            render_agent_report("3) Decision-Making Agent Report", result["decision_report"])
        with a2:
            render_agent_report("2) Predictive Intelligence Agent Report", result["prediction_report"])
            render_agent_report("4) Execution & Orchestration Agent Report", result["orchestration_report"])
    else:
        st.caption("Reports will appear here after a workflow run.")

    st.divider()
    st.subheader("Event History")
    events = workflow.get_recent_events(limit=20)
    if events:
        rows = []
        for e in events:
            rows.append(
                {
                    "Event": e.get("event_id"),
                    "Time (UTC)": e.get("created_at"),
                    "Machine": e.get("machine_id"),
                    "Severity": e.get("monitoring_report", {}).get("severity"),
                    "Risk": e.get("prediction_report", {}).get("failure_risk"),
                    "Action": e.get("decision_report", {}).get("recommended_action"),
                    "Workflow": e.get("orchestration_report", {}).get("workflow_status"),
                    "Approval": e.get("orchestration_report", {}).get("approval_status"),
                }
            )
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
    else:
        st.caption("No events yet.")

    with st.expander("How this maps to NVIDIA (for submission)"):
        st.markdown(
            """
- **NVIDIA NIM**: deploy/serve predictive & reasoning models as endpoints (production).
- **NVIDIA NeMo**: agent orchestration, guardrails, evaluation workflows.
- **NVIDIA Nemotron**: LLM reasoning for decision recommendations.
- **NVIDIA Embedding Models**: RAG over maintenance manuals / incident history.
- **NVIDIA Omniverse + OpenUSD**: 3D digital twin visualization and scene state updates.
- **Isaac Sim (optional)**: robotics/line simulation and synthetic scenarios.

*This prototype uses simulated data and rule-based logic; the architecture is designed for these integrations.*
"""
        )


if __name__ == "__main__":
    main()

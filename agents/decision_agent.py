from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from integrations.nvidia_client import NvidiaNIMClient


@dataclass
class DecisionReport:
    agent: str
    machine_id: str
    machine_name: str
    timestamp: str
    recommended_action: str
    action_label: str
    priority: str
    approval_required: bool
    reason: str
    business_rules_applied: List[str]
    reasoning_source: str
    llm_advisory: str
    llm_status: Dict
    summary: str

    def to_dict(self) -> Dict:
        return asdict(self)


REASONING_SYSTEM_PROMPT = (
    "You are the reasoning module of an industrial predictive-maintenance decision agent "
    "in a smart factory. A deterministic rule engine has ALREADY selected the corrective "
    "action; you must not change, override or contradict it. Your job is to explain the "
    "engineering rationale to a human operator in 3 short bullet points: (1) what the sensor "
    "evidence indicates, (2) the likely physical failure mechanism, (3) what the maintenance "
    "team should check first. Ground your answer in the retrieved maintenance documentation "
    "provided below and cite the document id in square brackets when you rely on it. Be "
    "concise, factual and avoid speculation beyond the data given."
)


class DecisionMakingAgent:
    """Applies business rules to recommend corrective action.

    Reasoning layer (optional): when NVIDIA NIM credentials are configured, a Nemotron
    model generates an explanatory advisory for the operator. The rule engine remains
    authoritative for the action itself -- the model has no authority to change it.
    """

    name = "Decision-Making Agent"

    def __init__(self, llm_client: Optional[NvidiaNIMClient] = None):
        self.llm_client = llm_client if llm_client is not None else NvidiaNIMClient()

    def decide(self, monitoring_report: Dict, prediction_report: Dict) -> Dict:
        severity = monitoring_report.get("severity", "NORMAL")
        risk = prediction_report.get("failure_risk", "LOW")
        temp = float(monitoring_report.get("temperature_c", 0))
        vib = float(monitoring_report.get("vibration_mm_s", 0))
        machine_id = monitoring_report.get("machine_id")
        machine_name = monitoring_report.get("machine_name")

        rules: List[str] = []
        # Default
        action = "MONITOR"
        label = "Continue monitoring"
        priority = "LOW"
        approval_required = False
        reason = "Machine is operating within acceptable simulated limits."

        if severity == "CRITICAL" or (risk == "HIGH" and (temp >= 85 or vib >= 8)):
            action = "STOP_MACHINE_AND_INSPECT"
            label = "Stop machine and request maintenance inspection"
            priority = "CRITICAL"
            approval_required = True
            reason = "Critical condition/high failure risk detected; shutdown recommended to prevent damage."
            rules.append("If severity is CRITICAL or high risk with critical sensor reading, recommend shutdown and inspection.")
            rules.append("Critical shutdown actions require human approval.")
        elif severity == "WARNING" or risk == "MEDIUM":
            action = "SCHEDULE_MAINTENANCE"
            label = "Schedule maintenance and continue monitored operation"
            priority = "MEDIUM"
            approval_required = False
            reason = "Warning/medium risk detected; maintenance should be scheduled before escalation."
            rules.append("If warning or medium risk is detected, schedule maintenance and monitor closely.")
        else:
            rules.append("If no anomaly/low risk is detected, continue monitoring.")

        # Extra safety rule
        if temp >= 100:
            reason += " Temperature exceeds 100°C emergency threshold."
            rules.append("Temperature >= 100°C is treated as emergency-level critical condition.")

        # --- Optional NVIDIA NIM / Nemotron reasoning layer -------------------
        # Rules above are authoritative. The model only explains them.
        llm_advisory = ""
        reasoning_source = "Rule-based business logic (local)"
        llm_result = self.llm_client.reason(
            system_prompt=REASONING_SYSTEM_PROMPT,
            user_prompt=self._build_reasoning_prompt(monitoring_report, prediction_report, label),
        )
        if llm_result.ok and llm_result.content:
            llm_advisory = llm_result.content
            reasoning_source = f"Rule-based business logic + NVIDIA NIM reasoning ({llm_result.model})"
        elif llm_result.mode == "error":
            llm_advisory = ""
            reasoning_source = "Rule-based business logic (NIM unavailable, fallback applied)"

        summary = (
            f"{machine_name} ({machine_id}): recommend '{label}' (priority {priority}, "
            f"approval_required={approval_required})."
        )

        report = DecisionReport(
            agent=self.name,
            machine_id=machine_id,
            machine_name=machine_name,
            timestamp=monitoring_report.get("timestamp"),
            recommended_action=action,
            action_label=label,
            priority=priority,
            approval_required=approval_required,
            reason=reason,
            business_rules_applied=rules,
            reasoning_source=reasoning_source,
            llm_advisory=llm_advisory,
            llm_status={**self.llm_client.status(), "last_call": llm_result.to_dict()},
            summary=summary,
        )
        return report.to_dict()

    @staticmethod
    def _build_reasoning_prompt(monitoring_report: Dict, prediction_report: Dict, action_label: str) -> str:
        memory = prediction_report.get("memory_context") or []
        memory_text = (
            "; ".join(
                f"{m.get('timestamp')} severity={m.get('severity')} cause={m.get('previous_cause')}"
                for m in memory
            )
            or "no prior anomalies recorded"
        )
        sources = prediction_report.get("knowledge_sources") or []
        knowledge_text = (
            "\n".join(f"  [{d.get('doc_id')}] {d.get('title')}: {d.get('text')}" for d in sources)
            or "  (no documents retrieved)"
        )
        return (
            f"Machine: {monitoring_report.get('machine_name')} ({monitoring_report.get('machine_id')})\n"
            f"Temperature: {monitoring_report.get('temperature_c')} C\n"
            f"Vibration: {monitoring_report.get('vibration_mm_s')} mm/s\n"
            f"Pressure: {monitoring_report.get('pressure_bar')} bar\n"
            f"Detected severity: {monitoring_report.get('severity')}\n"
            f"Monitoring issues: {monitoring_report.get('issues')}\n"
            f"Failure risk: {prediction_report.get('failure_risk')} "
            f"(score {prediction_report.get('risk_score')}/100)\n"
            f"Probable cause: {prediction_report.get('possible_cause')}\n"
            f"Machine anomaly history: {memory_text}\n"
            f"Action already selected by the rule engine (do not change it): {action_label}\n"
            f"\nRetrieved maintenance documentation:\n{knowledge_text}\n"
        )

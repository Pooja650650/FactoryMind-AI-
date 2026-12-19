from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from knowledge.retriever import MaintenanceKnowledgeRetriever


@dataclass
class PredictionReport:
    agent: str
    machine_id: str
    machine_name: str
    timestamp: str
    failure_risk: str
    risk_score: int
    possible_cause: str
    maintenance_required: bool
    confidence: float
    rationale: List[str]
    memory_context: List[Dict]
    prior_anomaly_count: int
    knowledge_sources: List[Dict]
    knowledge_backend: str
    knowledge_insights: List[str]
    summary: str

    def to_dict(self) -> Dict:
        return asdict(self)


class PredictiveIntelligenceAgent:
    """Analyzes monitored conditions and estimates failure risk (rule-based prototype)."""

    name = "Predictive Intelligence Agent"

    def __init__(self, retriever: Optional[MaintenanceKnowledgeRetriever] = None):
        self.retriever = retriever if retriever is not None else MaintenanceKnowledgeRetriever()

    def analyze(self, monitoring_report: Dict, history: List[Dict] | None = None) -> Dict:
        history = history or []
        issues = monitoring_report.get("issues", [])
        temp = float(monitoring_report.get("temperature_c", 0))
        vib = float(monitoring_report.get("vibration_mm_s", 0))
        pressure = float(monitoring_report.get("pressure_bar", 0))
        severity = monitoring_report.get("severity", "NORMAL")

        risk_score = 0
        rationale: List[str] = []
        causes: List[str] = []

        if temp >= 85:
            risk_score += 45
            causes.append("Motor overheating / cooling failure")
            rationale.append("Temperature is in critical range.")
        elif temp >= 75:
            risk_score += 25
            causes.append("Early overheating trend")
            rationale.append("Temperature is above warning threshold.")

        if vib >= 8:
            risk_score += 35
            causes.append("Bearing wear / mechanical imbalance")
            rationale.append("Vibration is in critical range.")
        elif vib >= 6:
            risk_score += 20
            causes.append("Potential misalignment or loosening")
            rationale.append("Vibration is above warning threshold.")

        if pressure > 7.0:
            risk_score += 15
            causes.append("Pressure regulation issue")
            rationale.append("Pressure is above normal range.")
        elif pressure < 1.5:
            risk_score += 15
            causes.append("Leak or supply pressure loss")
            rationale.append("Pressure is below normal range.")

        # Contextual memory: prior anomalies for the SAME machine increase estimated risk.
        # History entries are full workflow events; the anomaly flag lives inside monitoring_report.
        machine_id = monitoring_report.get("machine_id")
        recent_same_machine = [h for h in history[-20:] if h.get("machine_id") == machine_id]
        recent_anomalies = [
            h for h in recent_same_machine if h.get("monitoring_report", {}).get("anomaly_detected")
        ]
        memory_context: List[Dict] = [
            {
                "event_id": h.get("event_id"),
                "timestamp": h.get("created_at"),
                "severity": h.get("monitoring_report", {}).get("severity"),
                "temperature_c": h.get("monitoring_report", {}).get("temperature_c"),
                "previous_cause": h.get("prediction_report", {}).get("possible_cause"),
            }
            for h in recent_anomalies[-3:]
        ]
        if recent_anomalies:
            bump = min(10, 5 * len(recent_anomalies))
            risk_score += bump
            last_cause = memory_context[-1].get("previous_cause") if memory_context else None
            rationale.append(
                f"Contextual memory: {len(recent_anomalies)} prior anomaly event(s) recorded for "
                f"{machine_id}; risk adjusted +{bump}."
            )
            if last_cause:
                rationale.append(f"Most recent prior diagnosis for this machine: {last_cause}.")

        risk_score = max(0, min(100, risk_score))

        if risk_score >= 70 or severity == "CRITICAL":
            failure_risk = "HIGH"
            maintenance_required = True
        elif risk_score >= 35 or severity == "WARNING":
            failure_risk = "MEDIUM"
            maintenance_required = True
        else:
            failure_risk = "LOW"
            maintenance_required = False

        if not causes:
            possible_cause = "No failure pattern detected"
        elif len(causes) == 1:
            possible_cause = causes[0]
        else:
            # prioritize combined cause when heat + vibration are present
            if temp >= 85 and vib >= 6:
                possible_cause = "Motor overheating with possible bearing/mechanical stress"
            else:
                possible_cause = "; ".join(causes[:2])

        # --- RAG: retrieve external maintenance knowledge ---------------------
        # Manuals, SOPs and past incident reports are retrieved for the detected
        # symptom pattern and attached to the report as evidence for the operator.
        retrieval = self.retriever.retrieve(
            query=self.retriever.build_query(monitoring_report, len(recent_anomalies)),
            machine_id=machine_id,
            top_k=3,
        )
        knowledge_sources = retrieval.get("documents", [])
        knowledge_backend = retrieval.get("backend", "unavailable")
        knowledge_insights = [
            f"[{d['doc_id']}] {d['title']} — {d['excerpt']}" for d in knowledge_sources
        ]
        if knowledge_sources:
            rationale.append(
                f"Retrieved {len(knowledge_sources)} knowledge-base document(s) "
                f"({', '.join(d['doc_id'] for d in knowledge_sources)}) via {knowledge_backend}."
            )

        confidence = 0.9 if issues else 0.75
        if recent_anomalies:
            confidence = min(0.95, confidence + 0.03)
        # Supporting documentation raises confidence: the assessment is now
        # grounded in retrieved evidence rather than thresholds alone.
        if knowledge_sources:
            confidence = min(0.97, confidence + 0.02)

        summary = (
            f"{monitoring_report.get('machine_name')} ({monitoring_report.get('machine_id')}): "
            f"failure risk {failure_risk} (score {risk_score}/100). Likely cause: {possible_cause}."
        )

        report = PredictionReport(
            agent=self.name,
            machine_id=monitoring_report.get("machine_id"),
            machine_name=monitoring_report.get("machine_name"),
            timestamp=monitoring_report.get("timestamp"),
            failure_risk=failure_risk,
            risk_score=risk_score,
            possible_cause=possible_cause,
            maintenance_required=maintenance_required,
            confidence=round(confidence, 2),
            rationale=rationale or ["No abnormal pattern detected."],
            memory_context=memory_context,
            prior_anomaly_count=len(recent_anomalies),
            knowledge_sources=knowledge_sources,
            knowledge_backend=knowledge_backend,
            knowledge_insights=knowledge_insights,
            summary=summary,
        )
        return report.to_dict()

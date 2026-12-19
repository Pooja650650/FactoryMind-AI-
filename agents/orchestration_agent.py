from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional
import json
from pathlib import Path

from agents.monitoring_agent import MonitoringAgent
from agents.predictive_agent import PredictiveIntelligenceAgent
from agents.decision_agent import DecisionMakingAgent


@dataclass
class OrchestrationReport:
    agent: str
    machine_id: str
    machine_name: str
    timestamp: str
    workflow_status: str
    alert_generated: bool
    alert_level: str
    human_approval_required: bool
    approval_status: str
    execution_result: str
    message: str

    def to_dict(self) -> Dict:
        return asdict(self)


class OrchestrationAgent:
    """Coordinates agents, manages alerts, approval state, and simulated execution."""

    name = "Execution & Orchestration Agent"

    def __init__(self, history_path: str | Path = "data/event_history.json"):
        self.history_path = Path(history_path)
        self.monitoring_agent = MonitoringAgent()
        self.predictive_agent = PredictiveIntelligenceAgent()
        self.decision_agent = DecisionMakingAgent()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _load_history(self) -> List[Dict]:
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_history(self, events: List[Dict]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(json.dumps(events, indent=2), encoding="utf-8")

    def run_workflow(self, sensor_reading: Dict) -> Dict:
        history = self._load_history()

        monitoring = self.monitoring_agent.analyze(sensor_reading)
        prediction = self.predictive_agent.analyze(monitoring, history=history)
        decision = self.decision_agent.decide(monitoring, prediction)

        alert_generated = monitoring.get("anomaly_detected", False) or decision.get("priority") != "LOW"
        alert_level = decision.get("priority", "LOW")
        approval_required = bool(decision.get("approval_required", False))

        if approval_required:
            workflow_status = "AWAITING_HUMAN_APPROVAL"
            approval_status = "PENDING"
            execution_result = "NOT_EXECUTED"
            message = (
                f"Critical action recommended for {sensor_reading['machine_id']}. "
                "Human approval is required before simulated execution."
            )
        elif decision.get("recommended_action") == "SCHEDULE_MAINTENANCE":
            workflow_status = "ACTION_RECOMMENDED"
            approval_status = "NOT_REQUIRED"
            execution_result = "MAINTENANCE_TICKET_RECOMMENDED"
            message = "Maintenance scheduling recommended. No shutdown executed."
        else:
            workflow_status = "MONITORING"
            approval_status = "NOT_REQUIRED"
            execution_result = "NO_ACTION_REQUIRED"
            message = "No corrective action required. Monitoring continues."

        orchestration = OrchestrationReport(
            agent=self.name,
            machine_id=sensor_reading["machine_id"],
            machine_name=sensor_reading["machine_name"],
            timestamp=self._now(),
            workflow_status=workflow_status,
            alert_generated=alert_generated,
            alert_level=alert_level,
            human_approval_required=approval_required,
            approval_status=approval_status,
            execution_result=execution_result,
            message=message,
        ).to_dict()

        event = {
            "event_id": f"EVT-{len(history) + 1:04d}",
            "created_at": orchestration["timestamp"],
            "machine_id": sensor_reading["machine_id"],
            "machine_name": sensor_reading["machine_name"],
            "sensor_reading": sensor_reading,
            "monitoring_report": monitoring,
            "prediction_report": prediction,
            "decision_report": decision,
            "orchestration_report": orchestration,
        }
        history.append(event)
        self._save_history(history)

        return {
            "event_id": event["event_id"],
            "sensor_reading": sensor_reading,
            "monitoring_report": monitoring,
            "prediction_report": prediction,
            "decision_report": decision,
            "orchestration_report": orchestration,
        }

    def apply_human_decision(self, event_id: str, approved: bool, reviewer: str = "Operator") -> Dict:
        history = self._load_history()
        for event in reversed(history):
            if event.get("event_id") == event_id:
                orch = event.get("orchestration_report", {})
                if not orch.get("human_approval_required"):
                    return {"ok": False, "error": "This event does not require human approval.", "event": event}

                if orch.get("approval_status") in {"APPROVED", "REJECTED"}:
                    return {"ok": False, "error": "This event already has a human decision.", "event": event}

                if approved:
                    orch["approval_status"] = "APPROVED"
                    orch["workflow_status"] = "ACTION_EXECUTED_SIMULATED"
                    orch["execution_result"] = "SIMULATED_SHUTDOWN_EXECUTED"
                    orch["message"] = (
                        f"Human approval granted by {reviewer}. Simulated machine shutdown/inspection workflow executed."
                    )
                else:
                    orch["approval_status"] = "REJECTED"
                    orch["workflow_status"] = "ACTION_REJECTED_BY_HUMAN"
                    orch["execution_result"] = "NO_EXECUTION_HUMAN_REJECTED"
                    orch["message"] = (
                        f"Human approval rejected by {reviewer}. No simulated shutdown was executed."
                    )

                orch["timestamp"] = self._now()
                orch["reviewed_by"] = reviewer
                event["orchestration_report"] = orch
                event.setdefault("audit_log", []).append(
                    {
                        "timestamp": orch["timestamp"],
                        "action": "HUMAN_APPROVAL" if approved else "HUMAN_REJECTION",
                        "reviewer": reviewer,
                    }
                )
                self._save_history(history)
                return {"ok": True, "event": event}

        return {"ok": False, "error": f"Event not found: {event_id}"}

    def get_recent_events(self, limit: int = 10) -> List[Dict]:
        return list(reversed(self._load_history()[-limit:]))

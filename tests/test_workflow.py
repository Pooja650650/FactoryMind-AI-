from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from core.workflow import FactoryMindWorkflow


def test_normal_workflow_no_critical_action(tmp_path):
    wf = FactoryMindWorkflow(history_path=tmp_path / "history.json", seed=1)
    result = wf.run("M-02", simulate_fault=False)

    assert result["monitoring_report"]["anomaly_detected"] is False
    assert result["monitoring_report"]["severity"] == "NORMAL"
    assert result["decision_report"]["recommended_action"] == "MONITOR"
    assert result["orchestration_report"]["human_approval_required"] is False
    assert result["orchestration_report"]["workflow_status"] == "MONITORING"


def test_critical_fault_requires_human_approval(tmp_path):
    wf = FactoryMindWorkflow(history_path=tmp_path / "history.json", seed=1)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")

    assert result["monitoring_report"]["anomaly_detected"] is True
    assert result["monitoring_report"]["severity"] == "CRITICAL"
    assert result["prediction_report"]["failure_risk"] == "HIGH"
    assert result["decision_report"]["recommended_action"] == "STOP_MACHINE_AND_INSPECT"
    assert result["decision_report"]["approval_required"] is True
    assert result["orchestration_report"]["workflow_status"] == "AWAITING_HUMAN_APPROVAL"
    assert result["orchestration_report"]["approval_status"] == "PENDING"


def test_human_approval_executes_simulated_action(tmp_path):
    wf = FactoryMindWorkflow(history_path=tmp_path / "history.json", seed=1)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    event_id = result["event_id"]

    resp = wf.apply_human_decision(event_id, approved=True, reviewer="TestOperator")
    assert resp["ok"] is True
    orch = resp["event"]["orchestration_report"]
    assert orch["approval_status"] == "APPROVED"
    assert orch["workflow_status"] == "ACTION_EXECUTED_SIMULATED"
    assert orch["execution_result"] == "SIMULATED_SHUTDOWN_EXECUTED"


def test_human_rejection_does_not_execute(tmp_path):
    wf = FactoryMindWorkflow(history_path=tmp_path / "history.json", seed=1)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    event_id = result["event_id"]

    resp = wf.apply_human_decision(event_id, approved=False, reviewer="TestOperator")
    assert resp["ok"] is True
    orch = resp["event"]["orchestration_report"]
    assert orch["approval_status"] == "REJECTED"
    assert orch["workflow_status"] == "ACTION_REJECTED_BY_HUMAN"
    assert orch["execution_result"] == "NO_EXECUTION_HUMAN_REJECTED"

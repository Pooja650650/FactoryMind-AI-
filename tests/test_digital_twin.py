"""Tests for the OpenUSD digital-twin exporter and the contextual-memory feature."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.workflow import FactoryMindWorkflow
from digital_twin.usd_exporter import USDSceneExporter


def _workflow(tmp_path, seed=5):
    return FactoryMindWorkflow(
        history_path=tmp_path / "history.json",
        seed=seed,
        usd_path=tmp_path / "factory_scene.usda",
    )


# --------------------------------------------------------------- USD exporter
def test_usd_export_creates_file_with_expected_prims(tmp_path):
    wf = _workflow(tmp_path)
    wf.run("M-01", simulate_fault=True, fault_type="overheat")

    result = wf.export_digital_twin()

    assert result["ok"] is True
    usda_file = Path(result["path"])
    assert usda_file.exists()

    content = usda_file.read_text(encoding="utf-8")
    assert content.startswith("#usda 1.0")
    assert 'defaultPrim = "Factory"' in content
    # Machine ids are sanitised into valid USD prim names.
    assert 'def Xform "M_01"' in content
    assert 'def Xform "M_02"' in content
    assert 'def Xform "M_03"' in content


def test_usd_encodes_agent_state_on_machine_prim(tmp_path):
    wf = _workflow(tmp_path)
    wf.run("M-01", simulate_fault=True, fault_type="overheat")
    result = wf.export_digital_twin()

    assert "M-01" in result["critical"]
    content = result["usda"]
    assert 'custom string factorymind:severity = "CRITICAL"' in content
    assert 'custom string factorymind:recommendedAction = "STOP_MACHINE_AND_INSPECT"' in content
    # An alert beacon must be authored for the flagged machine.
    assert 'def Sphere "AlertBeacon"' in content


def test_usd_has_no_beacon_when_all_machines_normal(tmp_path):
    wf = _workflow(tmp_path)
    wf.run("M-02", simulate_fault=False)
    result = wf.export_digital_twin()

    assert result["critical"] == []
    assert result["warning"] == []
    assert 'def Sphere "AlertBeacon"' not in result["usda"]


def test_build_machine_states_uses_latest_event(tmp_path):
    exporter = USDSceneExporter(output_path=tmp_path / "scene.usda")
    machines = [{"machine_id": "M-01", "machine_name": "Industrial Motor"}]
    events = [
        {
            "event_id": "EVT-0001",
            "created_at": "2025-01-01T00:00:00+00:00",
            "machine_id": "M-01",
            "monitoring_report": {"severity": "CRITICAL", "temperature_c": 95.0},
            "prediction_report": {"failure_risk": "HIGH", "risk_score": 80},
            "decision_report": {"recommended_action": "STOP_MACHINE_AND_INSPECT"},
            "orchestration_report": {"workflow_status": "AWAITING_HUMAN_APPROVAL"},
        },
        {
            "event_id": "EVT-0002",
            "created_at": "2025-01-02T00:00:00+00:00",
            "machine_id": "M-01",
            "monitoring_report": {"severity": "NORMAL", "temperature_c": 60.0},
            "prediction_report": {"failure_risk": "LOW", "risk_score": 0},
            "decision_report": {"recommended_action": "MONITOR"},
            "orchestration_report": {"workflow_status": "MONITORING"},
        },
    ]

    states = exporter.build_machine_states(machines, events)
    assert states["M-01"]["severity"] == "NORMAL"
    assert states["M-01"]["event_id"] == "EVT-0002"


def test_generated_usda_is_parseable_by_openusd(tmp_path):
    """Validate the output against the real OpenUSD runtime when available."""
    pxr = pytest.importorskip("pxr", reason="usd-core not installed (optional dev dependency)")
    from pxr import Usd  # noqa: E402

    wf = _workflow(tmp_path)
    wf.run("M-01", simulate_fault=True, fault_type="overheat")
    result = wf.export_digital_twin()

    stage = Usd.Stage.Open(result["path"])
    assert stage is not None
    assert str(stage.GetDefaultPrim().GetPath()) == "/Factory"

    prim = stage.GetPrimAtPath("/Factory/ProductionLine_A/M_01")
    assert prim.IsValid()
    assert prim.GetAttribute("factorymind:severity").Get() == "CRITICAL"
    assert prim.GetAttribute("factorymind:alertActive").Get() is True
    assert stage.GetPrimAtPath("/Factory/ProductionLine_A/M_01/AlertBeacon").IsValid()


# ---------------------------------------------------------- contextual memory
def test_contextual_memory_recalls_prior_anomalies(tmp_path):
    wf = _workflow(tmp_path)

    first = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    assert first["prediction_report"]["prior_anomaly_count"] == 0
    assert first["prediction_report"]["memory_context"] == []

    second = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    assert second["prediction_report"]["prior_anomaly_count"] == 1
    assert len(second["prediction_report"]["memory_context"]) == 1
    assert second["prediction_report"]["memory_context"][0]["event_id"] == first["event_id"]
    # Memory must actually influence the risk estimate.
    assert any("Contextual memory" in r for r in second["prediction_report"]["rationale"])


def test_memory_is_scoped_per_machine(tmp_path):
    wf = _workflow(tmp_path)
    wf.run("M-01", simulate_fault=True, fault_type="overheat")
    other = wf.run("M-03", simulate_fault=True, fault_type="vibration")

    # M-03 must not inherit M-01's anomaly history.
    assert other["prediction_report"]["prior_anomaly_count"] == 0


# ------------------------------------------------- NVIDIA NIM fallback safety
def test_decision_agent_falls_back_without_nim_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    wf = _workflow(tmp_path)
    result = wf.run("M-01", simulate_fault=True, fault_type="overheat")
    decision = result["decision_report"]

    # Rule engine still produces the authoritative action.
    assert decision["recommended_action"] == "STOP_MACHINE_AND_INSPECT"
    assert decision["approval_required"] is True
    assert decision["llm_advisory"] == ""
    assert decision["llm_status"]["configured"] is False


def test_nim_client_reports_configured_state(monkeypatch):
    from integrations.nvidia_client import NvidiaNIMClient

    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert NvidiaNIMClient().is_configured() is False

    client = NvidiaNIMClient(api_key="test-key-123")
    assert client.is_configured() is True
    assert client.status()["mode"] == "NVIDIA NIM (Nemotron)"

    # A disabled client must never raise, only report the fallback.
    disabled = NvidiaNIMClient(api_key="")
    outcome = disabled.reason("system", "user")
    assert outcome.ok is False
    assert outcome.mode == "disabled"

from __future__ import annotations

from pathlib import Path
from typing import Dict

from simulation.factory_simulator import FactorySimulator
from agents.orchestration_agent import OrchestrationAgent
from digital_twin.usd_exporter import USDSceneExporter, DEFAULT_OUTPUT


class FactoryMindWorkflow:
    """Convenience facade for running the full multi-agent workflow."""

    def __init__(
        self,
        history_path: str | Path = "data/event_history.json",
        seed: int | None = None,
        usd_path: str | Path = DEFAULT_OUTPUT,
    ):
        self.simulator = FactorySimulator(seed=seed)
        self.orchestrator = OrchestrationAgent(history_path=history_path)
        self.usd_exporter = USDSceneExporter(output_path=usd_path)

    def list_machines(self):
        return self.simulator.list_machines()

    def get_reading(self, machine_id: str, simulate_fault: bool = False, fault_type: str = "overheat") -> Dict:
        return self.simulator.get_reading(machine_id, simulate_fault=simulate_fault, fault_type=fault_type)

    def run(self, machine_id: str, simulate_fault: bool = False, fault_type: str = "overheat") -> Dict:
        reading = self.get_reading(machine_id, simulate_fault=simulate_fault, fault_type=fault_type)
        return self.orchestrator.run_workflow(reading)

    def apply_human_decision(self, event_id: str, approved: bool, reviewer: str = "Operator") -> Dict:
        return self.orchestrator.apply_human_decision(event_id, approved=approved, reviewer=reviewer)

    def get_recent_events(self, limit: int = 10):
        return self.orchestrator.get_recent_events(limit=limit)

    def export_digital_twin(self, limit: int = 100) -> Dict:
        """Translate the current agent-derived factory state into an OpenUSD scene.

        This is the hand-off point to NVIDIA Omniverse: the generated `.usda`
        stage carries machine geometry plus `factorymind:*` state attributes and
        alert beacons for any machine an agent flagged.
        """
        return self.usd_exporter.export(
            machines=self.list_machines(),
            events=self.get_recent_events(limit=limit),
        )

    def llm_status(self) -> Dict:
        """Report whether the optional NVIDIA NIM reasoning layer is active."""
        return self.orchestrator.decision_agent.llm_client.status()

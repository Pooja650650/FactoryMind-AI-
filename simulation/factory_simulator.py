from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import random
from typing import Dict, List


@dataclass
class MachineReading:
    machine_id: str
    machine_name: str
    temperature_c: float
    vibration_mm_s: float
    pressure_bar: float
    status: str
    timestamp: str

    def to_dict(self) -> Dict:
        return asdict(self)


class FactorySimulator:
    """Simulates sensor readings for a small smart factory."""

    MACHINES = {
        "M-01": "Industrial Motor",
        "M-02": "Cooling Pump",
        "M-03": "Conveyor Belt",
    }

    def __init__(self, seed: int | None = 42):
        self.random = random.Random(seed)

    def list_machines(self) -> List[Dict[str, str]]:
        return [{"machine_id": mid, "machine_name": name} for mid, name in self.MACHINES.items()]

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def generate_normal_reading(self, machine_id: str) -> MachineReading:
        self._validate_machine(machine_id)
        # Normal operating ranges (simulated)
        temp = round(self.random.uniform(45.0, 72.0), 1)
        vibration = round(self.random.uniform(1.0, 4.5), 2)
        pressure = round(self.random.uniform(2.0, 5.0), 2)
        return MachineReading(
            machine_id=machine_id,
            machine_name=self.MACHINES[machine_id],
            temperature_c=temp,
            vibration_mm_s=vibration,
            pressure_bar=pressure,
            status="NORMAL",
            timestamp=self._now(),
        )

    def generate_abnormal_reading(self, machine_id: str, fault_type: str = "overheat") -> MachineReading:
        self._validate_machine(machine_id)
        fault_type = fault_type.lower().strip()
        if fault_type == "overheat":
            temp = round(self.random.uniform(90.0, 105.0), 1)
            vibration = round(self.random.uniform(5.0, 8.5), 2)
            pressure = round(self.random.uniform(2.0, 5.5), 2)
        elif fault_type == "vibration":
            temp = round(self.random.uniform(70.0, 86.0), 1)
            vibration = round(self.random.uniform(8.0, 12.0), 2)
            pressure = round(self.random.uniform(2.0, 5.5), 2)
        elif fault_type == "pressure":
            temp = round(self.random.uniform(65.0, 85.0), 1)
            vibration = round(self.random.uniform(2.0, 6.0), 2)
            pressure = round(self.random.uniform(7.0, 9.5), 2)
        else:
            raise ValueError(f"Unknown fault_type: {fault_type}")

        return MachineReading(
            machine_id=machine_id,
            machine_name=self.MACHINES[machine_id],
            temperature_c=temp,
            vibration_mm_s=vibration,
            pressure_bar=pressure,
            status="ABNORMAL",
            timestamp=self._now(),
        )

    def get_reading(self, machine_id: str, simulate_fault: bool = False, fault_type: str = "overheat") -> Dict:
        reading = (
            self.generate_abnormal_reading(machine_id, fault_type=fault_type)
            if simulate_fault
            else self.generate_normal_reading(machine_id)
        )
        return reading.to_dict()

    def _validate_machine(self, machine_id: str) -> None:
        if machine_id not in self.MACHINES:
            raise ValueError(f"Unknown machine_id: {machine_id}")

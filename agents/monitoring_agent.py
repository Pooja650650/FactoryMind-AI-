from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class MonitoringReport:
    agent: str
    machine_id: str
    machine_name: str
    timestamp: str
    temperature_c: float
    vibration_mm_s: float
    pressure_bar: float
    anomaly_detected: bool
    severity: str
    issues: List[str]
    summary: str

    def to_dict(self) -> Dict:
        return asdict(self)


class MonitoringAgent:
    """Monitors sensor readings and detects abnormal operating conditions."""

    name = "Monitoring Agent"

    # Simulated thresholds (prototype only)
    TEMP_WARNING = 75.0
    TEMP_CRITICAL = 85.0
    VIBRATION_WARNING = 6.0
    VIBRATION_CRITICAL = 8.0
    PRESSURE_LOW = 1.5
    PRESSURE_HIGH = 7.0

    def analyze(self, reading: Dict) -> Dict:
        issues: List[str] = []
        severity = "NORMAL"

        temp = float(reading["temperature_c"])
        vib = float(reading["vibration_mm_s"])
        pressure = float(reading["pressure_bar"])

        # Temperature checks
        if temp >= self.TEMP_CRITICAL:
            issues.append(f"Temperature critical: {temp}°C (>= {self.TEMP_CRITICAL}°C)")
            severity = "CRITICAL"
        elif temp >= self.TEMP_WARNING:
            issues.append(f"Temperature warning: {temp}°C (>= {self.TEMP_WARNING}°C)")
            severity = "WARNING"

        # Vibration checks
        if vib >= self.VIBRATION_CRITICAL:
            issues.append(f"Vibration critical: {vib} mm/s (>= {self.VIBRATION_CRITICAL} mm/s)")
            severity = "CRITICAL"
        elif vib >= self.VIBRATION_WARNING:
            issues.append(f"Vibration warning: {vib} mm/s (>= {self.VIBRATION_WARNING} mm/s)")
            if severity != "CRITICAL":
                severity = "WARNING"

        # Pressure checks
        if pressure > self.PRESSURE_HIGH:
            issues.append(f"Pressure high: {pressure} bar (> {self.PRESSURE_HIGH} bar)")
            if severity != "CRITICAL":
                severity = "WARNING"
        elif pressure < self.PRESSURE_LOW:
            issues.append(f"Pressure low: {pressure} bar (< {self.PRESSURE_LOW} bar)")
            if severity != "CRITICAL":
                severity = "WARNING"

        anomaly_detected = len(issues) > 0
        if not anomaly_detected:
            summary = f"{reading['machine_name']} ({reading['machine_id']}) operating within normal simulated limits."
        else:
            summary = (
                f"{reading['machine_name']} ({reading['machine_id']}) shows {severity.lower()} condition: "
                + "; ".join(issues)
            )

        report = MonitoringReport(
            agent=self.name,
            machine_id=reading["machine_id"],
            machine_name=reading["machine_name"],
            timestamp=reading["timestamp"],
            temperature_c=temp,
            vibration_mm_s=vib,
            pressure_bar=pressure,
            anomaly_detected=anomaly_detected,
            severity=severity,
            issues=issues,
            summary=summary,
        )
        return report.to_dict()

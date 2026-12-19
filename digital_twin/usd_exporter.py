"""OpenUSD digital-twin exporter for FactoryMind AI.

Writes a real, loadable OpenUSD scene (`.usda`, the ASCII flavour of USD) that
represents the factory floor and encodes live agent state onto the machine prims.

Why this matters for the architecture
-------------------------------------
OpenUSD is the interchange layer between the agent system and NVIDIA Omniverse.
The Orchestration Agent emits an event; this exporter translates that event into
scene state (prim colour + custom `factorymind:*` attributes). Omniverse (or any
USD-aware tool: usdview, Isaac Sim, Blender) can then open the same file and
render the factory with live alert status.

Because `.usda` is a plain-text format, this runs with the Python standard
library alone -- no `usd-core`, no Omniverse installation required. Writing the
file is genuine OpenUSD output, not a mock-up.

Production evolution
--------------------
In a deployed system this exporter would be replaced by live stage edits over
Omniverse Nucleus (`omni.client` / `pxr.Usd`) so the twin updates in real time
instead of being re-exported per event.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# Visual encoding of agent-detected state, as linear RGB for primvars:displayColor.
SEVERITY_COLORS: Dict[str, tuple] = {
    "NORMAL": (0.10, 0.70, 0.25),   # green  - healthy
    "WARNING": (0.95, 0.60, 0.05),  # amber  - attention needed
    "CRITICAL": (0.85, 0.10, 0.10),  # red    - critical alert
    "UNKNOWN": (0.45, 0.45, 0.45),  # grey   - no data yet
}

# Physical layout of the simulated production line (metres).
MACHINE_LAYOUT: Dict[str, Dict] = {
    "M-01": {"translate": (-4.0, 0.0, 0.0), "scale": (1.6, 1.6, 1.6), "line": "ProductionLine_A"},
    "M-02": {"translate": (0.0, 0.0, 0.0), "scale": (1.3, 1.1, 1.3), "line": "ProductionLine_A"},
    "M-03": {"translate": (4.0, 0.0, 0.0), "scale": (2.4, 0.5, 1.0), "line": "ProductionLine_B"},
}

DEFAULT_OUTPUT = Path("digital_twin/factory_scene.usda")


def _prim_name(machine_id: str) -> str:
    """USD prim names must be valid identifiers: 'M-01' -> 'M_01'."""
    return machine_id.replace("-", "_")


def _fmt3(values: Iterable[float]) -> str:
    return "(" + ", ".join(f"{float(v):.4f}" for v in values) + ")"


def _escape(value: object) -> str:
    """Escape a value for a USD string attribute."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


class USDSceneExporter:
    """Builds an OpenUSD stage describing the factory and its live agent state."""

    def __init__(self, output_path: str | Path = DEFAULT_OUTPUT):
        self.output_path = Path(output_path)

    # ------------------------------------------------------------------ state
    @staticmethod
    def build_machine_states(machines: List[Dict], events: List[Dict]) -> Dict[str, Dict]:
        """Collapse the event history into the latest known state per machine.

        `events` may be newest-first or oldest-first; we sort defensively by
        `created_at` so the newest event always wins.
        """
        states: Dict[str, Dict] = {
            m["machine_id"]: {
                "machine_id": m["machine_id"],
                "machine_name": m["machine_name"],
                "severity": "UNKNOWN",
                "failure_risk": "UNKNOWN",
                "risk_score": 0,
                "temperature_c": 0.0,
                "vibration_mm_s": 0.0,
                "pressure_bar": 0.0,
                "recommended_action": "NONE",
                "workflow_status": "NO_DATA",
                "approval_status": "NOT_REQUIRED",
                "event_id": "",
                "updated_at": "",
            }
            for m in machines
        }

        for event in sorted(events, key=lambda e: str(e.get("created_at", ""))):
            machine_id = event.get("machine_id")
            if machine_id not in states:
                continue
            monitoring = event.get("monitoring_report", {})
            prediction = event.get("prediction_report", {})
            decision = event.get("decision_report", {})
            orchestration = event.get("orchestration_report", {})
            states[machine_id].update(
                {
                    "severity": monitoring.get("severity", "UNKNOWN"),
                    "failure_risk": prediction.get("failure_risk", "UNKNOWN"),
                    "risk_score": prediction.get("risk_score", 0),
                    "temperature_c": monitoring.get("temperature_c", 0.0),
                    "vibration_mm_s": monitoring.get("vibration_mm_s", 0.0),
                    "pressure_bar": monitoring.get("pressure_bar", 0.0),
                    "recommended_action": decision.get("recommended_action", "NONE"),
                    "workflow_status": orchestration.get("workflow_status", "NO_DATA"),
                    "approval_status": orchestration.get("approval_status", "NOT_REQUIRED"),
                    "event_id": event.get("event_id", ""),
                    "updated_at": event.get("created_at", ""),
                }
            )
        return states

    # ------------------------------------------------------------------ build
    def build_stage(self, machine_states: Dict[str, Dict]) -> str:
        generated_at = datetime.now(timezone.utc).isoformat()
        critical = [s for s in machine_states.values() if s["severity"] == "CRITICAL"]
        warning = [s for s in machine_states.values() if s["severity"] == "WARNING"]

        lines: List[str] = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "Factory"',
            "    metersPerUnit = 1",
            '    upAxis = "Y"',
            f'    doc = "FactoryMind AI digital twin - generated {generated_at}"',
            ")",
            "",
            'def Xform "Factory" (',
            '    kind = "assembly"',
            ")",
            "{",
            f'    custom string factorymind:generatedAt = "{generated_at}"',
            f"    custom int factorymind:criticalMachineCount = {len(critical)}",
            f"    custom int factorymind:warningMachineCount = {len(warning)}",
            f"    custom int factorymind:machineCount = {len(machine_states)}",
            '    custom string factorymind:source = "FactoryMind AI multi-agent orchestration system"',
            "",
            '    def Scope "Environment"',
            "    {",
            '        def Mesh "FactoryFloor"',
            "        {",
            "            int[] faceVertexCounts = [4]",
            "            int[] faceVertexIndices = [0, 1, 2, 3]",
            "            point3f[] points = [(-8, 0, -5), (8, 0, -5), (8, 0, 5), (-8, 0, 5)]",
            "            color3f[] primvars:displayColor = [(0.82, 0.82, 0.85)]",
            "        }",
            "",
            '        def DistantLight "KeyLight"',
            "        {",
            "            float inputs:intensity = 2500",
            '            double3 xformOp:rotateXYZ = (-45, 0, 0)',
            '            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]',
            "        }",
            "    }",
            "",
        ]

        # Group machines by production line so the stage mirrors the real plant.
        lines_by_name: Dict[str, List[str]] = {}
        for machine_id in machine_states:
            layout = MACHINE_LAYOUT.get(machine_id, {})
            lines_by_name.setdefault(layout.get("line", "ProductionLine_A"), []).append(machine_id)

        for line_name in sorted(lines_by_name):
            lines.append(f'    def Xform "{line_name}" (')
            lines.append('        kind = "group"')
            lines.append("    )")
            lines.append("    {")
            for machine_id in sorted(lines_by_name[line_name]):
                lines.extend(self._machine_prim(machine_states[machine_id], indent=8))
            lines.append("    }")
            lines.append("")

        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _machine_prim(self, state: Dict, indent: int) -> List[str]:
        pad = " " * indent
        machine_id = state["machine_id"]
        layout = MACHINE_LAYOUT.get(machine_id, {"translate": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0)})
        severity = state.get("severity", "UNKNOWN")
        color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["UNKNOWN"])
        translate = layout["translate"]
        scale = layout["scale"]
        is_alert = severity in {"WARNING", "CRITICAL"}

        out = [
            f'{pad}def Xform "{_prim_name(machine_id)}" (',
            f'{pad}    kind = "component"',
            f"{pad})",
            f"{pad}{{",
            # --- agent-produced state, carried on the USD prim itself ---------
            f'{pad}    custom string factorymind:machineId = "{_escape(machine_id)}"',
            f'{pad}    custom string factorymind:machineName = "{_escape(state.get("machine_name"))}"',
            f'{pad}    custom string factorymind:severity = "{_escape(severity)}"',
            f'{pad}    custom string factorymind:failureRisk = "{_escape(state.get("failure_risk"))}"',
            f'{pad}    custom int factorymind:riskScore = {int(state.get("risk_score") or 0)}',
            f'{pad}    custom float factorymind:temperatureC = {float(state.get("temperature_c") or 0):.2f}',
            f'{pad}    custom float factorymind:vibrationMmS = {float(state.get("vibration_mm_s") or 0):.2f}',
            f'{pad}    custom float factorymind:pressureBar = {float(state.get("pressure_bar") or 0):.2f}',
            f'{pad}    custom string factorymind:recommendedAction = "{_escape(state.get("recommended_action"))}"',
            f'{pad}    custom string factorymind:workflowStatus = "{_escape(state.get("workflow_status"))}"',
            f'{pad}    custom string factorymind:approvalStatus = "{_escape(state.get("approval_status"))}"',
            f'{pad}    custom string factorymind:lastEventId = "{_escape(state.get("event_id"))}"',
            f'{pad}    custom string factorymind:updatedAt = "{_escape(state.get("updated_at"))}"',
            f"{pad}    custom bool factorymind:alertActive = {1 if is_alert else 0}",
            "",
            f'{pad}    double3 xformOp:translate = {_fmt3(translate)}',
            f'{pad}    uniform token[] xformOpOrder = ["xformOp:translate"]',
            "",
            # --- geometry, coloured by the Monitoring Agent severity ----------
            f'{pad}    def Cube "Body"',
            f"{pad}    {{",
            f"{pad}        double size = 1",
            f"{pad}        color3f[] primvars:displayColor = [{_fmt3(color)}]",
            f'{pad}        float3 xformOp:scale = {_fmt3(scale)}',
            f'{pad}        double3 xformOp:translate = (0, {scale[1] / 2:.4f}, 0)',
            f'{pad}        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            f"{pad}    }}",
        ]

        # Alert beacon: only authored when an agent actually raised an alert, so
        # the twin visually reflects the orchestration outcome.
        if is_alert:
            beacon_y = scale[1] + 0.9
            out.extend(
                [
                    "",
                    f'{pad}    def Sphere "AlertBeacon"',
                    f"{pad}    {{",
                    f"{pad}        double radius = 0.35",
                    f"{pad}        color3f[] primvars:displayColor = [{_fmt3(color)}]",
                    f'{pad}        double3 xformOp:translate = (0, {beacon_y:.4f}, 0)',
                    f'{pad}        uniform token[] xformOpOrder = ["xformOp:translate"]',
                    f'{pad}        custom string factorymind:alertLevel = "{_escape(severity)}"',
                    f'{pad}        custom string factorymind:alertAction = '
                    f'"{_escape(state.get("recommended_action"))}"',
                    f"{pad}    }}",
                ]
            )

        out.append(f"{pad}}}")
        out.append("")
        return out

    # ----------------------------------------------------------------- export
    def export(self, machines: List[Dict], events: List[Dict]) -> Dict:
        """Build the stage from agent events and write it to disk."""
        states = self.build_machine_states(machines, events)
        usda = self.build_stage(states)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(usda, encoding="utf-8")
        return {
            "ok": True,
            "path": str(self.output_path),
            "machines_exported": len(states),
            "critical": [s["machine_id"] for s in states.values() if s["severity"] == "CRITICAL"],
            "warning": [s["machine_id"] for s in states.values() if s["severity"] == "WARNING"],
            "usda": usda,
        }


def export_scene(
    machines: List[Dict],
    events: List[Dict],
    output_path: Optional[str | Path] = None,
) -> Dict:
    """Module-level convenience wrapper."""
    return USDSceneExporter(output_path or DEFAULT_OUTPUT).export(machines, events)

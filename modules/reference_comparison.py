"""Compares detected joint angles against expert-configured asana reference targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from modules.angle_calculation import AngleMeasurement


@dataclass
class JointComparison:
    """Comparison result for a single asana-specific joint measurement."""

    joint_key: str
    label: str
    current_angle: Optional[float]
    target_angle: float
    min_acceptable: float
    max_acceptable: float
    safe_min: float
    safe_max: float
    deviation_deg: Optional[float]  # Distance outside acceptable band (0 if inside)
    signed_offset_from_target: Optional[float]
    direction_needed: str  # "in_range" | "increase" | "decrease" | "unable"
    status: str  # "correct" | "minor" | "significant" | "unable"
    weight: float
    priority: int
    confidence: float
    coordinate_basis: str
    arrow_hint: Optional[str]
    instruction: str
    landmarks: List[str]
    measurement_type: str


class ReferenceComparator:
    """Compares actual joint measurements with asana-specific target ranges."""

    def __init__(self, hysteresis_deg: float = 2.0) -> None:
        self.hysteresis_deg = float(hysteresis_deg)

    TOLERANCE_SCALES: Dict[str, float] = {
        "Gentle": 1.45,
        "Standard": 1.0,
        "Strict": 0.70,
    }

    def compare(
        self,
        measurements: Dict[str, AngleMeasurement],
        asana_config: Dict[str, Any],
        previous_statuses: Optional[Dict[str, str]] = None,
        tolerance_mode: str = "Standard",
    ) -> Dict[str, JointComparison]:
        targets = asana_config.get("joint_targets", {})
        results: Dict[str, JointComparison] = {}
        prev = previous_statuses or {}
        scale = self.TOLERANCE_SCALES.get(tolerance_mode, 1.0)

        for joint_key, spec in targets.items():
            meas = measurements.get(joint_key)
            target = float(spec["target_angle"])
            base_min = float(spec["min_acceptable"])
            base_max = float(spec["max_acceptable"])
            half_band_low = (target - base_min) * scale
            half_band_high = (base_max - target) * scale
            min_acc = target - half_band_low
            max_acc = target + half_band_high
            minor_tol = float(spec.get("minor_tolerance", 10.0)) * scale
            safe_min = float(spec.get("safe_min", min_acc - 15.0))
            safe_max = float(spec.get("safe_max", max_acc + 15.0))
            weight = float(spec.get("weight", 0.15))
            priority = int(spec.get("priority", 3))
            label = str(spec.get("label", joint_key))
            lm_names = list(spec.get("landmarks", []))
            m_type = str(spec.get("measurement_type", "3d_world_angle"))

            if meas is None or not meas.reliable or meas.angle_deg is None:
                results[joint_key] = JointComparison(
                    joint_key=joint_key,
                    label=label,
                    current_angle=None,
                    target_angle=target,
                    min_acceptable=min_acc,
                    max_acceptable=max_acc,
                    safe_min=safe_min,
                    safe_max=safe_max,
                    deviation_deg=None,
                    signed_offset_from_target=None,
                    direction_needed="unable",
                    status="unable",
                    weight=weight,
                    priority=priority,
                    confidence=meas.confidence if meas else 0.0,
                    coordinate_basis=meas.coordinate_basis if meas else "unavailable",
                    arrow_hint=None,
                    instruction=f"{label}: landmark visibility too low to assess reliably.",
                    landmarks=lm_names,
                    measurement_type=m_type,
                )
                continue

            cur = float(meas.angle_deg)
            signed_offset = cur - target

            # Apply mild hysteresis when transitioning out of "correct" to reduce flicker.
            hyst = self.hysteresis_deg if prev.get(joint_key) == "correct" else 0.0

            if (min_acc - hyst) <= cur <= (max_acc + hyst):
                deviation = 0.0
                direction = "in_range"
                status = "correct"
                arrow_hint = None
                instruction = f"{label} is within the target range ({min_acc:.0f}°–{max_acc:.0f}°)."
            elif cur < min_acc:
                deviation = min_acc - cur
                direction = "increase"
                status = "minor" if deviation <= minor_tol else "significant"
                arrow_hint = spec.get("arrow_on_increase")
                instruction = str(spec.get("increase_instruction", f"Gradually increase {label}."))
            else:
                deviation = cur - max_acc
                direction = "decrease"
                status = "minor" if deviation <= minor_tol else "significant"
                arrow_hint = spec.get("arrow_on_decrease")
                instruction = str(spec.get("decrease_instruction", f"Gradually adjust {label} toward target."))

            # Respect expert-defined safe movement limits.
            if cur < safe_min or cur > safe_max:
                instruction += " Stay within a pain-free, safe range of motion."

            results[joint_key] = JointComparison(
                joint_key=joint_key,
                label=label,
                current_angle=cur,
                target_angle=target,
                min_acceptable=min_acc,
                max_acceptable=max_acc,
                safe_min=safe_min,
                safe_max=safe_max,
                deviation_deg=deviation,
                signed_offset_from_target=signed_offset,
                direction_needed=direction,
                status=status,
                weight=weight,
                priority=priority,
                confidence=meas.confidence,
                coordinate_basis=meas.coordinate_basis,
                arrow_hint=arrow_hint,
                instruction=instruction,
                landmarks=lm_names,
                measurement_type=m_type,
            )

        return results

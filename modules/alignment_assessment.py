"""Weighted alignment scoring engine separating alignment quality from measurement coverage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

from modules.reference_comparison import JointComparison
from utils.helpers import load_alignment_rules


@dataclass
class AlignmentAssessmentResult:
    """Overall posture assessment score, classification, and reliability metrics."""

    overall_score: Optional[float]  # 0..100 or None when coverage too low
    classification: str  # "Correct Alignment" | "Slight Misalignment" | "Significant Misalignment" | "Unable to Assess"
    measurement_coverage: float  # 0..1 fraction of weighted joints measurable
    mean_confidence: float  # 0..1 average landmark visibility across measured joints
    assessed_joint_count: int
    total_joint_count: int
    validation_status: str  # "provisional" | "expert_reviewed" | "expert_validated"
    joint_scores: Dict[str, Optional[float]]


class AlignmentAssessor:
    """Computes weighted 0-100 posture scores without penalizing occluded landmarks as errors."""

    def __init__(self) -> None:
        rules = load_alignment_rules().get("scoring", {})
        self.correct_threshold = float(rules.get("correct_threshold", 82.0))
        self.minor_threshold = float(rules.get("minor_threshold", 55.0))
        self.min_coverage = float(rules.get("min_coverage_for_valid_score", 0.50))
        self.decay_rate = float(rules.get("angle_decay_rate", 2.4))
        self.labels = rules.get(
            "classification_labels",
            {
                "correct": "Correct Alignment",
                "minor": "Slight Misalignment",
                "significant": "Significant Misalignment",
                "unable": "Unable to Assess",
            },
        )

    def evaluate(
        self,
        comparisons: Dict[str, JointComparison],
        asana_config: Dict[str, Any],
    ) -> AlignmentAssessmentResult:
        total_joints = len(comparisons)
        if total_joints == 0:
            return AlignmentAssessmentResult(
                overall_score=None,
                classification=self.labels["unable"],
                measurement_coverage=0.0,
                mean_confidence=0.0,
                assessed_joint_count=0,
                total_joint_count=0,
                validation_status=asana_config.get("validation_status", "provisional"),
                joint_scores={},
            )

        total_weight = sum(c.weight for c in comparisons.values()) or 1.0
        measurable_weight = 0.0
        weighted_score_sum = 0.0
        confidences = []
        joint_scores: Dict[str, Optional[float]] = {}

        for key, comp in comparisons.items():
            if comp.status == "unable" or comp.deviation_deg is None:
                joint_scores[key] = None
                continue

            # Score is 100 inside acceptable range; decays smoothly with deviation outside range
            dev = max(0.0, float(comp.deviation_deg))
            if dev <= 0.0:
                j_score = 100.0
            else:
                j_score = 100.0 * math.exp(-dev / (12.0 * (2.4 / max(self.decay_rate, 0.5))))
                j_score = max(0.0, min(100.0, j_score))

            joint_scores[key] = round(j_score, 1)
            measurable_weight += comp.weight
            weighted_score_sum += comp.weight * j_score
            confidences.append(comp.confidence)

        coverage = measurable_weight / total_weight
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        assessed_count = len(confidences)
        val_status = str(asana_config.get("validation_status", "provisional"))

        # Never invent a high score when major body segments are unreadable.
        if coverage < self.min_coverage or assessed_count == 0:
            return AlignmentAssessmentResult(
                overall_score=None,
                classification=self.labels["unable"],
                measurement_coverage=round(coverage, 3),
                mean_confidence=round(mean_conf, 3),
                assessed_joint_count=assessed_count,
                total_joint_count=total_joints,
                validation_status=val_status,
                joint_scores=joint_scores,
            )

        overall = round(weighted_score_sum / measurable_weight, 1)

        if overall >= self.correct_threshold and all(
            c.status in ("correct", "unable") for c in comparisons.values()
        ):
            classification = self.labels["correct"]
        elif overall >= self.correct_threshold:
            classification = self.labels["correct"]
        elif overall >= self.minor_threshold:
            classification = self.labels["minor"]
        else:
            classification = self.labels["significant"]

        return AlignmentAssessmentResult(
            overall_score=overall,
            classification=classification,
            measurement_coverage=round(coverage, 3),
            mean_confidence=round(mean_conf, 3),
            assessed_joint_count=assessed_count,
            total_joint_count=total_joints,
            validation_status=val_status,
            joint_scores=joint_scores,
        )

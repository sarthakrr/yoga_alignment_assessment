"""Asana library management, reference video lookup, and expert-review updates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from utils.helpers import (
    PROJECT_ROOT,
    load_asana_configs,
    save_asana_configs,
    utc_iso_now,
)


class AsanaLibrary:
    """Provides access to the eight therapeutic yoga asanas and their configurations."""

    def __init__(self) -> None:
        self._raw: Dict[str, Any] = load_asana_configs()

    def reload(self) -> None:
        self._raw = load_asana_configs()

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._raw.get("metadata", {})

    def list_asana_ids(self) -> List[str]:
        return list(self._raw.get("asanas", {}).keys())

    def list_asanas(self) -> List[Dict[str, Any]]:
        return list(self._raw.get("asanas", {}).values())

    def get_asana(self, asana_id: str) -> Dict[str, Any]:
        asanas = self._raw.get("asanas", {})
        if asana_id not in asanas:
            raise KeyError(f"Unknown asana id: {asana_id}")
        return asanas[asana_id]

    def get_reference_video_path(self, asana_id: str) -> Path:
        asana = self.get_asana(asana_id)
        rel = asana.get("reference_video", f"assets/reference_videos/{asana_id}.mp4")
        return PROJECT_ROOT / rel

    def has_valid_reference_video(self, asana_id: str) -> bool:
        """Return True if an instructor MP4 demonstration clip exists and is non-empty."""
        path = self.get_reference_video_path(asana_id)
        return path.exists() and path.is_file() and path.stat().st_size > 1024

    def update_expert_configuration(
        self,
        asana_id: str,
        joint_updates: Dict[str, Dict[str, float]],
        validation_status: str,
        reviewer_name: str,
        expert_notes: str,
    ) -> Dict[str, Any]:
        """Update joint target ranges and validation provenance for an asana."""
        if validation_status not in ("provisional", "expert_reviewed", "expert_validated"):
            raise ValueError(f"Invalid validation status: {validation_status}")

        asana = self.get_asana(asana_id)
        targets = asana.get("joint_targets", {})
        for joint_key, vals in joint_updates.items():
            if joint_key in targets:
                for field in ("target_angle", "min_acceptable", "max_acceptable", "safe_min", "safe_max"):
                    if field in vals and vals[field] is not None:
                        targets[joint_key][field] = float(vals[field])

        asana["validation_status"] = validation_status
        asana["expert_reviewer"] = reviewer_name.strip() or None
        asana["last_reviewed"] = utc_iso_now()
        asana["expert_notes"] = expert_notes.strip()

        save_asana_configs(self._raw)
        return asana

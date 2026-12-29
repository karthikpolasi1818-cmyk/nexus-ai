from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NexusConfig:
    version: str = "6.8.0"
    engine_version: str = "6.8.0"

    max_upload_mb: int = 250
    max_preview_rows: int = 20
    max_categories_per_column: int = 25

    anomaly_contamination: float = 0.05
    minimum_group_size: int = 3
    maximum_groups_to_analyze: int = 20

    correlation_threshold: float = 0.30
    high_loss_threshold: float = 0.05


CONFIG = NexusConfig()

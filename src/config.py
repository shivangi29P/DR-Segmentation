"""Shared settings for reproducible DR experiments."""

from dataclasses import asdict, dataclass
from pathlib import Path


CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


@dataclass
class ExperimentConfig:
    image_size: int = 300
    num_classes: int = 5
    batch_size: int = 12
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    patience: int = 5
    dropout: float = 0.30
    focal_gamma: float = 2.0
    output_root: str = "outputs"

    def as_dict(self) -> dict:
        return asdict(self)

    def experiment_dir(self, dataset_name: str, model_name: str) -> Path:
        return Path(self.output_root) / dataset_name.lower() / model_name.lower()

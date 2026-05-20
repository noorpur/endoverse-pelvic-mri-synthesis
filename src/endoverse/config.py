from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass
class ExperimentConfig:
    """Experiment configuration.

    Defaults are tuned for a MacBook M2/M3 style local run. The project can
    scale upward on a cloud GPU by increasing image_size, max_subjects, and
    model width.
    """

    dataset_url: str = "https://zenodo.org/records/13749613/files/UT-EndoMRI.zip?download=1"
    dataset_name: str = "UT-EndoMRI"

    # Cross-sequence generation task.
    source_sequence: str = "T1FS"
    target_sequence: str = "T2FS"
    fallback_target_sequence: str = "T2"

    # Polished local preset.
    image_size: int = 160
    crop_size: int = 192
    use_foreground_crop: bool = True
    context_slices: int = 3
    max_subjects: int = 24

    # Stable Apple-Silicon training.
    epochs: int = 80
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 16
    seed: int = 42
    num_workers: int = 0

    # Checkerboard-free model capacity.
    hidden_channels: int = 40
    latent_dim: int = 160
    transformer_depth: int = 3
    num_heads: int = 4

    # Loss weights favor structure and stable optimization.
    recon_weight: float = 0.8
    cycle_weight: float = 0.15
    ssim_weight: float = 0.45
    edge_weight: float = 0.25
    mask_weight: float = 1.5

    project_root: str = "."
    device: str = "auto"

    def to_dict(self):
        return asdict(self)

    def paths(self):
        root = Path(self.project_root)
        return {
            "root": root,
            "data": root / "data",
            "raw_zip": root / "data" / "UT-EndoMRI.zip",
            "extracted": root / "data" / "UT-EndoMRI_extracted",
            "cache": root / "results" / "cache",
            "results": root / "results",
            "figures": root / "figures",
            "analysis": root / "analysis",
            "models": root / "results" / "models",
        }

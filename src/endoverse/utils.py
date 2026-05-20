import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    """Set random seeds for reproducible-ish experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto"):
    """Resolve best device: CUDA, then Apple MPS, then CPU."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_dirs(paths: dict):
    """Create project output directories."""
    for key, value in paths.items():
        if key == "raw_zip":
            value.parent.mkdir(parents=True, exist_ok=True)
        elif isinstance(value, Path):
            value.mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    """Save a Python object as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path):
    """Load JSON from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

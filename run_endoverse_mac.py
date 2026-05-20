"""Run EndoVerse v10 from the terminal on a MacBook.

Usage:
    python run_endoverse_mac.py

The script downloads/prepares data, trains the model, evaluates it,
and writes figures, results, and analysis into the project folders.
"""

from pathlib import Path
import json
import time

from endoverse.config import ExperimentConfig
from endoverse.experiment import run_full_experiment
from endoverse.utils import resolve_device, set_seed, save_json


def main():
    project_root = Path(__file__).resolve().parent

    config = ExperimentConfig(
        project_root=str(project_root),
        image_size=160,
        crop_size=192,
        max_subjects=24,
        epochs=100,
        batch_size=4,
        learning_rate=5e-5,
        patience=20,
        hidden_channels=40,
        latent_dim=160,
        transformer_depth=3,
        num_heads=4,
        recon_weight=0.8,
        cycle_weight=0.15,
        ssim_weight=0.35,
        edge_weight=0.20,
        mask_weight=1.5,
        num_workers=0,
        seed=42,
    )

    set_seed(config.seed)
    device = resolve_device(config.device)

    print("EndoVerse v10 terminal run")
    print("Project root:", project_root)
    print("Resolved device:", device)
    print(json.dumps(config.to_dict(), indent=2))

    save_json(config.to_dict(), project_root / "results" / "config.json")

    start = time.perf_counter()
    experiment = run_full_experiment(config)
    elapsed = time.perf_counter() - start

    print("\nExperiment finished.")
    print(f"Elapsed time: {elapsed / 60:.2f} minutes")
    print("\nMetrics:")
    print(experiment["metrics"])
    print("\nGenerated analysis report:", experiment["analysis_report"])
    print("\nFigures:")
    for fig in experiment["summary"]["figures"]:
        print(" -", fig)


if __name__ == "__main__":
    main()

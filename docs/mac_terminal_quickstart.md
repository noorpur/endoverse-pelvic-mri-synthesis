# Mac Terminal Quickstart

## 1. Open Terminal

Use Spotlight search: press `Command + Space`, type `Terminal`, press Enter.

## 2. Go to Downloads

```bash
cd ~/Downloads
```

## 3. Unzip the project

```bash
unzip endoverse_pelvic_mri_world_model_repo_v9_mac_m2.zip
cd EndoVerse_pelvic_mri_world_model_repo
```

## 4. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements-mac.txt
pip install -e .
```

## 6. Check Apple Silicon acceleration

```bash
python - <<'PY'
import torch
print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())
PY
```

## 7. Run the project

```bash
python run_endoverse_mac.py
```

The first run downloads a large dataset zip. Later runs reuse local files.

## 8. View results

Open:

```text
figures/
results/
analysis/
```

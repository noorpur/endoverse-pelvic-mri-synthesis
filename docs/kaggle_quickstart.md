# Kaggle Quickstart

## 1. Create a Kaggle notebook

Go to Kaggle, click **Create** → **New Notebook**.

## 2. Turn on GPU and internet

Open the notebook settings panel.

- Accelerator: **GPU**
- Internet: **On**
- Persistence: keep default unless needed

## 3. Upload the repo zip

Use **Add Input** or the upload panel to add the EndoVerse zip.

## 4. Unzip inside Kaggle

Run this in the first Kaggle cell if the notebook is not already inside the repo:

```python
from pathlib import Path
import zipfile, shutil

zip_candidates = list(Path('/kaggle/input').glob('**/*endoverse*.zip')) + list(Path('/kaggle/working').glob('*endoverse*.zip'))
zip_path = zip_candidates[0]
out_dir = Path('/kaggle/working')
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(out_dir)
print('Extracted:', zip_path)
```

## 5. Open the notebook

Open:

```text
EndoVerse_pelvic_mri_world_model_repo/notebooks/EndoVerse_Pelvic_MRI_World_Model.ipynb
```

Run all cells.

## 6. Download results

After the notebook finishes, download:

```text
figures/
results/
analysis/
```

or zip the project from `/kaggle/working`.

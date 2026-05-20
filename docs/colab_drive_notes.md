# Colab and Google Drive notes

The notebook imports the local package through `sys.path` and does not require an editable pip install from Drive. This avoids failures from Drive folder names containing spaces, such as `EndoVerse_pelvic_mri_world_model_repo 2`.

If multiple copies exist in Drive, open the notebook from the intended folder. The bootstrap prints the exact project root and import path before training.

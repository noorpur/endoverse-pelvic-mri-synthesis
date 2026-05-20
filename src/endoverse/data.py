from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json, math, random, zipfile
from typing import List, Dict
import requests
import numpy as np
import nibabel as nib
from skimage.transform import resize
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader

SEQUENCE_ORDER = ["T1FS", "T2FS", "T2", "T1"]
MODALITY_TO_ID = {name: i for i, name in enumerate(SEQUENCE_ORDER)}

@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    split_manifest: dict
    cache_path: str
    dataset_sizes: dict

def _download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"Dataset zip already present: {dest}")
        return
    if dest.exists() and not str(url).startswith("http"):
        print(f"Offline/local dataset placeholder present: {dest}")
        return
    print(f"Downloading dataset to {dest} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="download") as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    print("Download complete.")

def _discover_subject_members(zf: zipfile.ZipFile) -> Dict[str, List[str]]:
    members = [m for m in zf.namelist() if m.endswith(".nii.gz")]
    grouped = {}
    for m in members:
        parts = Path(m).parts
        if len(parts) < 3:
            continue
        grouped.setdefault(parts[-2], []).append(m)
    return grouped

def _subject_sequences(paths: List[str]) -> Dict[str, str]:
    seqs = {}
    for p in paths:
        toks = Path(p).name.replace(".nii.gz", "").split("_")
        if len(toks) >= 2 and toks[1] in SEQUENCE_ORDER:
            seqs[toks[1]] = p
    return seqs


def _extract_needed_subjects(raw_zip: Path, extracted_root: Path, source_seq: str, target_seq: str, fallback_target: str, max_subjects: int):
    # v7 uses a new manifest name so older D1-heavy manifests are not reused accidentally.
    manifest_path = extracted_root / f"selected_subjects_v10_D2first_{source_seq}_to_{target_seq}_max{max_subjects}.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print(f"Using existing v10 extracted subset: {len(manifest['subjects'])} subjects")
        (extracted_root / "selected_subjects.json").write_text(json.dumps(manifest, indent=2))
        return manifest

    extracted_root.mkdir(parents=True, exist_ok=True)
    print("Scanning dataset archive for usable subjects; preferring standardized D2_TCPW subjects...")
    with zipfile.ZipFile(raw_zip) as zf:
        grouped = _discover_subject_members(zf)

        def subject_priority(item):
            subject, members = item
            joined = "/".join(members)
            # D2_TCPW is more standardized for cross-sequence modeling, so it comes first.
            d2 = 0 if ("D2_TCPW" in joined or subject.startswith("D2-")) else 1
            return (d2, subject)

        selected = []
        for subject, members in sorted(grouped.items(), key=subject_priority):
            seqs = _subject_sequences(members)
            if source_seq in seqs and (target_seq in seqs or fallback_target in seqs):
                target = target_seq if target_seq in seqs else fallback_target
                selected.append({"subject_id": subject, "source_seq": source_seq, "target_seq": target, "members": members})
            if len(selected) >= max_subjects:
                break

        print(f"Selected {len(selected)} subjects for the working subset.")
        for item in tqdm(selected, desc="extract subjects"):
            for member in item["members"]:
                dest = extracted_root / member
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(dest, "wb") as out:
                        out.write(src.read())

    manifest = {"subjects": selected}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    (extracted_root / "selected_subjects.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _normalize(vol):
    """Normalize a NIfTI volume safely into [0, 1].

    Clinical exports may contain NaN/Inf padding. Those values are cleaned
    before percentile normalization so cached slices never poison training.
    """
    vol = np.nan_to_num(vol.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p1, p99 = np.percentile(vol, [1, 99])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        p1, p99 = float(np.nanmin(vol)), float(np.nanmax(vol)) + 1e-6
    vol = np.clip(vol, p1, p99)
    denom = max(float(vol.max() - vol.min()), 1e-6)
    vol = (vol - vol.min()) / denom
    return np.nan_to_num(vol.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)

def _load_nifti(path: Path):
    return nib.load(str(path)).get_fdata()


def _resize_to_canvas(arr2d, canvas_size, is_mask=False):
    order = 0 if is_mask else 1
    arr2d = np.nan_to_num(arr2d, nan=0.0, posinf=1.0, neginf=0.0)
    out = resize(
        arr2d,
        (canvas_size, canvas_size),
        preserve_range=True,
        anti_aliasing=not is_mask,
        order=order,
    ).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    if is_mask:
        out = (out > 0.25).astype(np.float32)
    return out

def _bbox_from_foreground(src2d, tgt2d, mask2d=None, margin=18):
    # All inputs must already be on the same canvas.
    fg = (src2d > np.percentile(src2d, 55)) | (tgt2d > np.percentile(tgt2d, 55))
    if mask2d is not None and mask2d.shape == fg.shape and mask2d.sum() > 0:
        fg = fg | (mask2d > 0)
    coords = np.argwhere(fg)
    h, w = src2d.shape
    if coords.size == 0:
        return 0, h, 0, w
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    y0, x0 = max(0, y0 - margin), max(0, x0 - margin)
    y1, x1 = min(h, y1 + margin), min(w, x1 + margin)
    return y0, y1, x0, x1

def _crop_resize_canvas(arr2d, bbox, out_size, is_mask=False):
    y0, y1, x0, x1 = bbox
    crop = arr2d[y0:y1, x0:x1]
    order = 0 if is_mask else 1
    crop = np.nan_to_num(crop, nan=0.0, posinf=1.0, neginf=0.0)
    resized = resize(
        crop,
        (out_size, out_size),
        preserve_range=True,
        anti_aliasing=not is_mask,
        order=order,
    ).astype(np.float32)
    resized = np.nan_to_num(resized, nan=0.0, posinf=1.0, neginf=0.0)
    if is_mask:
        resized = (resized > 0.25).astype(np.float32)
    return resized

def _context_stack(vol, z, bbox, out_size, context, canvas_size):
    radius = context // 2
    chans = []
    for off in range(-radius, radius + 1):
        zz = int(np.clip(z + off, 0, vol.shape[-1] - 1))
        canvas = _resize_to_canvas(vol[..., zz], canvas_size, is_mask=False)
        chans.append(_crop_resize_canvas(canvas, bbox, out_size, is_mask=False))
    return np.stack(chans, axis=0).astype(np.float32)

def _find_subject_dir(extracted_root: Path, subject: str):
    matches = list(extracted_root.glob(f"**/{subject}"))
    if not matches:
        raise FileNotFoundError(f"Could not find extracted subject folder for {subject}")
    return matches[0]

def _build_pair_cache(extracted_root: Path, cache_dir: Path, config):
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = extracted_root / "selected_subjects.json"
    manifest = json.loads(manifest_path.read_text())
    cache_path = cache_dir / (
        f"v10_pairs_{config.source_sequence}_to_{config.target_sequence}_"
        f"size{config.image_size}_ctx{config.context_slices}_subjects{len(manifest['subjects'])}.npz"
    )
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        print(f"Using cached v10 slice pairs: {cache_path}")
        return cache_path, json.loads(meta_path.read_text())

    print("Building v10 polished geometry-safe 2.5D cropped slice cache...")
    sources, source_center, targets, masks, subj_ids, slice_ids, source_ids, target_ids = [], [], [], [], [], [], [], []
    for item in tqdm(manifest["subjects"], desc="materialize subjects"):
        subject = item["subject_id"]
        subject_dir = _find_subject_dir(extracted_root, subject)
        source_files = list(subject_dir.glob(f"*_{item['source_seq']}.nii.gz"))
        target_files = list(subject_dir.glob(f"*_{item['target_seq']}.nii.gz"))
        if not source_files or not target_files:
            print(f"  Skipping {subject}: missing source or target sequence")
            continue
        source_file, target_file = source_files[0], target_files[0]
        mask_candidates = list(subject_dir.glob("*_ov*.nii.gz")) + list(subject_dir.glob("*_ut*.nii.gz"))
        mask_file = mask_candidates[0] if mask_candidates else None

        src = _normalize(_load_nifti(source_file))
        tgt = _normalize(_load_nifti(target_file))
        mask = None
        if mask_file is not None:
            try:
                mask = (_load_nifti(mask_file) > 0).astype(np.float32)
            except Exception as exc:
                print(f"  Warning: could not load mask for {subject}: {exc!r}")

        depth_candidates = [src.shape[-1], tgt.shape[-1]]
        if mask is not None:
            depth_candidates.append(mask.shape[-1])
        depth = min(depth_candidates)
        if src.shape[-1] != tgt.shape[-1] or (mask is not None and mask.shape[-1] != depth):
            print(f"  Shape note for {subject}: source={src.shape}, target={tgt.shape}, mask={None if mask is None else mask.shape}; depth={depth}")

        canvas_size = max(int(config.crop_size), int(config.image_size))
        for z in range(depth):
            s2_raw, t2_raw = src[..., z], tgt[..., z]
            if np.std(s2_raw) < 0.02 or np.std(t2_raw) < 0.02:
                continue
            m2_raw = mask[..., z] if mask is not None and z < mask.shape[-1] else None

            # Geometry-safe canvas: source, target, and mask are resized to the same in-plane grid
            # before foreground selection and shared cropping.
            s2 = _resize_to_canvas(s2_raw, canvas_size, is_mask=False)
            t2 = _resize_to_canvas(t2_raw, canvas_size, is_mask=False)
            m2 = _resize_to_canvas(m2_raw, canvas_size, is_mask=True) if m2_raw is not None else None

            informative = (m2 is not None and m2.sum() > 5) or (np.std(s2) > 0.05 and np.std(t2) > 0.05)
            if not informative:
                continue

            bbox = _bbox_from_foreground(s2, t2, m2) if config.use_foreground_crop else (0, canvas_size, 0, canvas_size)
            s_stack = _context_stack(src, z, bbox, config.image_size, config.context_slices, canvas_size)
            t_center = _crop_resize_canvas(t2, bbox, config.image_size, is_mask=False)[None, ...]
            s_center = s_stack[config.context_slices // 2][None, ...]
            if m2 is None:
                m = np.zeros((1, config.image_size, config.image_size), dtype=np.float32)
            else:
                m = _crop_resize_canvas(m2, bbox, config.image_size, is_mask=True)[None, ...]
            sources.append(s_stack)
            source_center.append(s_center)
            targets.append(t_center)
            masks.append(m)
            subj_ids.append(subject)
            slice_ids.append(z)
            source_ids.append(MODALITY_TO_ID[item["source_seq"]])
            target_ids.append(MODALITY_TO_ID[item["target_seq"]])

    if not sources:
        raise RuntimeError("No paired slices were created. Check source/target sequence availability.")

    arrays = {
        "source": np.stack(sources).astype(np.float32),
        "source_center": np.stack(source_center).astype(np.float32),
        "target": np.stack(targets).astype(np.float32),
        "mask": np.stack(masks).astype(np.float32),
        "subject_id": np.array(subj_ids),
        "slice_idx": np.array(slice_ids),
        "source_id": np.array(source_ids, dtype=np.int64),
        "target_id": np.array(target_ids, dtype=np.int64),
    }
    print("Writing v10 slice-pair cache to disk...")
    np.savez(cache_path, **arrays)
    meta = {
        "num_samples": int(arrays["source"].shape[0]),
        "subjects": sorted(list(set(subj_ids))),
        "source_sequence": config.source_sequence,
        "target_sequence": config.target_sequence,
        "image_size": config.image_size,
        "context_slices": config.context_slices,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved cache: {cache_path} with {meta['num_samples']} slice pairs")
    return cache_path, meta

class PairedSliceDataset(Dataset):
    def __init__(self, npz_path: Path, indices: np.ndarray):
        data = np.load(npz_path, allow_pickle=True)
        self.source = data["source"][indices]
        self.source_center = data["source_center"][indices]
        self.target = data["target"][indices]
        self.mask = data["mask"][indices]
        self.subject_id = data["subject_id"][indices]
        self.slice_idx = data["slice_idx"][indices]
        self.source_id = data["source_id"][indices]
        self.target_id = data["target_id"][indices]

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        return {
            "source": torch.tensor(self.source[idx]),
            "source_center": torch.tensor(self.source_center[idx]),
            "target": torch.tensor(self.target[idx]),
            "mask": torch.tensor(self.mask[idx]),
            "source_id": torch.tensor(self.source_id[idx], dtype=torch.long),
            "target_id": torch.tensor(self.target_id[idx], dtype=torch.long),
            "subject_id": self.subject_id[idx],
            "slice_idx": int(self.slice_idx[idx]),
        }

def _split_subjects(subject_ids: List[str], seed: int):
    rng = random.Random(seed)
    unique = sorted(list(set(subject_ids)))
    rng.shuffle(unique)
    n = len(unique)
    if n < 5:
        n_test = 1
        n_val = 1 if n >= 3 else 0
    else:
        n_test = max(1, math.ceil(0.2 * n))
        n_val = max(1, math.ceil(0.2 * n))
        while n_test + n_val >= n:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
    test_subj = set(unique[:n_test])
    val_subj = set(unique[n_test:n_test + n_val])
    train_subj = set(unique[n_test + n_val:])
    return {"train": sorted(train_subj), "val": sorted(val_subj), "test": sorted(test_subj)}

def make_dataloaders(config):
    paths = config.paths()
    _download_file(config.dataset_url, paths["raw_zip"])
    _extract_needed_subjects(paths["raw_zip"], paths["extracted"], config.source_sequence, config.target_sequence, config.fallback_target_sequence, config.max_subjects)
    cache_path, cache_meta = _build_pair_cache(paths["extracted"], paths["cache"], config)
    data = np.load(cache_path, allow_pickle=True)
    subjects = data["subject_id"].tolist()
    split_manifest = _split_subjects(subjects, config.seed)
    split_indices = {name: np.array([i for i, s in enumerate(subjects) if s in subj], dtype=int) for name, subj in split_manifest.items()}

    train_ds = PairedSliceDataset(cache_path, split_indices["train"])
    val_ds = PairedSliceDataset(cache_path, split_indices["val"])
    test_ds = PairedSliceDataset(cache_path, split_indices["test"])

    # Kaggle GPUs benefit from pinned memory, but persistent workers can be brittle
    # when notebooks are restarted. Keep the loader simple and reproducible.
    loader_kwargs = dict(num_workers=config.num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, **loader_kwargs)

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        split_manifest=split_manifest,
        cache_path=str(cache_path),
        dataset_sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
    )

import numpy as np
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

def compute_image_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    maes, ssims, psnrs = [], [], []
    for yt, yp in zip(y_true, y_pred):
        yt = yt.squeeze()
        yp = yp.squeeze()
        maes.append(float(np.mean(np.abs(yt - yp))))
        ssims.append(float(structural_similarity(yt, yp, data_range=1.0)))
        psnrs.append(float(peak_signal_noise_ratio(yt, yp, data_range=1.0)))
    return {"mae": float(np.mean(maes)), "ssim": float(np.mean(ssims)), "psnr": float(np.mean(psnrs))}

def baseline_metrics(source_center: np.ndarray, target: np.ndarray):
    identity = np.clip(source_center, 0, 1)
    # Per-sample linear intensity matching as a stronger naive baseline.
    matched = []
    for src, tgt in zip(source_center, target):
        s, t = src.squeeze(), tgt.squeeze()
        s_mean, s_std = s.mean(), s.std() + 1e-6
        t_mean, t_std = t.mean(), t.std() + 1e-6
        m = np.clip((s - s_mean) / s_std * t_std + t_mean, 0, 1)
        matched.append(m[None, ...])
    matched = np.stack(matched).astype(np.float32)
    return {
        "identity_source": compute_image_metrics(target, identity),
        "linear_intensity_matched_source": compute_image_metrics(target, matched),
    }

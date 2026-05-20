from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def save_training_curves(history_df, out_path):
    """Save readable training curves.

    Extreme first-epoch warm-up spikes are clipped for visualization only.
    Raw values remain available in results/history.csv.
    """
    plot_df = history_df.copy()
    cols = [c for c in ["train_total_loss", "val_total_loss", "val_translation_l1"] if c in plot_df.columns]
    for col in cols:
        vals = np.asarray(plot_df[col].replace([np.inf, -np.inf], np.nan).dropna())
        if len(vals) > 0:
            cap = max(np.percentile(vals, 95) * 1.2, 1e-6)
            plot_df[col] = np.clip(plot_df[col], 0, cap)

    plt.figure(figsize=(8, 5))
    plt.plot(plot_df["epoch"], plot_df["train_total_loss"], label="train total")
    plt.plot(plot_df["epoch"], plot_df["val_total_loss"], label="validation total")
    if "val_translation_l1" in plot_df:
        plt.plot(plot_df["epoch"], plot_df["val_translation_l1"], label="validation translation L1")
    plt.xlabel("Epoch")
    plt.ylabel("Loss, clipped for readability")
    plt.title("Training dynamics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _select_indices_by_error(target, pred, n=6, mode="median"):
    errors = np.mean(np.abs(target - pred), axis=(1, 2, 3))
    order = np.argsort(errors)
    if mode == "best":
        return order[: min(n, len(order))]
    if mode == "worst":
        return order[-min(n, len(order)):]
    # median-ish, representative examples.
    if len(order) <= n:
        return order
    qs = np.linspace(0.25, 0.75, n)
    return np.array([order[int(q * (len(order) - 1))] for q in qs])


def save_translation_grid(source_center, target, pred, out_path, n=6, title="Representative cross-sequence synthesis"):
    idxs = _select_indices_by_error(target, pred, n=n, mode="median")
    fig, axes = plt.subplots(len(idxs), 4, figsize=(10, 2.4 * len(idxs)))
    if len(idxs) == 1:
        axes = np.expand_dims(axes, 0)
    for row, i in enumerate(idxs):
        err = np.abs(target[i, 0] - pred[i, 0])
        imgs = [source_center[i, 0], target[i, 0], pred[i, 0], err]
        labels = ["T1FS source", "T2FS target", "EndoVerse v10", "absolute error"]
        cmaps = ["gray", "gray", "gray", "magma"]
        for j, (img, lab, cmap) in enumerate(zip(imgs, labels, cmaps)):
            axes[row, j].imshow(img, cmap=cmap)
            axes[row, j].set_title(lab, fontsize=9)
            axes[row, j].axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_best_case_grid(source_center, target, pred, out_path, n=6):
    idxs = _select_indices_by_error(target, pred, n=n, mode="best")
    fig, axes = plt.subplots(len(idxs), 4, figsize=(10, 2.4 * len(idxs)))
    if len(idxs) == 1:
        axes = np.expand_dims(axes, 0)
    for row, i in enumerate(idxs):
        err = np.abs(target[i, 0] - pred[i, 0])
        imgs = [source_center[i, 0], target[i, 0], pred[i, 0], err]
        labels = ["T1FS source", "T2FS target", "EndoVerse v10", "absolute error"]
        cmaps = ["gray", "gray", "gray", "magma"]
        for j, (img, lab, cmap) in enumerate(zip(imgs, labels, cmaps)):
            axes[row, j].imshow(img, cmap=cmap)
            axes[row, j].set_title(lab, fontsize=9)
            axes[row, j].axis("off")
    fig.suptitle("Best held-out synthesis examples", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_baseline_comparison(source_center, target, pred, out_path, n=5):
    idxs = _select_indices_by_error(target, pred, n=n, mode="median")
    fig, axes = plt.subplots(len(idxs), 5, figsize=(12, 2.3 * len(idxs)))
    if len(idxs) == 1:
        axes = np.expand_dims(axes, 0)
    for row, i in enumerate(idxs):
        s = source_center[i, 0]
        t = target[i, 0]
        s_mean, s_std = s.mean(), s.std() + 1e-6
        t_mean, t_std = t.mean(), t.std() + 1e-6
        matched = np.clip((s - s_mean) / s_std * t_std + t_mean, 0, 1)
        imgs = [s, matched, t, pred[i, 0], np.abs(t - pred[i, 0])]
        labels = ["source", "linear matched", "target", "EndoVerse v10", "error"]
        cmaps = ["gray", "gray", "gray", "gray", "magma"]
        for j, (img, lab, cmap) in enumerate(zip(imgs, labels, cmaps)):
            axes[row, j].imshow(img, cmap=cmap)
            axes[row, j].set_title(lab, fontsize=8)
            axes[row, j].axis("off")
    fig.suptitle("Baseline comparison on representative held-out slices", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_error_map_grid(target, pred, out_path, n=6):
    idxs = _select_indices_by_error(target, pred, n=n, mode="median")
    fig, axes = plt.subplots(len(idxs), 2, figsize=(6, 2.4 * len(idxs)))
    if len(idxs) == 1:
        axes = np.expand_dims(axes, 0)
    for row, i in enumerate(idxs):
        err = np.abs(target[i, 0] - pred[i, 0])
        axes[row, 0].imshow(target[i, 0], cmap="gray")
        axes[row, 0].set_title("target")
        axes[row, 1].imshow(err, cmap="magma")
        axes[row, 1].set_title("absolute error")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    fig.suptitle("Where synthesis still differs from target", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_embedding_plot(embeddings, labels, out_path):
    """Save PCA plot of latent embeddings, robust to rare NaN values."""
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

    # If the latent space collapses, still write a useful diagnostic figure.
    if embeddings.ndim != 2 or embeddings.shape[0] < 3 or np.std(embeddings) < 1e-8:
        plt.figure(figsize=(7, 5))
        plt.text(0.5, 0.5, "Latent PCA unavailable: embeddings collapsed or non-finite",
                 ha="center", va="center", fontsize=11)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=220)
        plt.close()
        return

    pca = PCA(n_components=2)
    xy = pca.fit_transform(embeddings)
    plt.figure(figsize=(7, 5))
    labels = np.asarray(labels)
    for lab in np.unique(labels):
        idx = labels == lab
        plt.scatter(xy[idx, 0], xy[idx, 1], s=14, label=str(lab), alpha=0.75)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Latent representation PCA by held-out subject")
    plt.legend(title="subject", fontsize=7, ncol=1)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

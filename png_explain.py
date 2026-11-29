"""Visualize a finished PNG CNN experiment using its held-out test set.

Run AFTER png_train.py. Reports image-row sensitivity, not Hz-calibrated EEG bands.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SpectrogramCNN
from png_train import PNGDataset, VARIANTS, aggregate, predict, read_spectrogram_png
from train import metrics


def load_run(root, output, variant, batch_size, workers, device):
    run_dir = output / variant
    rows = pd.read_csv(output / "splits.csv", dtype={"prefix": str, "group": str})
    rows = rows[rows.partition == "test"].reset_index(drop=True)
    params = json.loads((run_dir / "normalization.json").read_text())
    shape = (params["height"], params["width"])
    dataset = PNGDataset(root, variant, rows, params["mean"], params["std"], shape=shape)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    model = SpectrogramCNN().to(device)
    weights = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(weights["model"])
    model.eval()
    return rows, dataset, loader, model, run_dir


def show_gradcam(model, dataset, variant, run_dir, device):
    """One correct held-out example per class, preferring high-confidence cases."""
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    probabilities = predict(model, loader, device)
    labels = dataset.rows.label.to_numpy()
    for label, name in ((0, "normal"), (1, "abnormal")):
        candidates = np.flatnonzero(labels == label)
        correct = candidates[((probabilities[candidates] >= 0.5).astype(int)) == label]
        if len(correct) == 0:
            print(f"No correctly classified {name} example; using highest-confidence example.")
            correct = candidates
        confidence = probabilities[correct] if label == 1 else (1.0 - probabilities[correct])
        i = int(correct[np.argmax(confidence)])
        x, _, _ = dataset[i]
        xx = x.unsqueeze(0).to(device).requires_grad_(True)
        with torch.enable_grad():
            features = model.features(xx)
            logit = model.head(features)
            grads = torch.autograd.grad(logit[0, label], features)[0]
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * features).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=xx.shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0]
            cam = (cam / cam.max().clamp_min(1e-12)).detach().cpu().numpy()
        row = dataset.rows.iloc[i]
        original = read_spectrogram_png(dataset.base / row.relative, dataset.shape)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True, sharey=True)
        ax[0].imshow(original, cmap="gray", origin="upper", aspect="auto")
        ax[0].set_title("Input PNG spectrogram")
        ax[1].imshow(original, cmap="gray", origin="upper", aspect="auto")
        ax[1].imshow(cam, cmap="inferno", origin="upper", aspect="auto",
                     vmin=0, vmax=1, alpha=0.55)
        ax[1].set_title(f"Grad-CAM for {name} (p={confidence.max():.3f})")
        for a in ax:
            a.set_xlabel("Time-axis pixel (not seconds)")
            a.set_ylabel("Frequency-axis pixel (not Hz)")
        fig.suptitle(f"{variant}: held-out {name} example")
        fig.tight_layout()
        fig.savefig(run_dir / f"gradcam_{name}.png", dpi=180)
        plt.close(fig)


@torch.no_grad()
def occlusion_scores(model, loader, rows, height, start, end, device):
    """Replace the selected frequency image rows with the training global mean."""
    model.eval()
    probabilities = np.zeros(len(rows), dtype=np.float64)
    for x, _, indices in loader:
        x = x.to(device)
        x[:, :, start:end, :] = 0.0  # zero is training-set mean after normalization
        probabilities[indices.numpy()] = model(x).softmax(dim=1)[:, 1].cpu().numpy()
    _, rec = aggregate(rows, probabilities)
    return metrics(rec.label, rec.prob_abnormal)


def frequency_experiment(model, rows, dataset, loader, run_dir, device,
                         band_rows=5, multiscale=False):
    base_p = predict(model, loader, device)
    _, original = aggregate(rows, base_p)
    baseline = metrics(original.label, original.prob_abnormal)
    height = dataset.shape[0]
    results = []
    for start in range(0, height, band_rows):
        end = min(start + band_rows, height)
        changed = occlusion_scores(model, loader, rows, height, start, end, device)
        results.append(dict(start_row=start, end_row_exclusive=end,
                            base_auroc=baseline["auroc"], masked_auroc=changed["auroc"],
                            auroc_drop=baseline["auroc"] - changed["auroc"],
                            balanced_accuracy_drop=baseline["balanced_accuracy"]
                                                   - changed["balanced_accuracy"]))
        print(f"  {run_dir.name}: image rows {start}..{end-1}: "
              f"AUROC drop {results[-1]['auroc_drop']:.4f}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(run_dir / "frequency_row_occlusion.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{int(r.start_row)}–{int(r.end_row_exclusive)-1}" for r in df.itertuples()]
    ax.bar(labels, df.auroc_drop, color="steelblue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Masked frequency-axis image rows (top to bottom; not Hz)",
           ylabel="Test recording AUROC drop",
           title="Row-band occlusion sensitivity (exploratory)")
    fig.tight_layout()
    fig.savefig(run_dir / "frequency_row_occlusion.png", dpi=180)
    plt.close(fig)

    if not multiscale:
        return
    widths = [2, 4, 8]
    centers = list(range(2, height, 3))
    grid = np.full((len(widths), len(centers)), np.nan)
    all_rows = []
    for i, width in enumerate(widths):
        for j, center in enumerate(centers):
            start = center - width // 2
            end = start + width
            if start < 0 or end > height:
                continue
            changed = occlusion_scores(model, loader, rows, height, start, end, device)
            drop = baseline["auroc"] - changed["auroc"]
            grid[i, j] = drop
            all_rows.append(dict(center_row=center, width_rows=width,
                                 start_row=start, end_row_exclusive=end, auroc_drop=drop))
    pd.DataFrame(all_rows).to_csv(run_dir / "frequency_row_width_occlusion.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    scale = max(float(np.nanmax(np.abs(grid))), 0.01)
    pic = ax.imshow(grid, cmap="coolwarm", aspect="auto", vmin=-scale, vmax=scale)
    ax.set(xticks=range(len(centers)), xticklabels=centers,
           yticks=range(len(widths)), yticklabels=widths,
           xlabel="Image row center (not Hz)", ylabel="Occluded row width",
           title="Frequency-row × scale (occlusion; exploratory)")
    fig.colorbar(pic, ax=ax, label="Test recording AUROC drop")
    fig.tight_layout()
    fig.savefig(run_dir / "frequency_row_width_map.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/eeg_spectrogram_dataset"))
    parser.add_argument("--out", type=Path, default=Path("results/png_full"))
    parser.add_argument("--variant", choices=["both", *VARIANTS], default="both")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--band-rows", type=int, default=5)
    parser.add_argument("--multiscale", action="store_true",
                        help="Extra occlusion grid; more expensive than default")
    parser.add_argument("--skip-occlusion", action="store_true",
                        help="Only generate Grad-CAM figures")
    args = parser.parse_args()
    if args.band_rows < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("band-rows and batch-size must be positive; workers nonnegative")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    for variant in (VARIANTS if args.variant == "both" else [args.variant]):
        rows, dataset, loader, model, run_dir = load_run(
            args.root, args.out, variant, args.batch_size, args.workers, device)
        print(f"Explaining {variant}: {len(rows)} test PNGs", flush=True)
        show_gradcam(model, dataset, variant, run_dir, device)
        if not args.skip_occlusion:
            frequency_experiment(model, rows, dataset, loader, run_dir,
                                 device, args.band_rows, args.multiscale)
        print("Saved figures to", run_dir, flush=True)


if __name__ == "__main__":
    main()

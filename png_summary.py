"""Create a teammate-ready table, plot, and report notes from PNG CNN results.

Run AFTER both variants finish training:
    python png_summary.py --out results/png_full
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


VARIANTS = ["before_preprocessing", "after_preprocessing"]


def percentage(x):
    return "N/A" if x is None else f"{100 * x:.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/png_full"))
    args = parser.parse_args()
    out = args.out
    rows = []
    for variant in VARIANTS:
        path = out / variant / "metrics.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Finish training both variants first.")
        entry = json.loads(path.read_text())
        rec, img = entry["test_recording"], entry["test_image"]
        rows.append(dict(
            preprocessing="Before" if variant.startswith("before") else "After",
            best_epoch=entry["best_epoch"],
            val_source_AUROC=entry["validation_source_auroc"],
            test_recording_n=rec["n"],
            test_recording_accuracy=rec["accuracy"],
            test_recording_balanced_accuracy=rec["balanced_accuracy"],
            test_recording_f1=rec["f1"],
            test_recording_AUROC=rec["auroc"],
            test_recording_sensitivity=rec["sensitivity"],
            test_recording_specificity=rec["specificity"],
            test_image_n=img["n"],
            test_image_accuracy=img["accuracy"],
            test_image_AUROC=img["auroc"],
            grouping=entry["grouping"],
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    metrics = ["test_recording_accuracy", "test_recording_balanced_accuracy",
               "test_recording_f1", "test_recording_AUROC"]
    names = ["Accuracy", "Balanced accuracy", "F1", "AUROC"]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for idx, row in df.iterrows():
        values = [row[m] if pd.notna(row[m]) else 0. for m in metrics]
        ax.bar(x + (idx - .5) * .35, values, .35, label=row.preprocessing)
    ax.set(xticks=x, xticklabels=names, ylabel="Score", ylim=(0, 1.05),
           title="Held-out source/recording-level CNN comparison")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)

    split = pd.read_csv(out / "splits.csv")
    splits = []
    for part in ("train", "val", "test"):
        partdf = split[split.partition == part]
        splits.append(f"| {part} | {len(partdf)} | {partdf.source_id.nunique()} | "
                      f"{partdf.group.nunique()} | {(partdf.label==0).sum()} | "
                      f"{(partdf.label==1).sum()} |")
    comparison = []
    for row in df.itertuples():
        comparison.append(
            f"| {row.preprocessing} | {row.best_epoch} | "
            f"{percentage(row.test_recording_accuracy)} | "
            f"{percentage(row.test_recording_balanced_accuracy)} | "
            f"{percentage(row.test_recording_f1)} | "
            f"{row.test_recording_AUROC:.4f} | "
            f"{percentage(row.test_recording_sensitivity)} | "
            f"{percentage(row.test_recording_specificity)} |"
        )

    report = f"""# EEG spectrogram CNN experiment — automatically generated notes

These numbers are read directly from the local results files; no training
or experimental outcomes are fabricated in this document.

## Objective
Compare normal/abnormal EEG spectrogram classification with a compact
2D CNN using two matched PNG versions ("before_preprocessing" and
"after_preprocessing"), and examine model sensitivity to spectrogram regions.

## Input data and evaluation protocol
- Per version: {len(split)} grayscale 8-bit spectrogram images, arranged in
  normal/abnormal folders. Images are resized to 45 rows by 296 columns.
- Matching filenames across versions are assigned to exactly the same split.
- The grouped split uses filename prefixes, which have NOT been confirmed to
  uniquely identify patients. The supplied PNG dataset does not expose an
  official train/eval partition.
- Each image receives the corresponding normal/abnormal class label. Test
  probabilities are also averaged over images from the same source/recording.
- Model checkpoint is selected using validation source-level AUROC. Results
  below are from the held-out test partition.

| Partition | PNG images per version | Sources | Filename groups | Normal PNGs | Abnormal PNGs |
|---|---:|---:|---:|---:|---:|
{chr(10).join(splits)}

## Network
CNN with four 3x3 convolution blocks (channels 16, 32, 64, 64),
batch normalization, ReLU, two 2x2 max-pooling layers, adaptive average
pooling, dropout, and a two-class linear classifier. AdamW optimizer and
class-weighted cross entropy. Separate models are trained for each
preprocessing variant. Training uses the same group split and model
architecture for both versions.

## Held-out source/recording-level results
| PNG preprocessing | Best epoch | Accuracy | Balanced accuracy | F1 | AUROC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(comparison)}

## Figures to insert into the report
- `comparison.png` — test set classification performance comparison.
- `before_preprocessing/training_curves.png` and
  `after_preprocessing/training_curves.png` — learning curves.
- Each variant's `confusion_matrix.png` and `roc.png` — test predictions.
- After running `png_explain.py`: each variant's
  `gradcam_normal.png`, `gradcam_abnormal.png` and
  `frequency_row_occlusion.png`.

## Interpretation checklist (write after looking at figures)
- Which preprocessing condition has better test source AUROC, and is the
  difference large relative to the number of independent held-out sources?
- Does accuracy agree with AUROC and balanced accuracy? Which class is harder?
- Do Grad-CAM heatmaps concentrate on broad bands or isolated patterns?
- Does frequency-row occlusion support the same qualitative areas as Grad-CAM?
- Are the results consistent with the teammate's Dense SIFT feature maps?

## Limitations (must disclose)
1. **Patient leakage:** filename-prefix grouping does not guarantee unique
   patients. Confirm patient mapping before claiming patient-independent
   generalization. This is not the corpus's official held-out evaluation.
2. **Unknown spectrogram axes:** the PNG files alone do not provide the
   original frequency and time calibration, so image rows cannot honestly
   be reported as specific EEG hertz bands.
3. **Potential preprocessing confounders:** we do not yet know exactly what
   the teammate's before/after steps changed. Apparent improvements could
   partly reflect visual intensity/plotting differences rather than removal
   of EEG artifacts.
4. Grad-CAM and occlusion are model attribution tools, not clinical causal
   explanations or proof of physiological biomarkers.
5. A single split and training seed were used; multiple patient-separated
   splits would give better uncertainty estimates.

## For the teammate
Compare CNN test source-level scores with Dense SIFT on the SAME filenames,
labels, and split from `splits.csv`. Also share the original spectrogram
generation settings (sampling rate, STFT window/hop, frequency range,
image normalization, and definitions of before/after preprocessing).
"""
    (out / "report_summary.md").write_text(report, encoding="utf-8")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved", out / "comparison.csv", out / "comparison.png",
          out / "report_summary.md", sep="\n")


if __name__ == "__main__":
    main()

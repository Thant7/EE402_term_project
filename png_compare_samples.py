"""Create a paired before/after PNG figure for the EE402 report.

The same image filename is shown in both conditions; no patient IDs displayed.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from png_train import index_images, read_spectrogram_png, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/eeg_spectrogram_dataset"))
    parser.add_argument("--out", type=Path, default=Path("results/png_full"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = index_images(args.root)
    rng = np.random.default_rng(args.seed)
    fig, ax = plt.subplots(2, 2, figsize=(10, 4.3), sharex=True, sharey=True)
    for row, (label, name) in enumerate(((0, "normal"), (1, "abnormal"))):
        examples = df[df.label == label].relative.to_numpy()
        relative = str(examples[rng.integers(0, len(examples))])
        for column, variant in enumerate(VARIANTS):
            image = read_spectrogram_png(args.root / variant / relative)
            ax[row, column].imshow(image, origin="upper", cmap="gray", aspect="auto",
                                   vmin=0, vmax=1)
            ax[row, column].set_title(f"{name.title()}: {'before' if column==0 else 'after'}")
            ax[row, column].set_xlabel("Time-axis pixels (not seconds)")
            ax[row, column].set_ylabel("Frequency-axis pixels (not Hz)")
    fig.suptitle("Paired EEG spectrogram examples (identical recording/segment/electrode)")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "paired_before_after_examples.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print("Saved", output)


if __name__ == "__main__":
    main()

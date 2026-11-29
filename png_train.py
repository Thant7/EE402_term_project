"""Train the EE402 CNN directly on paired grayscale PNG spectrograms.

The shared split is grouped by filename prefix (a conservative recording proxy).
If patient mapping is available, --patient-map upgrades grouping to patient IDs.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold

from model import SpectrogramCNN
from train import metrics, plot_results


VARIANTS = ("before_preprocessing", "after_preprocessing")
PATTERN = re.compile(r"^(?P<source>.+?_s\d+_t\d+)_seg\d+_[^_]+$", re.IGNORECASE)


def index_images(root, patient_map=None):
    sets = {}
    for variant in VARIANTS:
        base = root / variant
        if not base.is_dir():
            raise ValueError(f"Missing directory: {base}")
        pairs = {}
        for label_name, label in (("normal", 0), ("abnormal", 1)):
            folder = base / label_name
            if not folder.is_dir():
                raise ValueError(f"Missing directory: {folder}")
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() == ".png":
                    relative = path.relative_to(base).as_posix()
                    pairs[relative] = label
        sets[variant] = pairs
    before, after = sets.values()
    if set(before) != set(after):
        missing_before = sorted(set(after) - set(before))[:5]
        missing_after = sorted(set(before) - set(after))[:5]
        raise ValueError(
            f"Before/after filenames differ. Only-before examples: {missing_after}; "
            f"only-after examples: {missing_before}"
        )
    if not before:
        raise ValueError("No PNGs found in the normal/abnormal folders.")

    lookup = None
    if patient_map is not None:
        mapping = pd.read_csv(patient_map, dtype=str)
        if not {"prefix", "patient_id"}.issubset(mapping.columns):
            raise ValueError("Patient map must contain columns: prefix,patient_id")
        if mapping.prefix.duplicated().any() or mapping.patient_id.isna().any():
            raise ValueError("Patient map must have unique prefixes and nonempty patient_id.")
        lookup = dict(zip(mapping.prefix, mapping.patient_id))
    rows = []
    for rel, label in sorted(before.items()):
        if after[rel] != label:
            raise ValueError(f"Label mismatch between versions: {rel}")
        name = Path(rel).stem
        match = PATTERN.match(name)
        if match:
            source = match.group("source")
        else:
            raise ValueError(
                f"Unexpected filename '{name}'. Need pattern PREFIX_s001_t000_seg3_F7.png"
            )
        prefix = source.split("_s", 1)[0]
        if lookup is None:
            group = prefix
        else:
            if prefix not in lookup:
                raise ValueError(f"No patient mapping for prefix {prefix}")
            group = lookup[prefix]
        rows.append(dict(relative=rel, label=label, source_id=source,
                         prefix=prefix, group=group))
    df = pd.DataFrame(rows)
    if (df.groupby("source_id").label.nunique() > 1).any():
        raise ValueError("A recording source has conflicting class labels.")
    return df


def split_images(df, seed=42, max_groups_per_class=0):
    if max_groups_per_class:
        labels = df.groupby("group").label.mean().ge(.5).astype(int)
        rng = np.random.default_rng(seed)
        selected = set()
        for cls in (0, 1):
            ids = labels[labels == cls].index.to_numpy()
            rng.shuffle(ids)
            selected.update(ids[:max_groups_per_class].tolist())
        df = df[df.group.isin(selected)].copy()
    df = df.reset_index(drop=True)
    # A held-out fifth for test, then a fifth of the remainder for validation.
    def choose(trainframe, k, seed_add):
        counts = trainframe.groupby("label").group.nunique()
        folds = min(k, trainframe.group.nunique(), int(counts.min()))
        if folds < 2:
            raise ValueError("Too few distinct groups per class for a grouped split.")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed+seed_add)
        for a, b in splitter.split(trainframe, trainframe.label, trainframe.group):
            if (trainframe.iloc[a].label.nunique() == 2 and
                trainframe.iloc[b].label.nunique() == 2):
                return a, b
        raise ValueError("Could not create two-class grouped split; inspect class counts.")
    rest, test = choose(df, 5, 0)
    sub = df.iloc[rest].reset_index(drop=True)
    train, val = choose(sub, 5, 1)
    df["partition"] = "test"
    df.loc[rest, "partition"] = "train"
    df.loc[rest[val], "partition"] = "val"
    for one, two in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (set(df[df.partition == one].group) &
                    set(df[df.partition == two].group))
    return df



TARGET_SHAPE = (45, 296)  # frequency bins (rows), time bins (columns)


def read_spectrogram_png(path, shape=TARGET_SHAPE, dtype=np.float32):
    """Load an EEG PNG with a consistent time-axis width.

    The supplied dataset mixes 296- and 297-pixel-wide images. Keep the
    frequency axis untouched; resample only the time axis to 296 pixels.
    Apply exactly the same transform to both normalization and model input.
    Fail on unexpectedly different dimensions instead of silently changing
    the meaning of frequency bins.
    """
    height, width = shape
    with Image.open(path) as image:
        image = image.convert("L")
        if image.height != height or abs(image.width - width) > 4:
            raise ValueError(
                f"Unexpected PNG size {image.size} at {path}; expected "
                f"height={height} and width close to {width}."
            )
        if image.width != width:
            image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=dtype) / 255.0


class PNGDataset(Dataset):
    def __init__(self, root, variant, df, mean, std, shape=TARGET_SHAPE):
        self.base = root / variant
        self.rows = df.reset_index(drop=True)
        self.mean, self.std = mean, std
        self.shape = shape

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        arr = read_spectrogram_png(self.base / row.relative, shape=self.shape)
        # Statistics are Python/NumPy float64 values. Force float32 after
        # normalization so CUDA inputs match the CNN's float32 weights.
        normalized = ((arr - self.mean) / self.std).astype(np.float32, copy=False)
        x = torch.from_numpy(normalized[None])
        return x, int(row.label), i


def training_normalization(root, variant, train_rows):
    s = sq = n = 0
    shape = TARGET_SHAPE
    for relative in train_rows.relative:
        x = read_spectrogram_png(root / variant / relative, shape=shape, dtype=np.float64)
        s += x.sum()
        sq += np.square(x).sum()
        n += x.size
    mean = s / n
    std = max((max(sq / n - mean * mean, 0)) ** .5, 1e-6)
    return mean, std, shape


def aggregate(df, probabilities):
    result = df[["relative", "source_id", "prefix", "group", "label"]].copy()
    result["prob_abnormal"] = probabilities
    per_record = result.groupby(["source_id", "label"], as_index=False).agg(
        prob_abnormal=("prob_abnormal", "mean"), images=("relative", "count"))
    return result, per_record


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    prob = np.zeros(len(loader.dataset), dtype=np.float64)
    for x, _, indices in loader:
        x = x.to(device)
        p = model(x).softmax(dim=1)[:, 1].cpu().numpy()
        prob[indices.numpy()] = p
    return prob


def fit_variant(root, variant, df, out, args, device):
    out.mkdir(parents=True, exist_ok=True)
    # Use the same initialization and stochastic training seed for the paired
    # before/after comparison rather than inheriting RNG state from variant 1.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train = df[df.partition == "train"].reset_index(drop=True)
    val = df[df.partition == "val"].reset_index(drop=True)
    test = df[df.partition == "test"].reset_index(drop=True)
    mean, std, shape = training_normalization(root, variant, train)
    (out / "normalization.json").write_text(json.dumps(
        dict(mean=mean, std=std, height=shape[0], width=shape[1],
             grouping=("patient" if args.patient_map else "filename_prefix")), indent=2))
    def loader(rows, shuffle):
        return DataLoader(PNGDataset(root, variant, rows, mean, std, shape),
                          batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader, val_loader, test_loader = (loader(train, True), loader(val, False), loader(test, False))
    model = SpectrogramCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    counts = train.label.value_counts().reindex([0, 1]).to_numpy()
    weight = torch.as_tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        p = predict(model, val_loader, device)
        _, rec = aggregate(val, p)
        m = metrics(rec.label, rec.prob_abnormal)
        history.append(dict(epoch=epoch, loss=total/len(train),
                            val_auroc=m["auroc"],
                            val_balanced_accuracy=m["balanced_accuracy"]))
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"{variant} epoch {epoch}/{args.epochs}: "
              f"loss={total/len(train):.4f} val source AUROC={m['auroc']:.4f}", flush=True)
        if m["auroc"] > best:
            best = m["auroc"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_auroc": best}, out / "best.pt")
    state = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    p = predict(model, test_loader, device)
    images, records = aggregate(test, p)
    images.to_csv(out / "test_image_predictions.csv", index=False)
    records.to_csv(out / "test_recording_predictions.csv", index=False)
    results = dict(variant=variant, best_epoch=state["epoch"],
                   grouping=("patient" if args.patient_map else "filename_prefix"),
                   validation_source_auroc=best,
                   test_image=metrics(images.label, images.prob_abnormal),
                   test_recording=metrics(records.label, records.prob_abnormal))
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_results(pd.DataFrame(history), records, out)
    print(f"Saved metrics and model: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/eeg_spectrogram_dataset"))
    p.add_argument("--out", type=Path, default=Path("results/png_cnn"))
    p.add_argument("--patient-map", type=Path, default=None,
                   help="Optional CSV with columns prefix,patient_id")
    p.add_argument("--variant", choices=[*VARIANTS, "both"], default="both")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-groups-per-class", type=int, default=0)
    p.add_argument("--inspect-only", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.max_groups_per_class < 0:
        p.error("Invalid epochs, batch size, worker count or group limit")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    df = index_images(args.root, args.patient_map)
    print("Matched images per version:", len(df))
    print("Class counts:", df.label.value_counts().sort_index().to_dict())
    print("Unique filename prefixes:", df.prefix.nunique())
    print("Unique recording IDs:", df.source_id.nunique())
    sample = args.root / "before_preprocessing" / df.iloc[0].relative
    with Image.open(sample) as im:
        print("Image mode and size:", im.mode, im.size)
    if args.patient_map is None:
        print("WARNING: filename prefixes are NOT confirmed patient IDs.")
        print("The split groups image variants/segments by prefix but may not be patient-independent.")
    if args.inspect_only:
        print("Inspect completed. Check with teammate whether each prefix identifies a patient.")
        return
    df = split_images(df, args.seed, args.max_groups_per_class)
    args.out.mkdir(parents=True, exist_ok=True)
    splitfile = args.out / "splits.csv"
    if splitfile.exists():
        old = pd.read_csv(splitfile, dtype={"prefix": str, "group": str})
        check = ["relative", "label", "group", "partition"]
        if not old[check].reset_index(drop=True).equals(df[check].reset_index(drop=True)):
            raise SystemExit("Existing split differs. Choose a new --out folder or matching settings.")
    else:
        df.to_csv(splitfile, index=False)
    print("Split counts:\n", pd.crosstab(df.partition, df.label), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    for variant in (VARIANTS if args.variant == "both" else [args.variant]):
        fit_variant(args.root, variant, df, args.out / variant, args, device)

if __name__ == "__main__":
    main()

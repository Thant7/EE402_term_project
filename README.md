# EE402 Term Project — EEG spectrogram classification

CNN baseline for classifying normal vs abnormal EEG recordings and investigating discriminative frequency regions. The shared preprocessing can also be used for the Dense SIFT + SVM comparison.

## Data

Use the [TUH Abnormal EEG Corpus (TUAB)](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/), version 3.0.1. Submit the access form to help@nedcdata.org and follow the approved SSH-key instructions. Ubuntu/WSL download command (after approval):

```bash
rsync -auvxL -e "ssh -i ~/.ssh/id_ed25519" nedc-tuh-eeg@www.isip.piconepress.com:data/tuh_eeg/tuh_eeg_abnormal/v3.0.1/ ./data/TUAB/
```

Keep all EEG files and derived individual-level outputs local; do not commit them or distribute them contrary to the data agreement.

## Setup

Python 3.10–3.12 recommended. Create a virtual environment, activate it, install PyTorch suitable for your GPU from https://pytorch.org/get-started/locally/, then:

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## Run

From the repository root:

```bash
python prepare.py --data data/TUAB --cache cache/smoke --limit-per-class 12 --max-segments 3
python train.py --cache cache/smoke --out results/smoke --epochs 2
python explain.py --cache cache/smoke --out results/smoke
```

For the full experiment:

```bash
python prepare.py --data data/TUAB --cache cache/full
python train.py --cache cache/full --out results/cnn --epochs 20 --batch-size 64
python explain.py --cache cache/full --out results/cnn --multiscale
```

Default preprocessing: 19 standard EEG electrodes, common average reference, 100 Hz resampling, first twelve nonoverlapping 10 s segments, per-electrode segment z-score, Hann STFT with 2 s window and 0.25 s hop, 0–45 Hz, average linear power across electrodes followed by log10. This gives a grayscale 91 x 33 frequency-by-time array per segment. These are proposed defaults; agree on them with the SIFT teammate before comparing methods. Missing channels and unreadable EDFs are logged rather than silently imputed.

The official train/eval split is retained; validation is grouped by patient within training. Only training data determine input normalization and occlusion baseline. Training uses segment labels inherited from the recording; evaluation averages segment probabilities per EDF. Select checkpoints by validation recording AUROC, not evaluation scores. Do not tune hyperparameters on eval. This is a course baseline, not a clinically validated classifier.

## Shared SIFT input

Each cache contains manifest.csv, config.json, axes.npz (freqs and times), and arrays/*.npy of shape [segments, frequency, time]. The CNN run saves split.csv with exact train/val/eval assignments. Use identical partitions, preprocessing, and recording-level aggregation for a fair comparison.

## Outputs

- metrics.json: segment/recording classification metrics
- history.csv, training_curves.png, confusion_matrix.png, roc.png
- gradcam_normal.png, gradcam_abnormal.png: illustrative local attribution
- frequency_occlusion.csv, frequency_importance.png: fixed-model performance change when a frequency band is replaced with training-average power
- frequency_bandwidth_occlusion.csv and frequency_bandwidth_map.png (optional)

The bandwidth map measures sensitivity to masked frequency intervals, not the same quantity as SIFT patch-scale classification accuracy. Grad-CAM and occlusion are model-dependence evidence, not proof of causal biomarkers. Share aggregate metrics and approved, non-identifying plots only. Results must be generated locally from actual TUAB data.


## PNG dataset supplied by teammate (current EE402 workflow)

The shared ZIP contains grayscale `296 x 45` spectrogram PNGs in two matched versions:

```text
data/eeg_spectrogram_dataset/
  before_preprocessing/{normal,abnormal}/*.png
  after_preprocessing/{normal,abnormal}/*.png
```

**Use `png_train.py` for these images, NOT `prepare.py`** (`prepare.py` requires raw EDF signals).

From the repository root:

```bash
git pull
pip install -r requirements.txt
python png_train.py --inspect-only
# Small smoke test: 2 epochs, up to 12 filename-groups per class
python png_train.py --max-groups-per-class 12 --epochs 2 --batch-size 16 --workers 0 --out results/png_smoke
# Full before-vs-after training, reusing the same grouped split:
python png_train.py --epochs 20 --batch-size 64 --out results/png_cnn
```

The script pairs images by relative filename, checks class consistency, uses identical train/validation/test partitions for both versions, trains a separate CNN, and saves performance/figures to `results/png_cnn/{before_preprocessing,after_preprocessing}/`.

**Leakage caveat:** filenames such as `aaaaaljj_s001_t000_seg3_F7.png` indicate source/session/segment/electrode. The script groups by the leading identifier (`aaaaaljj`), but it is not confirmed to be a unique *patient*. For valid patient-wise evaluation, request a mapping CSV with headers `prefix,patient_id` and pass `--patient-map patient_ids.csv`. The provided data have no official TUAB train/eval split visible in this folder structure; our grouped  train/val/test partition is a new split, not the official evaluation protocol. If patient IDs or the official train/eval manifest exist, use them before reporting final numbers.

A PNG does not preserve the original sampling rate, STFT settings, filter characteristics, or even verified Hz-to-pixel mapping. Without metadata from the teammate, interpret image Grad-CAM only spatially, not as reliably mapped EEG frequency bands. The raw-EDF interpretability script `explain.py` does **not** apply to this PNG training path.

## EE402 deadline workflow: full PNG experiment and report figures

From the project directory, after the 2-epoch smoke test has passed:

```bash
python png_train.py --epochs 20 --batch-size 64 --workers 4 --out results/png_full
# Pull the new analysis scripts after the training process has finished:
git pull
python png_summary.py --out results/png_full
python png_compare_samples.py --out results/png_full
python png_explain.py --out results/png_full --batch-size 64 --workers 4
```

If interpretability analysis is too slow, create Grad-CAM figures first:

```bash
python png_explain.py --out results/png_full --skip-occlusion
```

Files to share with your teammate:
`results/png_full/comparison.csv`, `comparison.png`,
`report_summary.md`, `paired_before_after_examples.png`,
and each variant's `metrics.json`, `roc.png`, `confusion_matrix.png`,
`training_curves.png`, `gradcam_normal.png`, `gradcam_abnormal.png`,
`frequency_row_occlusion.png`. Test per-source AUROC is the primary
comparison, with accuracy, balanced accuracy, F1, and confusion matrices
as supporting evidence.

Be explicit that frequency **image rows are not calibrated hertz** until
the teammate provides the STFT frequency range and image cropping/scaling.
Occlusion measures reliance on a row band of the trained CNN; it does
not prove that band causes abnormalities. The before/after PNG processing
steps and patient identification must be documented or the conclusions
should remain qualified.

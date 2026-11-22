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

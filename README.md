# IDASNet

Implementation of **IDASNet: Preprocessing-Channel and Wavelength Attention for Hyperspectral Estimation of Total Soluble Solids in Grape Berries**.

IDASNet estimates total soluble solids (TSS) in individual grape berries from hyperspectral images. The network learns separate attention weights for preprocessing channels and wavelength positions. This repository includes code for model evaluation, sensitivity analysis, attention-guided input selection, restricted-range simulations and interactive visualization of berry-level predictions.

![Network architecture](figures/architecture.png)

## Setup

Use Python 3.12 with a CPU or CUDA build of PyTorch. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data

The [verification guide](VERIFICATION.md) explains how to reproduce predictions for one outer test fold using the [release package](https://github.com/changbaishanwwg/IDASNet/releases).

For training, create one `data/raw/YYYYMMDD/` directory per acquisition date. Each directory contains `nh7/<stem>.nh7`, `json/<stem>.json`, `whiteboard/<stem>.json` and `brix/MHAM.csv`. Point-prompted validation also requires `images/<stem>.png`.

NH7 files contain dark-corrected `uint16` signals in row, wavelength and column order `(1024, 151, 1280)` without a header. Use the same filename stem for each image and its LabelMe annotations. Each berry label must match a unique `ID` in the CSV. The builder reads `ID`, `TSS` and, if present, the assay `Date`.

```bash
python data/build.py --input-root data/raw --dates 20250908 20261005 20261006
```

The builder saves `data/generated/raw.pt` with the preprocessed spectra `X` of shape `(N, 5, 151)`, reference values `y["TSS"]`, berry and cluster IDs, acquisition dates, preprocessing methods and wavelengths. The model normalizes each channel over wavelengths.

## Experiments

Run IDASNet first to save the dataset, cross-validation splits and model checkpoints.

```bash
python idasnet/evaluate.py --raw-pt data/generated/raw.pt --result-root results/IDASNet --device cpu
```

The [training protocol](idasnet/protocol.py) uses five repetitions of five-fold nested cross-validation grouped by grape cluster, with four inner folds. Neural models average predictions across ten seeds for each berry. Metrics are calculated per repetition and summarized as the mean and sample standard deviation.

| Experiment | Entry point |
| --- | --- |
| 1D-CNN / ResNet1D | `baselines/cnn1d.py`, `baselines/resnet1d.py` |
| PLSR / RF / SVR | `baselines/plsr.py`, `baselines/rf.py`, `baselines/svr.py` |
| Sensitivity analysis | `experiments/sensitivity.py` |
| Attention ablation experiments | `experiments/ablation.py` |
| Attention-guided input selection | `experiments/joint_inputs.py` |
| Simulation of restricted spectral acquisition | [experiments/restricted](experiments/restricted) |
| Berry-level and mean TSS estimation | `experiments/point_validation.py` |

The baselines and attention analyses reuse the IDASNet splits. Use `--help` for script arguments. The examples below assume run `1`. Replace it with your run number.

```bash
python experiments/sensitivity.py --run-dir results/IDASNet/1 --replacement zero
python experiments/sensitivity.py --run-dir results/IDASNet/1 --replacement training-mean
python experiments/joint_inputs.py --reference-result results/IDASNet/1
python experiments/joint_inputs.py --reference-result results/IDASNet/1 --fold-specific
python experiments/ablation.py --reference-result results/IDASNet/1 --device cpu
```

By default, `joint_inputs.py` pools attention scores across folds. Use `--fold-specific` to calculate rankings within each outer training partition.

For the restricted-range experiment, run `prepare.py`, `train.py` and `evaluate.py` in order using the full dataset and the same initially empty `--work-dir`. Training requires CUDA.

Point-prompted validation and the interactive application require SAM 2.1 Large. Install `ultralytics` (tested with 8.4.129) and provide a local `sam2.1_l.pt` checkpoint.

```bash
python experiments/point_validation.py --run-dir results/IDASNet/1 --input-root data/raw --sam-weights sam2.1_l.pt
```

## Inference and interactive application

Replace the example filenames with your checkpoint and input paths.

```bash
python idasnet/inference.py --checkpoints model_seed_0.pth --spectra spectra.npz --output results/predictions.csv
```

The NPZ file must contain preprocessed spectra `X` (before network normalization), `processing_methods` and `wavelengths` in training order. Use Unicode arrays for strings and unique values for optional `sample_ids`. Supply multiple checkpoints to average predictions.

The desktop application also requires Tk and a calibrated reflectance cube of shape `(height, width, 151)`. See [data/calibrate.py](data/calibrate.py) for calibration.

```bash
python applications/interactive.py --cube reflectance.npy --checkpoints model_seed_0.pth --sam-weights sam2.1_l.pt --output results/interactive --device cpu
```

Click inside a berry to preview its mask. Select **Confirm** (Enter) to predict and save its TSS, **Cancel** (Esc) to discard the mask, or click another point to replace the preview. Only confirmed berries contribute to the within-cluster distribution.

## License

The [MIT license](LICENSE) applies to the source code. External segmentation packages and weights have their own licenses. Contact the authors for data reuse terms.

# Verify IDASNet predictions for repetition 3, fold 4

The verification package covers one outer test fold of the full-input model in Section 3.1. The split records cover all 219 berries from 26 clusters. The images, individual TSS measurements and predictions cover the 42 berries in the five test clusters.

## Run the checks

Download `Source code (zip)` and `IDASNet-verification-R03F04.zip` from the [same release](https://github.com/changbaishanwwg/IDASNet/releases). Extract them into a common parent directory. The source directory name may vary.

```text
IDASNet-1.0.0/
    verify_release.py
    requirements.txt
IDASNet-verification-R03F04/
    cubes/
    records/
    splits/
    weights/
    spectra.npz
    SHA256SUMS.txt
    ...
```

In the source directory, use Python 3.12 with a compatible PyTorch build. After installation the checks run offline on CPU.

```bash
python -m pip install -r requirements.txt
python verify_release.py --data ../IDASNet-verification-R03F04 --from-raw --check-files
```

With the layout above, you can omit `--data`. For a different layout, point `--data` to the directory containing `records/` and `spectra.npz`.

| Command option | What the script checks |
| --- | --- |
| `--splits-only` | Berry IDs, cluster grouping and training, validation and test assignments |
| No options | Splits and predictions from the packaged spectra and ten checkpoints |
| `--from-raw --check-files` | File digests, spectra reconstructed from the five cubes and predictions from those spectra |
| `--cuda-check` | An additional comparison between CUDA and original held-out predictions |

The separate `SHA256SUMS.txt` release asset covers the verification ZIP. The copy inside that ZIP lists the 37 verification files. Keep the internal file in place and write new results outside the data directory.

## Test clusters

We selected a complete test fold from a single harvest for sharing. It includes all 42 test berries from clusters C03, C07, C11, C12 and C13. The ten models were trained on the other 21 clusters. The predictions use the manually annotated berry regions from Section 3.1.

## Trace berry B003

Use `records/sample_trace.csv` to link records by ID. The `shared` flag marks the 42 berries in the archive. Polygon order can differ from spectral row order. All paths below are relative to `IDASNet-verification-R03F04/`.

| Record | How to find it |
| --- | --- |
| Image and region | Open `cubes/C11.nh7`. The polygon labeled `B003` in `cubes/C11_roi.json` defines the berry region. The white-panel polygon is in `cubes/C11_white.json`. |
| Mean reflectance | Find `B003` in `mean_reflectance.csv` for the retained pixel count and the 151-band mean spectrum. |
| Model input | Find `B003` in `spectra.npz` under `sample_ids`. Use that index for `X` and `reflectance`. |
| Reference TSS | Match `sample_id=B003`, `acquisition_id=C11` and `reference_id=R003` in `references.csv`. The individual measurement is 15.3 °Brix. |
| Predictions | Match `B003` and `C11` in `held_out_predictions.csv` and `predictions.csv`. |

Each reference ID identifies the TSS measurement for one berry.

## File inventory

| Object | Contents |
|---|---|
| `records/sample_trace.csv` | One row per retained berry with its harvest year, sharing status and cluster, cube, ROI, spectrum and reference IDs. |
| `splits/partition_roles.csv` | One row per sample, stage and split. Repeat, outer fold and inner fold are one-based. An empty inner fold denotes a stage outside inner CV. |
| `splits/outer_folds.json` | 25 outer training and test assignments. |
| `splits/inner_folds.json` | Four inner train/validation assignments for each of the 25 outer partitions, in the same order. |
| `splits/legacy_epoch_validation_folds.json` | Grouped validation subsets for choosing the training duration in ablation and compact-input experiments. |
| `cubes/Cxx.nh7` | Five original headerless dark-corrected NH7 cubes. Each file holds 1024 × 151 × 1280 little-endian unsigned 16-bit values ordered by row, band and column. |
| `cubes/Cxx_roi.json`, `cubes/Cxx_white.json` | Berry and white-panel polygons in pixel coordinates. The polygons correspond to the coded IDs of retained berries. |
| `references.csv` | The individual reference TSS values in °Brix for the subset. |
| `mean_reflectance.csv` | Numbers of retained pixels and mean reflectance at 151 wavelengths. |
| `spectra.npz` | Five-channel spectra, raw reflectance means, white-panel spectra, retained pixel counts, channel names, wavelengths and row IDs. |
| `weights/model_seed_*.pth` | Ten full-input IDASNet state dictionaries with model and input metadata, seeds 0–9. |
| `model_config.json` | Per-seed hyperparameters, training duration and input conventions. |
| `held_out_predictions.csv` | Original test predictions for the 42 berries, one column per seed plus the ten-seed mean. |
| `predictions.csv` | CPU predictions from the exported weights and reconstructed spectra. |
| `subset_metrics.json` | R², RMSE, MAE and mean signed error calculated on the 42 CPU ensemble predictions. |

Sample indices and the `repeat` and `fold` fields in JSON files and checkpoints start at zero. The JSON field `inner_fold` starts at one. All berries with the same `acquisition_id` belong to one cluster and stay together in each split.

## From pixels to predictions

NH7 files store the dark-corrected signal DN − D. For each cube the script estimates W − D from the white-panel polygon and computes reflectance as (DN − D)/(W − D).

The script scales the berry polygons, applies a common pixel filter and preprocesses each retained pixel spectrum before averaging within the region. The resulting `X` array has shape `(42, 5, 151)`. Channels are ordered SG, SG-der, SG+SNV, SG-der+SNV and SNV. The grid runs from 350 to 1100 nm in 5 nm steps. The model normalizes each berry and channel over wavelengths using the sample standard deviation and an epsilon of `1e-8`.

The script averages the ten predictions for each berry before calculating R², RMSE, MAE and mean signed error. Errors are predicted minus measured TSS. The scores in `subset_metrics.json` use the CPU ensemble.

## Numerical checks

| Comparison | Absolute tolerance (°Brix) | Relative tolerance |
| --- | ---: | ---: |
| CPU predictions vs. packaged CPU predictions, per seed | 2e-5 | 2e-5 |
| CPU predictions vs. original held-out predictions, per seed | 0.001 | 0 |
| CPU ensemble vs. original ensemble, per berry | 2e-5 | 2e-5 |
| Optional CUDA predictions vs. original held-out predictions, per seed | 2e-5 | 2e-5 |

The script compares 420 individual predictions and 42 ensemble means. During packaging, the largest absolute differences between CPU and original predictions were 0.00044823 °Brix per seed and 0.00007954 °Brix per ensemble mean.

For the optional CUDA check, run `python verify_release.py --cuda-check`. It uses batches of eight with TF32 enabled for cuDNN and disabled for matrix multiplication.

Tested locally on CPU with Python 3.12.13, PyTorch 2.11.0, NumPy 2.4.6, SciPy 1.18.0, pandas 3.0.1, scikit-learn 1.7.1, OpenCV 4.13.0 and Optuna 4.8.0.

"""Estimate berry TSS and cluster means from one SAM prompt per annotated berry."""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import build as b
from data.segmentation import load_sam, mean_spectrum, point_mask, roi_indices
from data.folds import load_raw_dataset, load_outer_fold_manifest
from idasnet.evaluate import RunConfig
from idasnet.inference import load_checkpoint, predict_spectra
from verify_release import metrics
from idasnet.protocol import load_run_config


def prompt_point(polygons):
    m = np.zeros((b.HEIGHT, b.WIDTH), np.uint8)
    for poly in polygons:
        cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
    yy, xx = np.where(m)
    if not len(xx):
        raise ValueError("Empty annotated region")
    j = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
    return [int(xx[j]), int(yy[j])]


def extract(cube, white, mask):
    yy, xx = roi_indices(mask)
    reflectance = cube[yy, :, xx].astype(np.float32) / white
    return mean_spectrum(reflectance)


def extract_all(input_root, dataset, model, device):
    sam = load_sam(model, device)
    inputs = [None] * len(dataset.global_ids)
    for g in sorted(set(dataset.acquisition_ids)):
        date, stem = g.split("_", 1)
        path = input_root / date
        anns = b.load_labelme_groups(path / "json" / (stem + ".json"))
        white = b.load_labelme_polygons(path / "whiteboard" / (stem + ".json"))
        cube = np.memmap(
            path / "nh7" / (stem + ".nh7"),
            dtype="<u2",
            mode="r",
            shape=(b.HEIGHT, b.N_BANDS, b.WIDTH),
        )
        wr = b.extract_white_reference(
            cube, b.shrink_mask_to_fraction(b.build_roi_mask(white, 1.0), 0.2)
        )
        if not np.isfinite(wr).all() or (wr <= 1e-8).any():
            raise ValueError(f"Invalid white reference for {g}")
        image = path / "images" / (stem + ".png")
        if not image.is_file():
            raise FileNotFoundError(image)
        image_array = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if image_array is None or image_array.shape[:2] != (b.HEIGHT, b.WIDTH):
            raise ValueError(f"Expected a pseudo-RGB image aligned to the NH7 cube for {g}")
        sam.reset_image()
        sam.set_image(image_array)
        for j in np.flatnonzero(dataset.acquisition_ids == g):
            sample = dataset.global_ids[j]
            point = prompt_point(anns[sample.split("_", 1)[1]])
            mask = point_mask(sam, point, image_array.shape[:2])
            inputs[j] = extract(cube, wr, mask)
        del cube
    return np.stack(inputs)


def summarize(frame, out):
    if not np.isfinite(frame[["measured_TSS", "predicted_TSS"]].to_numpy()).all():
        raise ValueError("Missing or non-finite TSS")
    if frame.groupby(["repeat", "acquisition_id"]).outer_fold.nunique().max() != 1:
        raise ValueError("A cluster has multiple test folds within a repetition")
    if frame.duplicated(["repeat", "sample_id"]).any():
        raise ValueError("Duplicate outer predictions")
    means = frame.groupby(["repeat", "acquisition_id"], as_index=False).agg(
        measured_TSS=("measured_TSS", "mean"),
        predicted_TSS=("predicted_TSS", "mean"),
        n=("sample_id", "size"),
    )
    means.to_csv(out / "cluster_means.csv", index=False)
    result = []
    for kind, tab in [("berry", frame), ("sampled_mean", means)]:
        for r, z in tab.groupby("repeat"):
            result.append(
                dict(
                    level=kind,
                    repeat=r,
                    **metrics(
                        z.measured_TSS.to_numpy(dtype=float), z.predicted_TSS.to_numpy(dtype=float)
                    ),
                )
            )
    scores = pd.DataFrame(result)
    scores.to_csv(out / "metrics_by_repeat.csv", index=False)
    scores.drop(columns="repeat").groupby("level").agg(["mean", "std"]).to_csv(out / "summary.csv")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--sam-weights", type=Path, required=True, help="Path to sam2.1_l.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "point_validation")
    args = ap.parse_args()
    run = args.run_dir
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("Choose an empty output directory with --output.")
    cfg = load_run_config(run / "run_config.json", RunConfig)
    if cfg["model_type"] != "IDASNet":
        ap.error("Use the full-input IDASNet TSS run.")
    seeds = cfg["train_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        ap.error("Expected distinct training seeds.")
    data = load_raw_dataset(run / "dataset_snapshot.pt")
    if data.processing_methods != b.PROCESSING_METHODS or data.wavelengths != b.WAVELENGTHS:
        ap.error(
            "The fitted model and the image pipeline must use the same channels and wavelengths."
        )
    folds = load_outer_fold_manifest(run / "outer_folds.json", data)
    for fold in folds:
        for seed in seeds:
            path = (
                run
                / f"repeat_{fold.repeat+1:02d}"
                / f"fold_{fold.fold+1:02d}"
                / f"model_seed_{seed}.pth"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
    inputs = extract_all(args.input_root, data, args.sam_weights, args.device)
    records = []
    for fold in folds:
        root = run / f"repeat_{fold.repeat+1:02d}" / f"fold_{fold.fold+1:02d}"
        models = []
        for s in seeds:
            model, ck = load_checkpoint(root / f"model_seed_{s}.pth", args.device)
            if (ck["repeat"], ck["fold"], ck["train_seed"]) != (fold.repeat, fold.fold, s):
                raise ValueError("Mismatched checkpoint identity")
            meta = ck["input_metadata"]
            if (
                meta["processing_methods"] != data.processing_methods
                or meta["wavelengths"] != data.wavelengths
            ):
                raise ValueError("Mismatched checkpoint channel or wavelength order")
            models.append(model)
        test = fold.test_indices
        pred = predict_spectra(models, inputs[test], args.device, batch_size=8)
        for j, p in zip(test, pred):
            records.append(
                dict(
                    sample_id=data.global_ids[j],
                    acquisition_id=data.acquisition_ids[j],
                    repeat=fold.repeat + 1,
                    outer_fold=fold.fold + 1,
                    measured_TSS=float(data.y[j]),
                    predicted_TSS=float(p),
                )
            )
        del models
    frame = pd.DataFrame(records)
    if not (frame.groupby("repeat").size().to_numpy() == len(inputs)).all():
        raise ValueError("Incomplete held-out coverage")
    args.output.mkdir(exist_ok=True, parents=True)
    frame.to_csv(args.output / "prompted_predictions.csv", index=False)
    summarize(frame, args.output)


if __name__ == "__main__":
    main()

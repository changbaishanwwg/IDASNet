"""Check cluster splits and reproduce IDASNet predictions for repetition 3, fold 4."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = "IDASNet-verification-R03F04"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_splits(d):
    trace = rows(d / "records/sample_trace.csv")
    labels = [x["sample_id"] for x in trace]
    clusters = [x["acquisition_id"] for x in trace]
    n = len(trace)
    require(n == len(set(labels)) == 219 and len(set(clusters)) == 26, "Expected 219 unique berry IDs and 26 cluster IDs.")
    require(all(i == int(t["sample_index"]) for i, t in enumerate(trace)), "Sample ordering")
    by_split = defaultdict(dict)
    for x in rows(d / "splits/partition_roles.csv"):
        key = (
            x["stage"],
            int(x["repeat"]) - 1,
            int(x["outer_fold"]) - 1,
            int(x["inner_fold"] or 0),
        )
        i = int(x["sample_index"])
        require(
            i not in by_split[key]
            and x["sample_id"] == labels[i]
            and x["acquisition_id"] == clusters[i],
            "Role table ID/duplicate",
        )
        by_split[key][i] = x["role"]

    def check(rec, key, roles, expected):
        seen, groups, role_map = set(), set(), {}
        for role in roles:
            idx = rec[role + "_indices"]
            g = {clusters[i] for i in idx}
            require(
                len(idx) == len(set(idx))
                and not seen.intersection(idx)
                and not groups.intersection(g),
                "Overlapping samples or clusters",
            )
            require(set(rec[role + "_groups"]) == g, "Cluster mismatch")
            if role + "_sample_ids" in rec:
                require([labels[i] for i in idx] == rec[role + "_sample_ids"], "Sample mismatch")
            seen.update(idx)
            groups.update(g)
            role_map.update({i: role for i in idx})
        require(seen == expected and role_map == by_split.pop(key), "Split mismatch " + str(key))

    outer = read(d / "splits/outer_folds.json")["folds"]
    inner = read(d / "splits/inner_folds.json")
    epochs = read(d / "splits/legacy_epoch_validation_folds.json")
    require(len(outer) == len(inner) == len(epochs) == 25, "Missing partitions")
    tests = defaultdict(list)
    selected = None
    for j, (f, inners, ep) in enumerate(zip(outer, inner, epochs)):
        r, k = divmod(j, 5)
        require((f["repeat"], f["fold"]) == (r, k) == (ep["repeat"], ep["fold"]), "Fold ordering")
        check(f, ("outer", r, k, 0), ["train", "test"], set(range(n)))
        tests[r].extend(f["test_indices"])
        train = set(f["train_indices"])
        require(len(inners) == 4, "Inner folds")
        val = []
        for h, sub in enumerate(inners, 1):
            require(h == sub["inner_fold"], "Inner number")
            check(sub, ("inner", r, k, h), ["train", "validation"], train)
            val.extend(sub["validation_indices"])
        require(sorted(val) == sorted(train), "Inner coverage")
        check(
            ep, ("epoch_selection", r, k, 0), ["train", "validation", "outer_test"], set(range(n))
        )
        require(set(ep["outer_test_indices"]) == set(f["test_indices"]), "Epoch split")
        if (r, k) == (2, 3):
            selected = set(f["test_indices"])
    require(
        not by_split and all(sorted(vals) == list(range(n)) for vals in tests.values()), "Coverage"
    )
    require(selected == {i for i, t in enumerate(trace) if int(t["shared"])}, "Held-out subset")
    shared = [trace[i] for i in sorted(selected)]
    require(
        len(shared) == 42 and len({x["acquisition_id"] for x in shared}) == 5, "Expected 42 shared berries from five clusters."
    )
    require({x["harvest_year"] for x in shared} == {"2025"}, "Expected all shared test clusters to come from the 2025 harvest.")
    refs = rows(d / "references.csv")
    for key in ["sample_id", "acquisition_id", "reference_id"]:
        require([t[key] for t in shared] == [t[key] for t in refs], "Reference linkage")
    print("PASS  219 retained berries, 26 clusters, 25 outer / 100 inner / 25 epoch splits")
    return refs


def extract(d, refs):
    import numpy as np
    from data import build as b

    src = d / "cubes"
    data = {}
    for group in sorted(set(t["acquisition_id"] for t in refs)):
        path = src / (group + ".nh7")
        require(path.stat().st_size == b.HEIGHT * b.N_BANDS * b.WIDTH * 2, "Unexpected cube size")
        cube = np.memmap(path, dtype="<u2", mode="r", shape=(b.HEIGHT, b.N_BANDS, b.WIDTH))
        poly = b.load_labelme_polygons(src / (group + "_white.json"))
        white = b.extract_white_reference(
            cube, b.shrink_mask_to_fraction(b.build_roi_mask(poly, 1.0), 0.2)
        )
        require(np.isfinite(white).all() and (white > 1e-8).all(), "White reference")
        rois = b.load_labelme_groups(src / (group + "_roi.json"))
        require(
            set(rois) == {t["sample_id"] for t in refs if t["acquisition_id"] == group}, "ROI IDs"
        )
        for bid, shapes in rois.items():
            yy, xx = np.where(b.build_roi_mask(shapes, 0.9))
            pixel = cube[yy, :, xx].astype(np.float32) / white
            pixel = pixel[b.robust_common_pixel_mask(pixel, 3.0, 0.95)]
            require(len(pixel) >= 10, "Insufficient pixels")
            features = b.preprocess_roi_pixels(pixel)
            data[bid] = (
                np.stack([features[k].mean(axis=0) for k in b.PROCESSING_METHODS]),
                pixel.mean(axis=0),
                white,
                len(pixel),
            )
        del cube
    x, reflectance, white, counts = [
        np.stack(col) for col in zip(*(data[t["sample_id"]] for t in refs))
    ]
    return dict(
        X=x,
        reflectance=reflectance,
        white=white,
        retained_pixels=counts,
        sample_ids=np.array([t["sample_id"] for t in refs]),
        wavelengths=np.array(b.WAVELENGTHS),
        processing_methods=np.array(b.PROCESSING_METHODS),
    )


def infer(d, spec, device="cpu"):
    import numpy as np
    import torch
    from data import NORMALIZATION
    from data.build import WAVELENGTHS, PROCESSING_METHODS
    from idasnet.evaluate import build_model, normalize_spectra

    torch.set_num_threads(1)
    if device == "cuda":
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use the default CPU verification.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    x = normalize_spectra(torch.from_numpy(spec["X"]).float())
    require(x.shape == (42, 5, 151), "Network input shape")
    require(
        list(spec["processing_methods"]) == PROCESSING_METHODS
        and list(spec["wavelengths"]) == WAVELENGTHS,
        "Spectral order",
    )
    config = read(d / "model_config.json")
    require((config["repetition_1based"], config["outer_fold_1based"]) == (3, 4), "Fold numbers")
    pred = []
    require(len(list((d / "weights").glob("*.pth"))) == 10, "Expected ten checkpoints")
    with torch.inference_mode():
        for seed in range(10):
            ck = torch.load(
                d / "weights" / f"model_seed_{seed}.pth", weights_only=True, map_location="cpu"
            )
            info = ck["input_metadata"]
            require(
                (ck["repeat"], ck["fold"], ck["train_seed"]) == (2, 3, seed), "Checkpoint identity"
            )
            require(
                info == config["input_metadata"]
                and info["wavelengths"] == WAVELENGTHS
                and info["processing_methods"] == PROCESSING_METHODS
                and info["normalization"] == NORMALIZATION
                and ck["params"] == config["models"][seed]["params"],
                "Checkpoint metadata",
            )
            m = build_model(ck["params"], 5, 151)
            m.load_state_dict(ck["state_dict"], strict=True)
            m.to(device).eval()
            batch = 8 if device == "cuda" else len(x)
            pred.append(
                torch.cat([m(z.to(device))["pred"].flatten().cpu() for z in x.split(batch)]).numpy()
            )
    return np.stack(pred, axis=1)


def metrics(y, p):
    import numpy as np

    e = p - y
    return dict(
        R2=float(1 - (e @ e) / np.sum((y - y.mean()) ** 2)),
        RMSE_Brix=float(np.sqrt(np.mean(e**2))),
        MAE_Brix=float(np.abs(e).mean()),
        bias_Brix=float(e.mean()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data", type=Path, default=HERE.parent / DATA_DIR,
        help="Directory containing the extracted verification data",
    )
    ap.add_argument("--from-raw", action="store_true", help="Rebuild spectra from five cubes")
    ap.add_argument(
        "--splits-only", action="store_true",
        help="Check sample IDs and split assignments without running inference",
    )
    ap.add_argument(
        "--check-files",
        action="store_true",
        help="Check the verification files against SHA256SUMS.txt",
    )
    ap.add_argument(
        "--cuda-check",
        action="store_true",
        help="Compare CUDA predictions with the original outputs using batches of eight",
    )
    args = ap.parse_args()
    d = args.data.resolve()
    if args.splits_only and (args.cuda_check or args.from_raw):
        ap.error("--splits-only cannot be combined with inference checks.")
    if not (d / "records/sample_trace.csv").is_file():
        d = d / DATA_DIR
    if not (d / "records/sample_trace.csv").is_file():
        ap.error(f"Extract {DATA_DIR}.zip and pass the folder containing records/ to --data.")
    if args.check_files:
        manifest = d / "SHA256SUMS.txt"
        if not manifest.is_file():
            ap.error("Missing SHA256SUMS.txt in the extracted verification package.")
        checked = set()
        for entry in manifest.read_text(encoding="utf-8").splitlines():
            digest, path = entry.split("  ", 1)
            target = (manifest.parent / path).resolve()
            require(
                target.is_relative_to(manifest.parent)
                and target.is_file()
                and target not in checked
                and sha(target) == digest,
                "Digest mismatch or invalid entry " + path,
            )
            checked.add(target)
        expected = {
            p.resolve()
            for p in d.rglob("*")
            if p.is_file() and p != manifest and p.name not in {".DS_Store", "Thumbs.db", "desktop.ini"}
        }
        require(
            expected and expected.issubset(checked),
            "Verification data missing from checksum manifest",
        )
        print("PASS  SHA-256")
    refs = check_splits(d)
    if args.splits_only:
        return
    import numpy as np

    with np.load(d / "spectra.npz", allow_pickle=False) as loaded:
        spec = dict(loaded)
    require(list(spec["sample_ids"]) == [v["sample_id"] for v in refs], "NPZ order")
    if args.from_raw:
        rebuilt = extract(d, refs)
        for k, v in rebuilt.items():
            if v.dtype.kind == "f":
                np.testing.assert_allclose(spec[k], v, rtol=2e-5, atol=2e-6, err_msg=k)
            else:
                np.testing.assert_array_equal(spec[k], v)
        spec = rebuilt
        print("PASS  Five NH7 cubes and 42 manual ROIs reproduced the packaged spectra")
    p = infer(d, spec).astype(float)
    ref_out = rows(d / "predictions.csv")
    require(list(spec["sample_ids"]) == [v["sample_id"] for v in ref_out], "Prediction IDs")
    require(
        [v["acquisition_id"] for v in ref_out] == [v["acquisition_id"] for v in refs],
        "Prediction clusters",
    )
    y = np.array([float(v["TSS_Brix"]) for v in refs])
    by_seed = np.array([[float(v[f"seed_{i}"]) for i in range(10)] for v in ref_out])
    expected = np.array([float(v["predicted_TSS"]) for v in ref_out])
    np.testing.assert_allclose(by_seed.mean(1), expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(p, by_seed, rtol=2e-5, atol=2e-5)
    archived = rows(d / "held_out_predictions.csv")
    require([v["sample_id"] for v in archived] == list(spec["sample_ids"]), "OOF row order")
    require(
        [v["acquisition_id"] for v in archived] == [v["acquisition_id"] for v in refs],
        "OOF clusters",
    )
    historic = np.array([[float(v[f"seed_{i}"]) for i in range(10)] for v in archived])
    np.testing.assert_allclose(
        historic.mean(1), [float(v["predicted_TSS"]) for v in archived], rtol=0, atol=1e-6
    )
    print(
        "Largest per-seed absolute difference from original (Brix):",
        float(np.max(abs(p - historic))),
    )
    np.testing.assert_allclose(p, historic, rtol=0, atol=1e-3)
    np.testing.assert_allclose(p.mean(1), historic.mean(1), rtol=2e-5, atol=2e-5)
    if args.cuda_check:
        gpu = infer(d, spec, "cuda").astype(float)
        np.testing.assert_allclose(gpu, historic, rtol=2e-5, atol=2e-5)
        print(
            "PASS  CUDA vs original, largest per-seed difference (Brix):",
            float(np.max(abs(gpu - historic))),
        )
    print(
        "Largest absolute difference from held-out ensemble (Brix):",
        float(np.max(np.abs(p.mean(1) - historic.mean(1)))),
    )
    score = metrics(y, p.mean(1))
    stats = read(d / "subset_metrics.json")
    require(
        stats["n"] == len(refs) and stats["clusters"] == len({v["acquisition_id"] for v in refs}),
        "Subset counts",
    )
    for k, v in score.items():
        np.testing.assert_allclose(v, stats[k], atol=1e-4, rtol=1e-4)
    print("PASS  Repetition 3, fold 4 | 10 seeds | 42 held-out berries")
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()

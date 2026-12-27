"""Build the four matched spectral ranges from full-study NH7 cubes."""

import argparse
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK = ROOT / "results/Restricted"
sys.path.insert(0, str(ROOT))
from data import build as b
from data.folds import build_repeated_group_folds

BANDS = {
    "650-695": (650, 695, 9),
    "625-720": (625, 720, 9),
    "600-750": (600, 750, 9),
    "350-1100": (350, 1100, 9),
}


def check_outer_partitions(outer, data):
    """Require one held-out prediction per sample and repeat with disjoint clusters."""
    ids, groups = data["uid"], data["group"]
    expected = {(r, f) for r in range(1, 6) for f in range(1, 6)}
    if len(ids) != 219 or len(set(ids)) != 219 or len(set(groups)) != 26:
        raise ValueError("Expected 219 unique samples from 26 clusters.")
    folds = outer.groupby(["rep", "fold"], dropna=False)
    if set(folds.groups) != expected or set(outer.role) != {"train", "test"}:
        raise ValueError("Expected five repeats of five complete outer folds.")
    for key, tab in folds:
        if (
            not np.array_equal(tab["index"], np.arange(len(ids)))
            or not np.array_equal(tab.sample_id, ids)
            or not np.array_equal(tab.cluster, groups)
            or tab.role.nunique() != 2
            or tab.groupby("cluster").role.nunique().max() != 1
        ):
            raise ValueError(f"Invalid sample mapping or cluster split at {key}.")
    tests = outer[outer.role == "test"]
    if len(tests) != 5 * len(ids) or tests.duplicated(["rep", "sample_id"]).any():
        raise ValueError("Each sample must be held out once per repetition.")


def channels(x, win):
    smooth = savgol_filter(x, win, 3, axis=1, mode="interp")
    derivative = savgol_filter(x, win, 3, axis=1, deriv=1, delta=5.0, mode="interp")
    snv = b.snv_per_pixel
    values = (smooth, derivative, snv(smooth), snv(derivative), snv(x))
    return np.stack([v.mean(0) for v in values])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_root", type=Path, nargs="?", default=ROOT / "data/raw")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = ap.parse_args()
    work = args.work_dir.resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        ap.error(
            "Select an empty --work-dir for preprocessing. Use train.py to resume an existing run."
        )
    if not args.input_root.is_dir():
        ap.error("Expected a directory containing the dated study inputs.")
    torch.set_num_threads(1)
    rows = []
    features = {k: {} for k in BANDS}
    rejected = []
    root = args.input_root
    for date in sorted(p.name for p in root.iterdir() if (p / "nh7").is_dir()):
        d = root / date
        assays, _, _, qc = b.read_tss_references(d / "brix" / "MHAM.csv", date)
        acquisitions, issues = b.discover_acquisitions(d)
        by_file = {s: b.load_labelme_groups(d / "json" / (s + ".json")) for s in acquisitions}
        counts = Counter(i for tab in by_file.values() for i in tab)
        for i in sorted(set(counts) | set(assays)):
            if counts[i] != 1 or i not in assays:
                rejected.append([date, i, "missing/invalid/duplicate reference or ROI"])
        for stem, (raw, wp) in acquisitions.items():
            if raw.stat().st_size != 2 * b.HEIGHT * b.WIDTH * b.N_BANDS:
                raise ValueError(f"Unexpected NH7 size: {raw}")
            cube = np.memmap(raw, dtype="<u2", mode="r", shape=(b.HEIGHT, b.N_BANDS, b.WIDTH))
            wm = b.shrink_mask_to_fraction(b.build_roi_mask(b.load_labelme_polygons(wp), 1.0), 0.2)
            white = {}
            for k, (lo, hi, win) in BANDS.items():
                # Slice the raw dark-corrected cube, then estimate the reference independently.
                cut = cube[:, (lo - 350) // 5 : (hi - 350) // 5 + 1, :]
                white[k] = b.extract_white_reference(cut, wm)
                if not np.isfinite(white[k]).all() or (white[k] <= 1e-8).any():
                    raise ValueError(f"Invalid white reference for {stem} at {k} nm")
            for i, polygons in by_file[stem].items():
                if counts[i] != 1 or i not in assays:
                    continue
                uid = f"{date}_{i}"
                yy, xx = np.where(b.build_roi_mask(polygons, 0.9))
                row = dict(
                    sample_id=uid,
                    date=date,
                    cluster=f"{date}_{stem}",
                    berry=i,
                    TSS=assays[i]["TSS"],
                    n_roi=len(xx),
                )
                for k, (lo, hi, win) in BANDS.items():
                    wl = slice((lo - 350) // 5, (hi - 350) // 5 + 1)
                    r = cube[yy, wl, xx].astype(np.float32) / white[k]
                    assert r.shape == (len(xx), (hi - lo) // 5 + 1)
                    ok = b.robust_common_pixel_mask(r, 3.0, 0.95)
                    row["n_" + k] = int(ok.sum())
                    if ok.sum() < 10:
                        continue
                    retained = r[ok]
                    f = channels(retained, win)
                    assert np.isfinite(f).all()
                    features[k][uid] = f
                if all(uid in tab for tab in features.values()):
                    rows.append(row)
                else:
                    rejected.append([date, i, "fewer than 10 usable pixels in at least one range"])
            print(date, stem, "retained", len(rows), flush=True)
            del cut, cube
    if not rows:
        raise ValueError("No matched ROIs and TSS values under " + str(root))
    df = pd.DataFrame(rows).sort_values(["date", "berry"]).reset_index(drop=True)
    assert df.sample_id.is_unique
    groups = df.cluster.to_numpy(str)
    print(
        df.groupby("date").agg(berries=("TSS", "count"), clusters=("cluster", "nunique")),
        flush=True,
    )
    if len(df) != 219 or len(set(groups)) != 26:
        raise ValueError("Full study data required for model fitting")
    inputs = {}
    for k in BANDS:
        z = torch.from_numpy(np.stack([features[k][s] for s in df.sample_id]))
        assert (z.std(-1) > 1e-9).all()
        inputs[k] = ((z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-8)).numpy()
        print(k, inputs[k].shape, flush=True)
    work.mkdir(parents=True, exist_ok=True)
    df.to_csv(work / "samples.csv", index=False)
    pd.DataFrame(rejected, columns=["date", "berry", "reason"]).to_csv(
        work / "exclusions.csv", index=False
    )
    np.savez_compressed(
        work / "data.npz",
        **inputs,
        y=df.TSS.to_numpy(),
        group=groups,
        uid=df.sample_id.to_numpy(str),
    )
    rows = []
    for f in build_repeated_group_folds(groups, 5, 5, 2026):
        role = np.full(len(groups), "train")
        role[f.test_indices] = "test"
        assert all(len(set(role[groups == g])) == 1 for g in set(groups))
        rows.extend(
            (f.repeat + 1, f.fold + 1, j, s, groups[j], role[j]) for j, s in enumerate(df.sample_id)
        )
    manifest = pd.DataFrame(rows, columns=["rep", "fold", "index", "sample_id", "cluster", "role"])
    manifest.to_csv(work / "partitions.csv", index=False)
    print(manifest.groupby(["rep", "fold", "role"]).size().unstack().describe())


if __name__ == "__main__":
    main()

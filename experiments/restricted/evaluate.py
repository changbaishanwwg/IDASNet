"""Evaluate saved weights with the unmodified IDASNet implementation on disjoint test clusters."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

if __package__:
    from .parallel import make_base
    from .prepare import BANDS, DEFAULT_WORK, check_outer_partitions
else:
    from parallel import make_base
    from prepare import BANDS, DEFAULT_WORK, check_outer_partitions
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

FULL = "350-1100"
ORDER = [FULL, "600-750", "625-720", "650-695"]
METRICS = ["R2", "RMSE", "MAE", "bias"]


def read_data(work):
    meta = json.loads((work / "design.json").read_text())
    for f in ["data.npz", "partitions.csv", "inner_partitions.csv"]:
        if hashlib.sha256((work / f).read_bytes()).hexdigest() != meta["sha256"][f]:
            raise ValueError(f"Changed input or partition file: {f}")
    ds = dict(np.load(work / "data.npz"))
    outer = pd.read_csv(work / "partitions.csv")
    check_outer_partitions(outer, ds)
    inn = pd.read_csv(work / "inner_partitions.csv")
    for (r, f), v in outer.groupby(["rep", "fold"]):
        train = v[v.role == "train"]
        test = v[v.role == "test"]
        assert set(train.cluster).isdisjoint(test.cluster)
        assert len(train) + len(test) == 219 and len(v.sample_id.unique()) == 219
        assert np.array_equal(ds["uid"][v["index"]], v.sample_id)
        assert np.array_equal(ds["group"][v["index"]], v.cluster)
        z = inn[(inn.rep == r) & (inn.fold == f)]
        assert set(z.sample_id) == set(train.sample_id)
        for i, d in z.groupby("inner"):
            assert set(d.sample_id) == set(train.sample_id)
            assert not set(d[d.role == "fit"].cluster) & set(d[d.role == "validation"].cluster)
        assert sorted(z[z.role == "validation"].sample_id) == sorted(train.sample_id)
    assert (outer[outer.role == "test"].groupby(["rep", "sample_id"]).size().to_numpy() == 1).all()
    return ds, outer


@torch.inference_mode()
def predict(band, ds, outer, work):
    folder = work / band
    groups = ds["group"]
    x = torch.from_numpy(ds[band])
    pred = np.full((5, len(groups), 10), np.nan, dtype=np.float64)
    folds = np.full((5, len(groups)), 0, dtype=np.int32)
    idx = {
        (r, f): t[t.role == "test"]["index"].to_numpy(copy=True)
        for (r, f), t in outer.groupby(["rep", "fold"])
    }
    valid = pd.read_csv(folder / "inner.csv")
    epochs = valid.groupby(["rep", "fold"])["epoch"].median().round().astype(int)
    # Evaluate each fitted model on CPU using the standard IDASNet implementation.
    model = make_base(x.size(-1), 42).eval()
    n = 0
    for file in sorted(folder.glob("weights_*.pt")):
        pack = torch.load(file, weights_only=True, map_location="cpu")
        assert pack["band"] == band
        for i, key in enumerate(pack["keys"]):
            r, f, s = key["rep"], key["fold"], key["seed"]
            assert key["epochs"] == epochs.at[(r, f)]
            te = idx[r, f]
            assert np.isnan(pred[r - 1, te, s]).all()
            model.load_state_dict({k: v[i] for k, v in pack["weights"].items()}, strict=True)
            pred[r - 1, te, s] = model(x[te])["pred"].flatten().numpy()
            folds[r - 1, te] = f
            n += 1
    assert n == 250 and np.isfinite(pred).all() and folds.min() > 0
    assert (pred.std(-1) > 0).all()
    rows = pd.DataFrame(pred.reshape(-1, 10), columns=[f"seed_{k}" for k in range(10)])
    rows["predicted"] = pred.mean(-1).ravel()
    rows["reference"] = np.tile(ds["y"], 5)
    rows["cluster"] = np.tile(groups, 5)
    rows["sample_id"] = np.tile(ds["uid"], 5)
    rows["rep"] = np.repeat(np.arange(1, 6), len(groups))
    rows["fold"] = folds.ravel()
    rows["band"] = band
    rows = rows[
        ["band", "rep", "fold", "sample_id", "cluster", "reference", "predicted"] + list(rows)[:10]
    ]
    rows.to_csv(folder / "test_predictions.csv", index=False)
    print("Verified 250 trained models and 1095 held-out predictions:", band, flush=True)
    return pred.mean(2)


def metrics(y, p):
    return [
        r2_score(y, p),
        np.sqrt(mean_squared_error(y, p)),
        mean_absolute_error(y, p),
        np.mean(p - y),
    ]


def summarize(dataset, pr, work):
    y = dataset["y"]
    metrics_rows = []
    summary = []
    ids = dataset["group"]
    groups = np.unique(ids)
    table = (groups[:, None] == ids[None, :]).astype(float)
    weights = (
        np.random.default_rng(18122026).multinomial(
            len(groups), np.ones(len(groups)) / len(groups), size=10000
        )
        @ table
    )
    weights /= weights.sum(1, keepdims=True)
    tests = []
    repeat_preds = {}
    for band in ORDER:
        pred = pr[band]
        vals = np.array([metrics(y, v) for v in pred])
        for r, a in enumerate(vals):
            metrics_rows.append(dict(band=band, rep=r + 1, **dict(zip(METRICS, a))))
        line = dict(band=band, n_bands=dataset[band].shape[-1], sg_window=BANDS[band][2])
        for j, label in enumerate(METRICS):
            line[label] = vals[:, j].mean()
            line[label + "_sd"] = vals[:, j].std(ddof=1)
        err = pred - y
        rmse_dist = np.sqrt(weights @ np.square(err).T).mean(1)
        if band == FULL:
            baseline = vals
            ref_dist = rmse_dist
        line["delta_RMSE"] = float(np.mean(vals[:, 1] - baseline[:, 1]))
        line["relative_RMSE_pct"] = 100 * line["delta_RMSE"] / float(baseline[:, 1].mean())
        line["delta_R2"] = float(np.mean(vals[:, 0] - baseline[:, 0]))
        line["delta_MAE"] = float(np.mean(vals[:, 2] - baseline[:, 2]))
        line["delta_RMSE_low"], line["delta_RMSE_high"] = np.quantile(
            rmse_dist - ref_dist, [0.025, 0.975]
        )
        line["higher_RMSE_reps"] = int(np.sum(vals[:, 1] > baseline[:, 1]))
        line["median_refit_epochs"] = pd.read_csv(work / band / "refit_epochs.csv").epochs.median()
        summary.append(line)
        repeat_preds[band] = pred
        tests.append(pd.read_csv(work / band / "test_predictions.csv"))
    pd.DataFrame(metrics_rows).to_csv(work / "by_repeat.csv", index=False)
    pd.DataFrame(summary).to_csv(work / "summary.csv", index=False)
    pd.concat(tests, ignore_index=True).to_csv(work / "predictions.csv", index=False)
    mean = pd.DataFrame(dict(sample_id=dataset["uid"], cluster=ids, TSS=y))
    for band, p in repeat_preds.items():
        mean[band] = p.mean(0)
    mean.to_csv(work / "berry_means.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--bands", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    work = args.work_dir.resolve()
    if not (work / "design.json").is_file():
        ap.error("Run train.py first with this --work-dir.")
    data, outer = read_data(work)
    preds = {}
    for b in args.bands:
        out = work / b / "test_predictions.csv"
        if args.reuse and out.exists():
            df = pd.read_csv(out, float_precision="round_trip")
            held = outer[outer.role == "test"].sort_values(["rep", "index"])
            seed_mean = df[[f"seed_{seed}" for seed in range(10)]].mean(axis=1, skipna=False)
            if (
                not df.band.eq(b).all()
                or not np.array_equal(df["fold"], held["fold"])
                or not np.allclose(seed_mean, df.predicted, rtol=0, atol=1e-9)
                or not np.array_equal(df["rep"], np.repeat(np.arange(1, 6), len(data["uid"])))
                or not np.array_equal(df["sample_id"].to_numpy(), np.tile(data["uid"], 5))
                or not np.array_equal(df["cluster"].to_numpy(), np.tile(data["group"], 5))
                or not np.allclose(df["reference"], np.tile(data["y"], 5), atol=1e-7, rtol=0)
                or not np.isfinite(df.predicted).all()
            ):
                raise ValueError(f"Cannot reuse inconsistent predictions for {b}")
            preds[b] = df.predicted.to_numpy().reshape(5, -1)
        else:
            preds[b] = predict(b, data, outer, work)
    if set(preds) == set(ORDER):
        summarize(data, preds, work)

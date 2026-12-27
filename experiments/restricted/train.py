"""Train IDASNet for each spectral range after running prepare.py.

Grouped four-fold cross-validation within each outer training set selects the
number of epochs. Model and optimizer settings are fixed across spectral ranges.
"""

import argparse, json, time, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .parallel import KW, make_base, step
    from .batched import batched
    from .prepare import BANDS, ROOT, DEFAULT_WORK, check_outer_partitions
else:
    from parallel import KW, make_base, step
    from batched import batched
    from prepare import BANDS, ROOT, DEFAULT_WORK, check_outer_partitions
from data.folds import iter_inner_group_folds

SEEDS = list(range(10))
EPOCHS = 500
PATIENCE = 50
BS = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_PACK = 64


def make_partitions(ds, work):
    groups = ds["group"]
    outer = pd.read_csv(work / "partitions.csv")
    check_outer_partitions(outer, ds)
    rows = []
    folds = []
    selectors = []
    for (rep, fold), tab in outer.groupby(["rep", "fold"]):
        assert np.array_equal(tab.sample_id.to_numpy(), ds["uid"])
        tr = tab[tab.role == "train"]["index"].to_numpy(np.int64)
        te = tab[tab.role == "test"]["index"].to_numpy(np.int64)
        assert not set(groups[tr]) & set(groups[te])
        fo = dict(rep=int(rep), fold=int(fold))
        folds.append(dict(**fo, tr=tr, te=te))
        valid = []
        for j, (it, iv) in enumerate(iter_inner_group_folds(tr, groups, 4)):
            assert not set(groups[te]) & set(groups[iv])
            assert not set(groups[it]) & set(groups[iv])
            assert sorted(np.r_[it, iv]) == sorted(tr)
            valid.extend(iv)
            selectors.append(dict(**fo, tr=it, te=iv, inner=j + 1, seed=10700 + j))
            rows.extend(
                [rep, fold, j + 1, ds["uid"][i], groups[i], "fit" if i in it else "validation"]
                for i in tr
            )
        assert sorted(valid) == sorted(tr)
    inner_file = work / "inner_partitions.csv"
    inner_data = pd.DataFrame(
        rows, columns=["rep", "fold", "inner", "sample_id", "cluster", "role"]
    )
    if inner_file.exists():
        if not inner_data.equals(pd.read_csv(inner_file)):
            raise ValueError("Existing inner partitions disagree with the current training data.")
    else:
        inner_data.to_csv(inner_file, index=False)
    return folds, selectors


def pack(jobs, inner):
    groups = defaultdict(list)
    for job in jobs:
        groups[(len(job["tr"]) + BS - 1) // BS].append(job)
    for steps in sorted(groups):
        js = groups[steps]
        if not inner:
            js = sorted(js, key=lambda j: j["epochs"])
        for pos in range(0, len(js), MAX_PACK):
            yield steps, js[pos : pos + MAX_PACK]


def run_pack(x, y, jobs, steps, inner, seed):
    K, L = len(jobs), x.size(-1)
    epochs = EPOCHS if inner else max(j["epochs"] for j in jobs)
    bases = {i: make_base(L, i).state_dict() for i in sorted(set(j["seed"] for j in jobs))}
    params = {
        k: nn.Parameter(torch.stack([bases[j["seed"]][k] for j in jobs]).cuda())
        for k in next(iter(bases.values()))
    }
    init = {k: v.detach().clone() for k, v in params.items()}
    # Batch packing uses zero-weight dummy positions only at the end of each fold's last batch.
    ordered = np.full((epochs, steps * BS, K), -1, np.int32)
    for k, j in enumerate(jobs):
        rng = np.random.default_rng(j["seed"] + 100000 * j["rep"] + 10000 * j["fold"])
        ordered[:, : len(j["tr"]), k] = np.asarray(j["tr"])[
            rng.random((epochs, len(j["tr"]))).argsort(axis=1)
        ]
    order = torch.from_numpy(
        ordered.transpose(0, 2, 1)
        .reshape(epochs, K, steps, BS)
        .transpose(0, 2, 1, 3)
        .copy()
        .reshape(-1, K, BS)
    ).cuda()
    assert (ordered[:, (steps - 1) * BS, :] >= 0).all()
    cursor = torch.zeros(1, device="cuda", dtype=torch.long)
    opt = torch.optim.AdamW(
        list(params.values()), lr=LR, weight_decay=WEIGHT_DECAY, capturable=True, fused=True
    )

    def update():
        ids = torch.index_select(order, 0, cursor)[0]
        cursor.add_(1)
        safe = ids.clamp_min(0).long()
        step(
            lambda p, a: batched(p, a, True, KW["dropout"]),
            params,
            opt,
            x[safe],
            y[safe],
            (ids >= 0).float(),
        )

    if inner:
        V = max(len(j["te"]) for j in jobs)
        vi = torch.tensor(
            np.stack([np.pad(j["te"], (0, V - len(j["te"])), constant_values=-1) for j in jobs]),
            device="cuda",
        )
        vm = vi >= 0
        vx = x[vi.clamp_min(0)]
        vy = y[vi.clamp_min(0)]

        @torch.no_grad()
        def evaluate():
            out = batched(params, vx, False)
            return ((vy - out).square() * vm).sum(1) / vm.sum(1)

    torch.cuda.manual_seed(seed)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(4):
            update()
        if inner:
            evaluate()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        update()
    if inner:
        vgraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(vgraph):
            check = evaluate()
    # Reset ALL weights, optimizer histories and counters after warm-up, before training.
    with torch.no_grad():
        for n, t in params.items():
            t.copy_(init[n])
        for state in opt.state.values():
            for z in state.values():
                z.zero_()
        cursor.zero_()
    torch.cuda.manual_seed(seed)
    if inner:
        best = np.full(K, np.inf)
        chosen = np.zeros(K, int)
        stopped = np.zeros(K, int)
        curves = []
    else:
        final = {k: torch.empty_like(p, requires_grad=False) for k, p in params.items()}
        end = np.array([j["epochs"] for j in jobs])
        writes = set(end)
    for epoch in range(1, epochs + 1):
        for _ in range(steps):
            g.replay()
        if inner:
            vgraph.replay()
            score = check.cpu().numpy().astype(float)
            assert np.isfinite(score).all(), score
            improved = (score < best) & (stopped == 0)
            best[improved] = score[improved]
            chosen[improved] = epoch
            curves.append(np.where(stopped == 0, score, np.nan))
            stopped[((epoch - chosen) >= PATIENCE) & (stopped == 0)] = epoch
            if (stopped > 0).all():
                break
        elif epoch in writes:
            indices = torch.as_tensor(np.where(end == epoch)[0], device="cuda")
            with torch.no_grad():
                for k, p in params.items():
                    final[k].index_copy_(0, indices, p.index_select(0, indices))
    assert int(cursor) == epoch * steps
    if inner:
        stopped[stopped == 0] = epochs
        return chosen, best, stopped, np.asarray(curves)
    # Standard state_dict tensors are saved at each model's own epoch, with no test-time updates.
    assert all(torch.isfinite(v).all().item() for v in final.values())
    return {n: w.cpu() for n, w in final.items()}


def train_band(ds, band, folds, selectors, work):
    start = time.perf_counter()
    dest = work / band
    dest.mkdir(exist_ok=True)
    x = torch.from_numpy(ds[band]).cuda()
    y = torch.tensor(ds["y"], dtype=torch.float32, device="cuda")
    rows = []
    for q, (steps, jobs) in enumerate(pack(selectors, True)):
        path = dest / f"inner_{q:02d}.csv"
        if not path.exists():
            print(band, "inner", q, len(jobs), "fits", steps, "steps/epoch", flush=True)
            chosen, best, stopped, curves = run_pack(x, y, jobs, steps, True, 33100 + q)
            rr = [
                {
                    **{n: j[n] for n in ("rep", "fold", "inner", "seed")},
                    "epoch": ep,
                    "mse": v,
                    "stop": st,
                }
                for j, ep, v, st in zip(jobs, chosen, best, stopped)
            ]
            np.save(dest / f"mse_curves_{q:02d}.npy", curves)
            pd.DataFrame(rr).to_csv(path, index=False)
            print(
                "inner",
                q,
                "sec",
                round(time.perf_counter() - start, 1),
                "epochs",
                int(min(chosen)),
                np.median(chosen),
                int(max(chosen)),
                flush=True,
            )
        rows.append(pd.read_csv(path))
    cv = pd.concat(rows, ignore_index=True)
    assert len(cv) == 100 and not cv.duplicated(["rep", "fold", "inner"]).any()
    cv.to_csv(dest / "inner.csv", index=False)
    selected = cv.groupby(["rep", "fold"])["epoch"].median().round().astype(int).clip(lower=1)
    selected.rename("epochs").to_csv(dest / "refit_epochs.csv")
    js = [
        dict(**j, epochs=int(selected.at[(j["rep"], j["fold"])]), seed=s)
        for j in folds
        for s in SEEDS
    ]
    for q, (steps, jobs) in enumerate(pack(js, False)):
        path = dest / f"weights_{q:02d}.pt"
        if path.exists():
            continue
        print(
            band,
            "refit",
            q,
            len(jobs),
            "fits",
            steps,
            "steps",
            min(j["epochs"] for j in jobs),
            max(j["epochs"] for j in jobs),
            "epochs",
            flush=True,
        )
        weights = run_pack(x, y, jobs, steps, False, 88600 + q)
        temp = path.with_suffix(".tmp")
        keys = [{k: j[k] for k in ["rep", "fold", "seed", "epochs"]} for j in jobs]
        torch.save(dict(band=band, keys=keys, weights=weights), temp)
        temp.replace(path)
        print(band, "refit", q, "done sec", round(time.perf_counter() - start, 1), flush=True)
    print("DONE training", band, round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    work = parser.parse_args().work_dir.resolve()
    if not (work / "data.npz").is_file() or not (work / "partitions.csv").is_file():
        parser.error("Run prepare.py first with the same --work-dir.")
    if not torch.cuda.is_available():
        parser.error("The batched training step requires a CUDA device.")
    if not (work / "design.json").exists() and any((work / k).exists() for k in BANDS):
        parser.error("Training outputs without a matching design.json. Use a new --work-dir.")
    with np.load(work / "data.npz", allow_pickle=False) as archive:
        data = dict(archive)
    folders, inners = make_partitions(data, work)
    meta = dict(
        ranges=BANDS,
        model=KW,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        batch_size=BS,
        optimizer="AdamW",
        patience=PATIENCE,
        model_seeds=SEEDS,
        max_epochs=EPOCHS,
        device=torch.cuda.get_device_name(),
        pytorch=torch.__version__,
        numpy=np.__version__,
        pack=MAX_PACK,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                work / "data.npz",
                work / "partitions.csv",
                work / "inner_partitions.csv",
                ROOT / "idasnet/model.py",
                ROOT / "data/build.py",
                Path(__file__),
                Path(__file__).with_name("batched.py"),
                Path(__file__).with_name("parallel.py"),
                Path(__file__).with_name("prepare.py"),
                ROOT / "data/folds.py",
            ]
        },
    )
    path = work / "design.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(meta)):
        raise ValueError("Run settings or inputs changed. Use a new --work-dir.")
    path.write_text(json.dumps(meta, indent=2))
    for band in ("350-1100", "650-695", "625-720", "600-750"):
        train_band(data, band, folders, inners, work)

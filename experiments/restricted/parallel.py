"""Fit IDASNet models in parallel with separate parameters and gradients."""

import sys, time
from pathlib import Path
import torch
from torch.func import functional_call, vmap
from torch import nn
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from idasnet.model import HybridDualAttentionSpectralNet as Net

torch.set_num_threads(1)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
KW = dict(stem_channels=16, feature_channels=32, deep_channels=64, hidden_dim=64, dropout=0.15)


def make_base(L, seed):
    torch.random.default_generator.manual_seed(int(seed))
    return Net(length=L, **KW)


def construct(L, seeds):
    mats = [make_base(L, s) for s in seeds]
    base = mats[0]
    params = {
        k: nn.Parameter(torch.stack([m.state_dict()[k] for m in mats]).cuda())
        for k in base.state_dict()
    }

    def apply(p, x):
        return functional_call(base, p, (x,))["pred"].squeeze(-1)

    f = vmap(apply, in_dims=(0, 0), randomness="different")
    return base, params, f


def step(f, p, o, x, y, m):
    o.zero_grad(set_to_none=True)
    out = f(p, x)
    err = (out - y).square()
    loss = ((err * m).sum(1) / m.sum(1).clamp_min(1)).sum()
    loss.backward()
    o.step()

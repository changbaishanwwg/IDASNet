"""Batched matrix operations for parallel IDASNet fits.

Input axes are model, batch, channel and wavelength. Each parameter tensor stacks
the corresponding state_dict entries across models.
"""

import torch
import torch.nn.functional as F


def batched(p, x, train, drop=0.15):
    K, B = x.shape[:2]

    def lin(a, name):
        return torch.baddbmm(p[name + ".bias"][:, None], a, p[name + ".weight"].transpose(1, 2))

    def gate(a, name):
        return lin(F.silu(lin(a, name + ".mlp.0")), name + ".mlp.2").sigmoid()

    def conv(a, name, bias=False):
        w = p[name + ".weight"]
        L = a.size(-1)
        n = w.size(-1)
        if n > 1:
            a = (
                F.pad(a, (n // 2, n // 2))
                .unfold(-1, n, 1)
                .permute(0, 1, 3, 2, 4)
                .reshape(K, L * B, -1)
            )
        else:
            a = a.permute(0, 1, 3, 2).reshape(K, L * B, -1)
        # (K, output, channel*kernel) @ (K, channel*kernel, L*B)
        r = torch.bmm(w.flatten(2), a.transpose(1, 2))
        if bias:
            r = r + p[name + ".bias"].unsqueeze(-1)
        return r.reshape(K, -1, B, L).permute(0, 2, 1, 3)

    def norm(a, name):
        z = a.permute(1, 0, 2, 3).contiguous().view(B, K * a.size(2), -1)
        z = F.group_norm(z, K * 8, p[name + ".weight"].flatten(), p[name + ".bias"].flatten())
        return z.view(B, K, a.size(2), -1).transpose(0, 1)

    def act(a, name):
        return F.silu(norm(conv(a, name + ".block.0"), name + ".block.1"))

    def res(a, name):
        z = F.silu(norm(conv(a, name + ".conv1"), name + ".gn1"))
        z = F.dropout(z, p=drop / 2, training=train)
        return F.silu(a + norm(conv(z, name + ".conv2"), name + ".gn2"))

    def pool(a):
        return F.max_pool1d(a.flatten(0, 1), 2).view(K, B, a.size(2), -1)

    a = x * gate(x.mean(3), "raw_channel_attention").unsqueeze(3)
    deep = act(act(a, "raw_to_stem"), "stem_conv")
    local = act(a, "local_branch")
    g = conv(torch.cat((deep, local), 2), "shallow_fusion.gate.0", True).sigmoid()
    a = g * deep + (1 - g) * local
    a = a * gate(a.mean(2), "wavelength_attention").unsqueeze(2)
    a = a * gate(a.mean(3), "feature_channel_attention").unsqueeze(3)
    a = res(pool(act(a, "conv2")), "res1")
    a = res(pool(act(a, "conv3")), "res2")
    h = torch.cat([a.mean(3), a.max(3).values], 2)
    h = F.silu(lin(F.dropout(h, drop, train), "head.2"))
    return lin(F.dropout(h, drop, train), "head.5").squeeze(2)


def fast(base):
    return lambda p, x: batched(p, x, base.training, base.head[1].p)


if __name__ == "__main__":
    import parallel
    from parallel import make_base

    old = parallel.construct

    def build(L, seeds):
        b, p, _ = old(L, seeds)
        return b, p, fast(b)

    parallel.construct = build
    for L in (10, 20, 31, 151):
        torch.manual_seed(321)
        x = torch.randn(3, 8, 5, L, device="cuda")
        net, p, f = build(L, [0, 1, 2])
        net.eval()
        pred = f(p, x)
        pred.square().mean(1).sum().backward()
        for i in range(3):
            ref = make_base(L, i).cuda().eval()
            y = ref(x[i])["pred"].flatten()
            torch.testing.assert_close(pred[i], y, rtol=1e-4, atol=2e-5)
            y.square().mean().backward()
            gg = torch.cat([p[n].grad[i].ravel() for n in p])
            true = torch.cat([a.grad.ravel() for a in ref.parameters()])
            diff = float((true - gg).norm() / true.norm())
            assert diff < 0.001, diff
        print("verified", L, "rel gradient diff", diff)

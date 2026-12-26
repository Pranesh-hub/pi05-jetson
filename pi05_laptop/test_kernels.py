"""Checks the three attention kernels against PyTorch in full precision, with random numbers. Needs no model, takes a few seconds.     python test_kernels.py"""
import torch

import cuda_kernels as K8
import model as M

D, L, s, bad = "cuda", K8._l, torch.cuda.Stream(), 0
off = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()             # noqa: E731
half = lambda *sh, by=1.0: torch.randn(*sh, device=D).mul(by).half()                      # noqa: E731
empty = lambda *sh: torch.full(sh, float("nan"), device=D).half()                         # noqa: E731    a number the kernel forgets stays visible
p = lambda x: x.data_ptr()                                                                # noqa: E731


def attention(q, k, v):
    return (torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** .5, -1) @ v).transpose(1, 2).flatten(2).flatten(0, 1)


def check(name, code, *pairs):
    global bad
    e = max(off(a, b) for a, b in pairs); good = code == 0 and e < 2e-3; bad += not good
    print(f"{name:44} off by {e:.1e}  {'good' if good else f'BAD (code {code})'}", flush=True)


torch.manual_seed(0); COS, SIN = M.rope_table(1018, D)
with torch.inference_mode(), torch.cuda.stream(s):
    for n in (1, 2, 3):
        x, out = half(n * 256, 3456, by=1.5), empty(n * 256, 1152)
        e = L.pi05_vision_attention(p(x), p(out), n, s.cuda_stream)
        check(f"vision attention, {n} pictures", e, (out, attention(*[z.float().view(n, 256, 16, 72).transpose(1, 2) for z in x.split(1152, 1)])))
    for S in (40, 128, 384, 389, 512, 640, 918):
        x, c, n, out, pk, pv, room = half(S, 2560, by=1.5), COS[:S].contiguous(), SIN[:S].contiguous(), empty(S, 2048), empty(S, 256), empty(S, 256), empty((S + 31) // 32 * 16384)
        e, f = L.pi05_prefix_attention(p(x), p(room), p(pk), p(pv), p(c), p(n), p(out), S, s.cuda_stream), x.float()
        k, v = M.rot(f[:, 2048:2304], c, n), f[:, 2304:]
        check(f"backbone attention, {S} tokens", e, (out, attention(M.rot(f[:, :2048].view(1, S, 8, 256).transpose(1, 2), c, n), k[None, None], v[None, None])), (pk, k), (pv, v))
    for S in (1, 63, 64, 384, 389, 512, 918):
        x, pk, pv, c, n, out, kv = half(50, 2560, by=2), half(S, 256, by=2), half(S, 256), COS[S:S + 50].contiguous(), SIN[S:S + 50].contiguous(), empty(50, 2048), empty(31, 8192, 2)
        e = L.pi05_pack_cache(p(pk), p(pv), p(kv), S, s.cuda_stream) | L.pi05_expert_attention(p(x), p(kv), p(c), p(n), p(out), 50, S, s.cuda_stream); f = x.float()
        k, v = torch.cat([pk.float(), M.rot(f[:, 2048:2304], c, n)]), torch.cat([pv.float(), f[:, 2304:]])
        check(f"expert attention, {S} cached tokens", e, (out, attention(M.rot(f[:, :2048].view(1, 50, 8, 256).transpose(1, 2), c, n), k[None, None], v[None, None])))
print("ALL GOOD" if not bad else f"{bad} CHECKS FAILED"); raise SystemExit(bool(bad))

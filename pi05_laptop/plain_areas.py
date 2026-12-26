"""Finds the plain surfaces of a camera picture (table, floor, wall) and compresses all of each surface, right up to the objects.   numpy only, runs on the CPU

1. a square (14 x 14 pixels, one token) is smooth if it has no real edge in it (wood grain is blurred away first) and no strong fine pattern;
   all contrasts are relative to the brightness, so the lighting hardly matters
2. smooth neighbours of nearly the same colour are joined into surfaces; small ones are not surfaces but parts of objects and stay whole
3. each surface keeps one token per CELL x CELL squares, the one nearest to the middle; the others go
"""
import numpy as np


def blur(x, r):
    for ax in (0, 1):
        p = np.concatenate([np.repeat(np.take(x, [0], ax), r + 1, ax), x, np.repeat(np.take(x, [-1], ax), r, ax)], ax).cumsum(ax)
        n = x.shape[ax]
        x = (np.take(p, range(2 * r + 1, n + 2 * r + 1), ax) - np.take(p, range(n), ax)) / (2 * r + 1)
    return x


def relative(im):
    """Contrast relative to the brightness, so that a dimmer lamp changes nothing: equal ratios become equal steps. A picture with an average brightness
    of 120 keeps roughly the usual 0..255 scale. The small constant keeps the noise of very dark places from looking like detail."""
    x = im.astype(np.float32)
    x = x * (120.0 / max(float(x.mean()), 4.0))
    return 130.0 * np.log((x + 25.0) / 25.0)


def surfaces(im, edge=22.0, join=18.0, smallest=5, fine=7.0, loose=2.0, invariant=True):
    """im (224, 224, 3) 0..255 -> (16, 16) int: 0 = keep, 1.. = number of the surface"""
    x = relative(im) if invariant else im.astype(np.float32)
    b = blur(x, 3)
    grain = np.sqrt(((x - b).mean(-1).reshape(16, 14, 16, 14) ** 2).mean((1, 3)))         # wood grain: up to about 5; printed patterns, stove rings, labels: 10 and more
    t = b.reshape(16, 14, 16, 14, 3).transpose(0, 2, 1, 3, 4).reshape(16, 16, 196, 3)
    q = np.sort(t, 2)
    spread = (q[:, :, 186] - q[:, :, 9]).max(-1)                                          # without the outer 5 %
    smooth = (spread < edge) & (grain < fine)
    m = t.mean(2)
    lab, k = np.zeros((16, 16), int), 0
    for y0, x0 in np.argwhere(smooth):
        if lab[y0, x0]:
            continue
        k += 1; lab[y0, x0] = k; todo, got = [(y0, x0)], [(y0, x0)]
        while todo:
            y, x = todo.pop()
            for u, v in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= u < 16 and 0 <= v < 16 and smooth[u, v] and not lab[u, v] and np.abs(m[u, v] - m[y, x]).max() < join:
                    lab[u, v] = k; todo.append((u, v)); got.append((u, v))
        if len(got) < smallest:
            for y, x in got:
                lab[y, x] = -1
    lab = np.where(lab < 0, 0, lab)
    # Strong bands in wood pass the strict limit here and fail it there: squares that touch a surface and have its colour belong to it, up to a looser limit.
    # An object's outline differs in colour or is much stronger, so it stays.
    for _ in range(6):
        add = []
        for y, x in np.argwhere((lab == 0) & (spread < edge * loose) & (grain < fine)):
            near = [(u, v) for u in range(max(0, y - 1), min(16, y + 2)) for v in range(max(0, x - 1), min(16, x + 2)) if lab[u, v]]
            if len(near) >= 2:
                c = np.array([m[u, v] for u, v in near]); d = np.abs(c - m[y, x]).max(-1)
                if d.min() < join and np.median(d) < 1.6 * join:
                    add.append((y, x, lab[near[int(d.argmin())]]))
        if not add:
            break
        for y, x, k in add:
            lab[y, x] = k
    return lab


def keep_mask(lab, cell=4):
    """(16, 16) bool: tokens that stay"""
    keep = lab == 0
    for s in range(1, lab.max() + 1):
        yx = np.argwhere(lab == s)
        for c in {(y // cell, x // cell) for y, x in yx}:
            g = yx[(yx[:, 0] // cell == c[0]) & (yx[:, 1] // cell == c[1])]
            y, x = g[np.abs(g - g.mean(0)).sum(1).argmin()]
            keep[y, x] = True
    return keep


def spread_out(a):
    """The largest value of each square and its 8 neighbours"""
    p = np.pad(a, 1, mode="edge")
    return np.max([p[y:y + 16, x:x + 16] for y in range(3) for x in range(3)], 0)


def important(score, share=0.35):
    """score (16, 16): how much the task looked at each square in the last answer -> bool, the most looked-at `share` of the picture, neighbours included"""
    s = score + 0.5 * spread_out(score)
    return s >= np.sort(s.reshape(-1))[int(256 * (1 - share))]


def tidy(lab, score, tight=False):
    """(16, 16) bool: tokens that stay, using the region of interest as well.
    Outside that region: a square with at least 70 % compressed neighbours is compressed too (once, so an object is not eaten from the outside in).
    tight: objects outside the region also keep only one of each 2 x 2 squares, so that the model still knows something is there."""
    roi, flat = important(score), lab > 0
    p = np.pad(flat.astype(float), 1); one = np.pad(np.ones((16, 16)), 1)
    around = lambda q: sum(q[y:y + 16, x:x + 16] for y in range(3) for x in range(3)) - q[1:17, 1:17]    # noqa: E731
    alone = ~flat & ~roi & (around(p) / around(one) >= 0.7)
    keep = keep_mask(np.where(alone, 0, lab)) & ~alone
    if tight:
        for y in range(0, 16, 2):
            for x in range(0, 16, 2):
                b = np.s_[y:y + 2, x:x + 2]
                rest = keep[b] & ~roi[b] & ~flat[b]
                if rest.sum() > 1:
                    q = np.argwhere(rest); best = q[np.argmax(score[b][rest])]
                    keep[b] &= ~rest; keep[y + best[0], x + best[1]] = True
    return keep

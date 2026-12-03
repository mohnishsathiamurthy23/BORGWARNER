"""generator.py - paired synthetic side/top images from ONE parameter vector.

Every sample draws one set of true measurements (gap, 4 extrusions, tilt, hole pitch,
concentricity, skew) and renders BOTH camera views from it, so labels are consistent.
All link dimensions are PLACEHOLDERS in LinkConfig: edit them when the drawing arrives.

  python generator.py --selfcheck   # renderer vs. labels, noise-free
  python generator.py --preview     # writes preview.png
Needs numpy (+ pillow for --preview, torch for the Dataset).
"""
import argparse
import math
from dataclasses import dataclass, replace

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # rendering still works without a working torch
    torch, Dataset = None, object


@dataclass
class LinkConfig:
    px_mm: float = 0.02                  # image scale for both cameras
    plate_len: float = 10.0              # all lengths in mm (placeholders)
    plate_w: float = 6.0
    plate_t: float = 1.2
    hole_pitch: float = 6.0
    hole_d: float = 3.4
    bush_od: float = 3.3
    bore_d: float = 2.0
    gap_nom: float = 3.0                 # nominal distance between inner plate faces
    side_hw: tuple = (384, 608)          # rows, cols (multiples of 16)
    top_hw: tuple = (400, 608)
    defect_rate: float = 0.25


# ---------------------------------------------------------------- parameters
def sample_theta(rng, c, defect=None):
    """True measurements (deviation from nominal) + nuisance pose/optics for one link."""
    d = (rng.random() < c.defect_rate) if defect is None else defect
    th = dict(gap=rng.normal(0, .015), ext=[abs(rng.normal(0, .006)) for _ in range(4)],
              tilt=rng.normal(0, .08), pitch=rng.normal(0, .008),
              conc=[abs(rng.normal(0, .01)) for _ in range(2)], skew=rng.normal(0, .08), defect=bool(d))
    if d:
        sg = lambda a, b: rng.choice([-1, 1]) * rng.uniform(a, b)
        for k in rng.choice(6, size=rng.integers(1, 3), replace=False):
            if k == 0:
                for i in rng.choice(4, size=rng.integers(1, 3), replace=False):
                    th['ext'][i] = rng.uniform(.05, .4)
            elif k == 1: th['gap'] = sg(.06, .2)
            elif k == 2: th['tilt'] = sg(.4, 2.)
            elif k == 3: th['pitch'] = sg(.04, .15)
            elif k == 4: th['conc'][rng.integers(2)] = rng.uniform(.04, .2)
            else: th['skew'] = sg(.3, 1.5)
    U = rng.uniform
    th['pose_s'] = dict(dx=U(-.6, .6), dy=U(-.4, .4), rot=rng.normal(0, .5))   # link sitting on rail
    th['pose_t'] = dict(dx=U(-.6, .6), dy=U(-.5, .5), rot=rng.normal(0, 1.5))
    th['opt'] = dict(sig=U(.6, 1.3), noise=U(.004, .02), bg=U(.8, .97), obj=U(.02, .1),
                     gx=U(-.06, .06), gy=U(-.06, .06))
    return th


def targets(th):
    """Label vectors, ordered as SIDE_TARGETS / TOP_TARGETS in branches.py."""
    side = [th['gap'], *th['ext'], th['tilt']]   # ext order: top-left, top-right, bottom-left, bottom-right
    top = [th['pitch'], th['conc'][0], th['conc'][1], th['skew']]
    return np.array(side, np.float32), np.array(top, np.float32)


# ------------------------------------------------------------------ geometry
def grid(h, w, px):
    r, c = np.mgrid[0:h, 0:w].astype(np.float32)
    return (c - (w - 1) / 2) * px, ((h - 1) / 2 - r) * px      # x right, y up (mm)


def frame(X, Y, cx, cy, ang):
    """Pixel coords -> local coords of a shape centred at (cx,cy) rotated by ang degrees."""
    a = math.radians(ang)
    dx, dy = X - cx, Y - cy
    return math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy


def box(X, Y, hx, hy, r):
    """Signed distance to a rounded box centred at the origin."""
    qx, qy = np.abs(X) - (hx - r), np.abs(Y) - (hy - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def cov(sd, px):
    """Anti-aliased pixel coverage from signed distance: gives sub-pixel accurate edges."""
    return np.clip(0.5 - sd / px, 0, 1).astype(np.float32)


def blur(I, s):
    r = max(1, int(3 * s + .5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    P = np.pad(I, ((0, 0), (r, r)), 'edge')
    I = sum(k[i] * P[:, i:i + I.shape[1]] for i in range(2 * r + 1))
    P = np.pad(I, ((r, r), (0, 0)), 'edge')
    return sum(k[i] * P[i:i + I.shape[0]] for i in range(2 * r + 1))


def optics(I, rng, o):
    h, w = I.shape
    I = blur(I, o['sig'])
    xn = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    yn = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    I = I * (1 + o['gx'] * xn + o['gy'] * yn) + rng.normal(0, o['noise'], I.shape)
    return np.clip(I, 0, 1).astype(np.float32)


# --------------------------------------------------------------------- views
def render_side(th, c, rng, ideal=False):
    """Backlit silhouette (dark link on bright panel). ideal=True returns clean coverage, no pose."""
    h, w = c.side_hw
    px = c.px_mm
    X, Y = grid(h, w, px)
    p = dict(dx=0, dy=0, rot=0) if ideal else th['pose_s']
    Xl, Yl = frame(X, Y, p['dx'], p['dy'], p['rot'])
    t, g = c.plate_t, c.gap_nom + th['gap']
    yb, yt, hp = -g / 2 - t / 2, g / 2 + t / 2, (c.hole_pitch + th['pitch']) / 2
    xp, yp = frame(Xl, Yl, 0, yt, th['tilt'])                  # top plate (and its bush ends) tilts
    sd = np.minimum(box(Xl, Yl - yb, c.plate_len / 2, t / 2, .15), box(xp, yp, c.plate_len / 2, t / 2, .15))
    e, bw = th['ext'], c.bush_od / 2
    for x0, et, eb in ((-hp, e[0], e[2]), (hp, e[1], e[3])):
        sd = np.minimum(sd, box(Xl - x0, Yl - yb - (.6 * g - eb) / 2, bw, (t + eb + .6 * g) / 2, .05))
        sd = np.minimum(sd, box(xp - x0, yp - (et - .6 * g) / 2, bw, (t + .6 * g + et) / 2, .05))
    A = cov(sd, px)
    if ideal:
        return A
    o = th['opt']
    return optics(o['bg'] * (1 - A) + o['obj'] * A, rng, o)


def render_top(th, c, rng):
    """Top view: steel plate on dark rail, bush annulus in each hole, dark bore."""
    h, w = c.top_hw
    px = c.px_mm
    X, Y = grid(h, w, px)
    p, o = th['pose_t'], th['opt']
    Xl, Yl = frame(X, Y, p['dx'], p['dy'], p['rot'])
    bgv, plv, bsv, dk = rng.uniform(.08, .2), rng.uniform(.55, .75), rng.uniform(.75, .9), rng.uniform(.03, .1)
    pc = cov(box(Xl, Yl, c.plate_len / 2, c.plate_w / 2, c.plate_w / 2), px)
    tex = blur(rng.normal(0, 1, (h, w)).astype(np.float32), 5) * 0.8
    I = bgv * (1 - pc) + (plv + tex) * pc
    s, hpd = math.radians(th['skew']), (c.hole_pitch + th['pitch']) / 2
    for sgn, cn in ((-1, th['conc'][0]), (1, th['conc'][1])):
        hx, hy = sgn * hpd * math.cos(s), sgn * hpd * math.sin(s)       # plate hole centre
        a = rng.uniform(0, 2 * math.pi)
        bx, by = hx + cn * math.cos(a), hy + cn * math.sin(a)            # bore centre (offset = concentricity)
        for sd, val in ((np.hypot(Xl - hx, Yl - hy) - c.hole_d / 2, dk),
                        (np.hypot(Xl - hx, Yl - hy) - c.bush_od / 2, bsv),
                        (np.hypot(Xl - bx, Yl - by) - c.bore_d / 2, dk)):
            m = cov(sd, px) * pc
            I = I * (1 - m) + val * m
    gx, gy = rng.uniform(-3, 3), rng.uniform(-2, 2)
    I = I + rng.uniform(0, .1) * np.exp(-((Xl - gx) ** 2 + (Yl - gy) ** 2) / (2 * 1.5 ** 2)) * pc   # glare
    return optics(I, rng, o)


# ------------------------------------------------------------------- dataset
class PairedLinks(Dataset):
    """Deterministic per index. view: 'side' -> (x,y), 'top' -> (x,y), 'both' -> (xs,xt,ys,yt).
    Use different seeds for train / val so they never share links."""

    def __init__(self, n, seed=0, view="both", cfg=None, defect_rate=None):
        self.n, self.seed, self.view = n, seed, view
        self.c = cfg or LinkConfig()
        if defect_rate is not None:
            self.c = replace(self.c, defect_rate=defect_rate)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        th = sample_theta(rng, self.c)
        ys, yt = targets(th)
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        if self.view == "side":
            return T(render_side(th, self.c, rng))[None], T(ys)
        if self.view == "top":
            return T(render_top(th, self.c, rng))[None], T(yt)
        return (T(render_side(th, self.c, rng))[None], T(render_top(th, self.c, rng))[None], T(ys), T(yt))


# ---------------------------------------------------------------------- CLI
def selfcheck(n=200):
    """Measure gap and extrusion sum from the clean silhouette and compare with the labels."""
    c, eg, ee = LinkConfig(), 0.0, 0.0
    for i in range(n):
        rng = np.random.default_rng([7, i])
        th = sample_theta(rng, c)
        th['tilt'] = 0.0
        A = render_side(th, c, rng, ideal=True)
        h, w = A.shape
        mid = A[:, w // 2 - 1:w // 2 + 1].mean(1)
        idx = np.where(mid > .5)[0]
        k = np.argmax(np.diff(idx))
        gap = (1 - mid[idx[k]:idx[k + 1] + 1]).sum() * c.px_mm
        hp = (c.hole_pitch + th['pitch']) / 2
        col = int(round((w - 1) / 2 - hp / c.px_mm))
        H = A[:, col].sum() * c.px_mm
        eg = max(eg, abs(gap - (c.gap_nom + th['gap'])))
        ee = max(ee, abs(H - (2 * c.plate_t + c.gap_nom + th['gap'] + th['ext'][0] + th['ext'][2])))
    print(f"selfcheck over {n} links: max gap error {eg:.4f} mm, max extrusion-sum error {ee:.4f} mm")


def preview(path="preview.png"):
    from PIL import Image, ImageDraw
    c = LinkConfig()
    cols = []
    for j in range(4):
        rng = np.random.default_rng([3, j])
        th = sample_theta(rng, c, defect=(j % 2 == 1))
        s, t = render_side(th, c, rng), render_top(th, c, rng)
        im = Image.new("L", (304, 192 + 200 + 24), 0)
        im.paste(Image.fromarray((s * 255).astype(np.uint8)).resize((304, 192)), (0, 0))
        im.paste(Image.fromarray((t * 255).astype(np.uint8)).resize((304, 200)), (0, 192))
        ImageDraw.Draw(im).text((4, 396), f"{'DEFECT' if th['defect'] else 'good'} gap{th['gap']:+.2f} tilt{th['tilt']:+.1f} "
                                          f"ext{max(th['ext']):.2f}", fill=255)
        cols.append(im)
    sheet = Image.new("L", (304 * 4, 416))
    for j, im in enumerate(cols):
        sheet.paste(im, (304 * j, 0))
    sheet.save(path)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    if a.preview:
        preview()
    if not (a.selfcheck or a.preview):
        ap.print_help()
"""classical.py - direct sub-pixel measurements from the two camera images (numpy only).

measure_side(img, cfg) -> [gap_dev, ext_tl, ext_tr, ext_bl, ext_br, tilt_deg]   (mm / deg, deviation from nominal)
measure_top(img, cfg)  -> [pitch_dev, conc_l, conc_r, skew_deg]
Same target order as branches.py / generator.py. Returns None if the link cannot be measured.

  python classical.py --eval            # errors on 100 validation links, quick and full resolution
"""
import argparse
import math

import numpy as np

from generator import LinkConfig, render_side, render_top, sample_theta, targets

SIDE_NAMES = ["gap_mm", "ext_tl_mm", "ext_tr_mm", "ext_bl_mm", "ext_br_mm", "tilt_deg"]
TOP_NAMES = ["pitch_mm", "conc_l_mm", "conc_r_mm", "skew_deg"]
LIMITS_SIDE = np.array([.05, .05, .05, .05, .05, .5])      # placeholder reject limits (abs deviation)
LIMITS_TOP = np.array([.03, .05, .05, .5])


def _runs(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


# ------------------------------------------------------------------ side view
def _normalise(I):
    """Backlit image -> coverage in 0..1 (object=1), removing the lighting gradient."""
    h, w = I.shape
    thr = 0.5 * (np.percentile(I, 3) + np.percentile(I, 97))
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    Z = I[::4, ::4]
    m = Z > thr
    M = np.c_[np.ones(m.sum()), xs[m], ys[m]]
    k = np.linalg.lstsq(M, Z[m], rcond=None)[0]
    yy, xx = np.mgrid[0:h, 0:w]
    bg = k[0] + k[1] * xx + k[2] * yy
    obj = np.median(I[I < thr])
    return np.clip((bg - I) / (bg - obj), 0, 1)


def measure_side(I, c):
    try:
        A = _normalise(I)
        h, w = A.shape
        px = c.px_mm
        B = A > .5
        cnt = (B[1:] != B[:-1]).sum(0)

        def edges(j):
            i = np.nonzero(B[1:, j] != B[:-1, j])[0]
            return i + (0.5 - A[i, j]) / (A[i + 1, j] - A[i, j])

        s, e = max(_runs(cnt == 4), key=lambda r: r[1] - r[0])          # central window between the bushes
        m = max(2, int(.15 / px))
        cw = np.arange(s + m, e - m + 1)
        E = np.array([edges(j) for j in cw])
        xs = (cw - (w - 1) / 2) * px
        Y = ((h - 1) / 2 - E) * px                                       # y up, mm
        st = np.mean([np.polyfit(xs, Y[:, 0], 1)[0], np.polyfit(xs, Y[:, 1], 1)[0]])    # top plate slope
        sb = np.mean([np.polyfit(xs, Y[:, 2], 1)[0], np.polyfit(xs, Y[:, 3], 1)[0]])    # bottom plate slope
        b = [np.mean(Y[:, k] - (st if k < 2 else sb) * xs) for k in range(4)]
        xc = ((s + e) / 2 - (w - 1) / 2) * px
        gap = (st * xc + b[1]) - (sb * xc + b[2])
        tilt = math.degrees(math.atan(st)) - math.degrees(math.atan(sb))

        twos = _runs(cnt == 2)
        left = max([r for r in twos if r[1] < s], key=lambda r: r[1])
        right = min([r for r in twos if r[0] > e], key=lambda r: r[0])
        m2 = max(3, int(.12 / px))
        ext = []
        for (r0, r1) in (left, right):
            cols = np.arange(r0 + m2, r1 - m2 + 1)
            E2 = np.array([edges(j) for j in cols])
            x2 = (cols - (w - 1) / 2) * px
            Y2 = ((h - 1) / 2 - E2) * px
            ext.append((np.median(Y2[:, 0] - (st * x2 + b[0])), np.median((sb * x2 + b[3]) - Y2[:, 1])))
        (tl, bl), (tr, br) = ext
        return np.array([gap - c.gap_nom, tl, tr, bl, br, tilt])
    except Exception:
        return None


# ------------------------------------------------------------------- top view
def _bilinear(I, x, y):
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    x0, y0 = np.clip(x0, 0, I.shape[1] - 2), np.clip(y0, 0, I.shape[0] - 2)
    return (I[y0, x0] * (1 - fx) * (1 - fy) + I[y0, x0 + 1] * fx * (1 - fy) +
            I[y0 + 1, x0] * (1 - fx) * fy + I[y0 + 1, x0 + 1] * fx * fy)


def _circle_fit(px_, py_):
    A = np.c_[px_, py_, np.ones_like(px_)]
    d = np.linalg.lstsq(A, -(px_ ** 2 + py_ ** 2), rcond=None)[0]
    return -d[0] / 2, -d[1] / 2


def measure_top(I, c):
    try:
        h, w = I.shape
        px = c.px_mm
        lo, hi = np.percentile(I, 3), np.percentile(I, 97)
        bright = I[I > 0.5 * (lo + hi)]
        thr = 0.5 * (lo + np.median(bright))                              # plate vs rail
        mask = I > thr
        cols = np.nonzero(mask.any(0))[0]
        cxp = (cols[0] + cols[-1]) / 2
        half = int(1.8 / px)
        js = np.arange(int(cxp) - half, int(cxp) + half + 1)
        top, bot = [], []
        for j in js:
            f = np.nonzero(mask[1:, j] != mask[:-1, j])[0]
            for i, lst in ((f[0], top), (f[-1], bot)):
                lst.append(i + (thr - I[i, j]) / (I[i + 1, j] - I[i, j]))
        xm = (js - (w - 1) / 2) * px
        Yt, Yb = ((h - 1) / 2 - np.array(top)) * px, ((h - 1) / 2 - np.array(bot)) * px
        slope = np.mean([np.polyfit(xm, Yt, 1)[0], np.polyfit(xm, Yb, 1)[0]])
        axis = math.degrees(math.atan(slope))
        xc = (cxp - (w - 1) / 2) * px
        yc = 0.5 * (np.polyfit(xm, Yt, 1)[0] * xc + np.mean(Yt - np.polyfit(xm, Yt, 1)[0] * xm) +
                    np.polyfit(xm, Yb, 1)[0] * xc + np.mean(Yb - np.polyfit(xm, Yb, 1)[0] * xm))
        dk, bsv = np.percentile(I, 3), np.percentile(I[mask], 90)
        tb = 0.5 * (dk + bsv)
        yy, xx = np.mgrid[0:h, 0:w]
        X, Yg = (xx - (w - 1) / 2) * px, ((h - 1) / 2 - yy) * px
        a = math.radians(axis)
        bores, rings = [], []
        for sg in (-1, 1):
            bx, by = xc + sg * c.hole_pitch / 2 * math.cos(a), yc + sg * c.hole_pitch / 2 * math.sin(a)
            for _ in range(5):                                            # bore centroid
                win = (X - bx) ** 2 + (Yg - by) ** 2 < 1.4 ** 2
                wt = np.clip((tb - I) / (tb - dk), 0, 1) * win
                bx, by = (wt * X).sum() / wt.sum(), (wt * Yg).sum() / wt.sum()
            th = np.linspace(0, 2 * math.pi, 120, endpoint=False)
            cx_, cy_ = bx, by
            for lo_r, hi_r in ((1.45, 1.90), (1.58, 1.77)):               # ring search, then narrower around the fit
                rr = np.arange(lo_r, hi_r, px / 4)
                qx = (cx_ + rr[None, :] * np.cos(th)[:, None]) / px + (w - 1) / 2
                qy = (h - 1) / 2 - (cy_ + rr[None, :] * np.sin(th)[:, None]) / px
                prof = _bilinear(I, qx, qy)
                kk = np.clip(prof.argmin(1), 1, len(rr) - 2)
                n_ = np.arange(120)
                p0, p1, p2 = prof[n_, kk - 1], prof[n_, kk], prof[n_, kk + 1]
                off = 0.5 * (p0 - p2) / (p0 - 2 * p1 + p2 + 1e-9)
                r_ = rr[kk] + np.clip(off, -1, 1) * px / 4
                ex, ey = cx_ + r_ * np.cos(th), cy_ + r_ * np.sin(th)
                fx, fy = _circle_fit(ex, ey)
                res = np.abs(np.hypot(ex - fx, ey - fy) - np.median(np.hypot(ex - fx, ey - fy)))
                keep = res < np.percentile(res, 80)
                cx_, cy_ = _circle_fit(ex[keep], ey[keep])
            bores.append((bx, by))
            rings.append((cx_, cy_))
        pitch = math.hypot(rings[1][0] - rings[0][0], rings[1][1] - rings[0][1])
        line = math.degrees(math.atan2(rings[1][1] - rings[0][1], rings[1][0] - rings[0][0]))
        conc = [math.hypot(bores[i][0] - rings[i][0], bores[i][1] - rings[i][1]) for i in range(2)]
        return np.array([pitch - c.hole_pitch, conc[0], conc[1], line - axis])
    except Exception:
        return None


# ----------------------------------------------------------------- evaluation
def evaluate(c, n=100, seed=1000):
    ths = [sample_theta(np.random.default_rng([seed, i]), c) for i in range(n)]
    out = {}
    for view, fn, names, lim in (("side", measure_side, SIDE_NAMES, LIMITS_SIDE), ("top", measure_top, TOP_NAMES, LIMITS_TOP)):
        T, P, fail = [], [], 0
        for i, th in enumerate(ths):
            rng = np.random.default_rng([seed, i])
            th = sample_theta(rng, c)                                     # same stream as the dataset
            img = render_side(th, c, rng) if view == "side" else render_top(th, c, rng)
            p = (measure_side if view == "side" else measure_top)(img, c)
            y = targets(th)[0 if view == "side" else 1]
            if p is None:
                fail += 1
                continue
            T.append(y)
            P.append(p)
        T, P = np.array(T), np.array(P)
        err = np.abs(P - T)
        base = np.abs(T).mean(0)
        print(f"\n{view} view  (failed to measure: {fail}/{n})")
        print(f"{'target':10s} {'baseline':>9s} {'MAE':>8s} {'p95':>8s} {'max':>8s}  ratio")
        for k, nm in enumerate(names):
            print(f"{nm:10s} {base[k]:9.3f} {err[:, k].mean():8.4f} {np.percentile(err[:, k], 95):8.4f} {err[:, k].max():8.4f}  {err[:, k].mean() / base[k]:.2f}x")
        bad_t, bad_p = (np.abs(T) >= lim).any(1), (np.abs(P) >= lim).any(1)
        print(f"truly bad links {bad_t.sum()}, escapes (bad passed) {(bad_t & ~bad_p).sum()}, false rejects {(~bad_t & bad_p).sum()}")
        out[view] = err
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.eval:
        print("=== quick: 0.04 mm/px ===")
        evaluate(LinkConfig(px_mm=0.04, side_hw=(192, 304), top_hw=(208, 304)))
        print("\n=== full: 0.02 mm/px ===")
        evaluate(LinkConfig())
    else:
        ap.print_help()

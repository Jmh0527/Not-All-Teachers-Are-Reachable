#!/usr/bin/env python3
"""Build the animated Figure 1 used on the project homepage.

The paper's Figure 1 is built once by the paper's own generator; this script
monkey-patches three of its helpers so the optimization arrows can be grown
along their paths and the three panels can be revealed in sequence:

  (a) fades in, then its arrow grows from pi_S to the projection pi*_T,
  (b) fades in, then its arrow grows from pi_S to pi*_S,
  (c) fades in, then its arrow grows from pi_S to the interpolated pi_T.

Because nothing is redrawn or re-laid out, no anchor moves between frames: the
last frame IS the paper figure.  Verified against a clean render of the paper
figure at the same dpi (mean abs pixel difference ~0.005, the only differences
being arrowhead antialiasing).

Two steps, because rendering a few hundred high-dpi frames is slow:

    python3 figures/make_fig1_animation.py /tmp/anim1 --dpi 240 --frames 264
    python3 figures/make_fig1_gif.py /tmp/anim1 figures/fig1_motivation.gif \
        --step 1 --duration 35

`--frames` scales the whole timeline, so raising it only makes the motion
finer; the pacing and the total duration stay where they are.

Requirements: matplotlib + PIL.  `make_figure1.py` is read from the paper
repository, not copied here -- point PAPER_SCRIPTS at it.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# make_figure1.py 不随代码发布, 需指向论文工程里的绘图脚本目录
PAPER_SCRIPTS = os.environ.get("PAPER_SCRIPTS") or os.path.join(REPO, "paper", "scripts")
if not os.path.isfile(os.path.join(PAPER_SCRIPTS, "make_figure1.py")):
    sys.exit(f"找不到 make_figure1.py, 请用 PAPER_SCRIPTS 指向论文绘图脚本目录 (当前: {PAPER_SCRIPTS})")
sys.path.insert(0, PAPER_SCRIPTS)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import make_figure1 as F  # noqa: E402

# ── instrumentation: record what gets built, make arrows growable ─────────
CARD_AXES, SKETCH_AXES = [], []
PATHS = []              # one entry per optimization arrow

_new_card, _sketch_axes = F.new_card, F._sketch_axes


def new_card(fig, x0):
    ax = _new_card(fig, x0)
    CARD_AXES.append(ax)
    return ax


def sketch_axes(fig, x0, w):
    ax = _sketch_axes(fig, x0, w)
    SKETCH_AXES.append(ax)
    return ax


def path_arrow(ax, path, color, lw=1.2, ls="-", ms=7.0, z=6, back=2):
    """The paper's arrow, but the stroke starts empty and is refilled frame by
    frame, and the head is a polygon whose vertices move with the tip."""
    line, = ax.plot([], [], color=color, lw=lw, zorder=z,
                    ls=F.DASH if ls != "-" else "-", dash_capstyle="round")
    head = Polygon([(0.0, 0.0)] * 3, closed=True, fc=color, ec="none",
                   zorder=z + 0.01)
    head.set_visible(False)
    ax.add_patch(head)
    PATHS.append(dict(ax=ax, line=line, head=head,
                      path=np.asarray(path, float), ms=ms))


F.new_card, F._sketch_axes, F.path_arrow = new_card, sketch_axes, path_arrow


class Curve:
    """One dashed performance curve inside an inset sketch axes."""

    def __init__(self, ax, line):
        self.line = line
        self.xs = np.asarray(line.get_xdata(), float)
        self.ys = np.asarray(line.get_ydata(), float)
        self.color = line.get_color()
        tip = np.array([self.xs[-1], self.ys[-1]])
        # The terminal ball is two single-marker lines -- the disc and its
        # specular highlight -- and the highlight is offset by a fraction of a
        # point, so match by proximity; exact equality leaves it behind.
        r = 0.05
        self.sat = [ln for ln in ax.get_lines()
                    if len(ln.get_xdata()) == 1
                    and abs(ln.get_xdata()[0] - tip[0]) < r
                    and abs(ln.get_ydata()[0] - tip[1]) < r]
        self.base = [np.array([ln.get_xdata()[0], ln.get_ydata()[0]])
                     for ln in self.sat]
        self.tip = tip
        # The (a)/(b)/(c) tag rides the tip so it never floats at the final
        # height while the curve is still short.
        self.tag = [t for t in ax.texts
                    if t.get_color() == self.color and t.get_text().strip()]
        self.tag_pos = [t.get_position() for t in self.tag]

    def set(self, t):
        k = max(2, int(round(t * (len(self.xs) - 1))) + 1)
        self.line.set_data(self.xs[:k], self.ys[:k])
        new = np.array([self.xs[k - 1], self.ys[k - 1]])
        d = new - self.tip
        for ln, b in zip(self.sat, self.base):
            ln.set_data([b[0] + d[0]], [b[1] + d[1]])
        for tx, p in zip(self.tag, self.tag_pos):
            tx.set_position((p[0] + d[0], p[1] + d[1]))


def ink(ax):
    """Every artist of an axes that can be faded, including the arrow patch
    that `annotate(..., arrowprops=...)` keeps beside itself -- that patch is
    a separate artist and does NOT inherit the annotation's alpha, so leaving
    it out leaves arrowheads on screen in frame 0."""
    out = []
    for a in ax.get_children():
        if not hasattr(a, "set_alpha"):
            continue
        out.append(a)
        ap = getattr(a, "arrow_patch", None)
        if ap is not None:
            out.append(ap)
    return out


def ease_out(t, p=2.6):
    """Training converges: fast at first, settling onto the target."""
    return 1.0 - (1.0 - t) ** p


# ── timeline ─────────────────────────────────────────────────────────────
# Windows are laid out on a canonical 88-frame timeline and then scaled to
# whatever `--frames` asks for, so raising the frame count refines the motion
# without changing the pacing or the total duration.
BASE_N = 88
FIN = {"a": (0, 5), "b": (26, 33), "c": (54, 60)}       # fade-in windows
GROW = {"a": (5, 26), "b": (33, 54), "c": (60, 82)}     # path-growth windows


def state(f, n=BASE_N):
    # Window edges are scaled into fractional frame indices, so the last frame
    # of a ramp can land a hair above 1.0.  ease_out raises that to a
    # fractional power, which returns a complex number for a negative base, so
    # clamp the progress before easing.  The clamps on a and g below only
    # absorb the same rounding; the branches already handle the real bounds.
    s = (n - 1) / (BASE_N - 1)
    out = {}
    for ph in "abc":
        f0, f1 = (v * s for v in FIN[ph])
        a = 0.0 if f <= f0 else (1.0 if f >= f1 else (f - f0) / (f1 - f0))
        g0, g1 = (v * s for v in GROW[ph])
        g = 0.0 if f < g0 else (
            1.0 if f >= g1 else ease_out(min(1.0, (f + 1 - g0) / (g1 - g0))))
        out[ph] = (min(1.0, max(0.0, a)), min(1.0, max(0.0, g)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output directory for the frame sequence")
    ap.add_argument("--dpi", type=int, default=240)
    ap.add_argument("--frames", type=int, default=BASE_N,
                    help="number of frames; the timeline scales with it, so the "
                         "pacing stays put and only the motion gets finer")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig = plt.figure(figsize=(F.FIG_W, F.FIG_H), dpi=200)
    for x0, fn in zip(F.CARD_X, (F.panel_a, F.panel_b, F.panel_c)):
        fn(F.new_card(fig, x0))
    F.perf_panel(fig)

    # sketch 0 holds (a)'s curve; sketch 1 holds (b)'s and (c)'s on one axis
    curves = {}
    for ax in SKETCH_AXES:
        for ln in ax.get_lines():
            if len(ln.get_xdata()) == 90 and ln.get_linestyle() not in ("-", "-"):
                c = Curve(ax, ln)
                curves[c.color] = c
    cur = {"a": curves[F.C_PURPLE], "b": curves[F.C_BLUE], "c": curves[F.C_GREEN]}

    green_group = set(ink(SKETCH_AXES[1]))
    c_only = set(cur["c"].sat) | set(cur["c"].tag) | {cur["c"].line}
    groups = {
        "a": ink(CARD_AXES[0]) + ink(SKETCH_AXES[0]),
        "b": ink(CARD_AXES[1]) + sorted(green_group - c_only, key=id),
        "c": ink(CARD_AXES[2]) + sorted(c_only, key=id),
    }
    paths_by_phase = {ph: [p for p in PATHS if p["ax"] is CARD_AXES[i]]
                      for i, ph in enumerate("abc")}
    base_alpha = {id(a): a.get_alpha() for g in groups.values() for a in g}

    def set_alpha(phase, k):
        """Fade a card in.

        The sheet fill is ~25 stacked translucent polygons, so per-artist alpha
        compounds and a nominal 0.2 draws at roughly half strength.  A card is
        therefore either hidden outright or fully drawn, and the fade only
        interpolates over the few middle frames where the ramp is invisible.
        """
        for a in groups[phase]:
            b = base_alpha[id(a)]
            a.set_alpha(0.0 if k <= 0.0 else (k if b is None else b * k))

    def set_path(p, t):
        path = p["path"]
        if t <= 0.0:
            p["line"].set_data([], [])
            p["head"].set_visible(False)
            return
        k = max(2, int(round(t * (len(path) - 1))) + 1)
        pts = path[:k]
        p["line"].set_data(pts[:, 0], pts[:, 1])
        p0, p1 = pts[max(0, k - 14)], pts[-1]
        d = p1 - p0
        n = np.linalg.norm(d)
        if n == 0.0:
            p["head"].set_visible(False)
            return
        d = d / n
        nrm = np.array([-d[1], d[0]])
        L = p["ms"] / (72.0 * F.IN_PER_UNIT)
        W = 0.42 * L
        p["head"].set_xy([p1, p1 - L * d + W * nrm, p1 - L * d - W * nrm])
        p["head"].set_visible(True)

    def draw_frame(f):
        for ph, (a, g) in state(f, args.frames).items():
            set_alpha(ph, a)
            for p in paths_by_phase[ph]:
                set_path(p, g)
            cur[ph].set(g)

    for f in range(args.frames):
        draw_frame(f)
        fig.set_dpi(args.dpi)
        fig.savefig(os.path.join(args.out, f"f{f:03d}.png"), dpi=args.dpi)
        if f % 20 == 0:
            print(f"frame {f}/{args.frames}", flush=True)

    # the finished figure at print resolution, as a static fallback
    draw_frame(args.frames)
    fig.set_dpi(300)
    fig.savefig(os.path.join(args.out, "fig1_motivation.png"), dpi=300)
    print(f"rendered {args.frames} frames at {args.dpi} dpi -> {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assemble rendered frames into the homepage Figure 1 GIF.

Runs after `make_fig1_animation.py`:

    python3 figures/make_fig1_animation.py /tmp/anim1 --dpi 240 --frames 264
    python3 figures/make_fig1_gif.py /tmp/anim1 figures/fig1_motivation.gif \
        --step 1 --duration 40

Why this is not a one-liner over `Image.save(append_images=...)`:

  * ONE GLOBAL PALETTE.  Quantizing each frame separately writes a fresh
    768-byte palette table per frame, which defeats the inter-frame delta
    compression that keeps a large GIF small.  A single table derived from a
    mosaic of frames spread over the timeline costs one table in total, at no
    visible quality loss for a figure like this.  Measured at 1560x762 /
    45 frames: 4.98 MB per-frame vs 0.48 MB global at 48 colors.
  * THE LAST FRAME IS ALWAYS THE FINISHED FIGURE, held for `--hold` ms, so a
    reader who looks away still lands on the result frame.
  * `disposal=1` (leave in place) instead of `disposal=2` (restore to
    background): with a full-frame mosaic background the background is uniform,
    and disposal=1 lets the encoder emit only the changed rectangle.

Colours: 48 is the default.  At 32 the figure is already indistinguishable
under a VLM comparison; 48 keeps margin for the gradient sheet fills.
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="directory of f000.png ... frames")
    ap.add_argument("out", help="output .gif path")
    ap.add_argument("--colors", type=int, default=48)
    ap.add_argument("--step", type=int, default=1,
                    help="keep every Nth rendered frame; raise it to trade "
                         "smoothness for file size")
    ap.add_argument("--duration", type=int, default=40,
                    help="ms per frame. GIF stores delays in centiseconds, so "
                         "this is snapped to a multiple of 10; keep it at or "
                         "above 20 or viewers clamp it to 100ms")
    ap.add_argument("--hold", type=int, default=450,
                    help="extra ms the finished figure is held")
    args = ap.parse_args()

    allf = sorted(glob.glob(os.path.join(args.src, "f[0-9][0-9][0-9].png")))
    if not allf:
        sys.exit(f"no frames in {args.src}")
    files = allf[::args.step]
    if files[-1] != allf[-1]:
        files.append(allf[-1])          # always end on the finished figure

    frames = [Image.open(f).convert("RGB") for f in files]
    hold = max(1, int(round(args.hold / args.duration)))
    frames += [frames[-1]] * hold
    final = np.asarray(frames[len(files) - 1], int)

    sample = [frames[0], frames[len(files) // 3],
              frames[2 * len(files) // 3], frames[len(files) - 1]]
    w, h = frames[0].size
    mosaic = Image.new("RGB", (w, h * len(sample)))
    for i, f in enumerate(sample):
        mosaic.paste(f, (0, i * h))
    pal = mosaic.quantize(colors=args.colors, method=Image.MEDIANCUT,
                          dither=Image.NONE)
    quantized = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    quantized[0].save(args.out, save_all=True, append_images=quantized[1:],
                      duration=args.duration, loop=0, optimize=True,
                      disposal=1)

    got = np.asarray(quantized[len(files) - 1].convert("RGB"), int)
    print(f"{args.out}: {os.path.getsize(args.out)/1e6:.2f} MB, "
          f"{len(quantized)} frames ({len(files)} + {hold} hold), {w}x{h}, "
          f"{args.colors} colors, quant err {np.abs(got - final).mean():.2f}")


if __name__ == "__main__":
    main()

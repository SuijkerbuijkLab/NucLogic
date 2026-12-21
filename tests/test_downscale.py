"""Downscaling for segmentation: shapes, alignment, and Off leaves everything untouched."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import PROJECT_ROOT  # noqa: E402,F401

import numpy as np

from utils.segment import downscale_xy, upscale_xy

failures = []


def check(label, cond, detail=""):
    if not cond:
        failures.append(f"{label}: {detail}")
    print(f"  [{'PASS' if cond else 'FAIL'}] {label} {detail if not cond else ''}",
          flush=True)


image = np.random.randint(0, 65535, (3, 50, 61)).astype(np.uint16)
check("Off returns the same image", downscale_xy(image, 1) is image)
check("Off returns the same mask", upscale_xy(image, 1, image.shape) is image)

yy, xx = np.mgrid[:50, :61]
disk = np.broadcast_to((yy - 24) ** 2 + (xx - 31) ** 2 < 15**2, image.shape)
for factor in (2, 3, 4):
    small = downscale_xy(image, factor)
    expected = (3, -(-50 // factor), -(-61 // factor))
    check(f"{factor}x: XY shrinks, Z does not", small.shape == expected, f"{small.shape}")
    check(f"{factor}x: block average", np.isclose(
        small[1, 2, 3], image[1, 2 * factor:3 * factor, 3 * factor:4 * factor].mean()))

    mask = (downscale_xy(disk.astype(np.uint16) * 1000, factor) > 500).astype(np.uint16) * 7
    back = upscale_xy(mask, factor, image.shape)
    check(f"{factor}x: back to original shape", back.shape == image.shape, f"{back.shape}")
    check(f"{factor}x: labels and dtype kept",
          set(np.unique(back)) == {0, 7} and back.dtype == np.uint16)
    aligned = np.random.randint(0, 9, expected).astype(np.uint16)
    full = upscale_xy(aligned, factor, image.shape)
    check(f"{factor}x: down- and upscaling line up exactly",
          np.array_equal(downscale_xy(full, factor), aligned))
    area = (back > 0).sum() / disk.sum()
    check(f"{factor}x: mask keeps its size", 0.9 < area < 1.1, f"{area:.2f}")

print("\n" + ("ALL PASS" if not failures else f"{len(failures)} FAILURES:"), flush=True)
for f in failures:
    print("  -", f)
sys.exit(1 if failures else 0)

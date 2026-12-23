"""Make Stumpy's textures from the reference photo, with no people in them.

  uv run python tools/stumpy/textures.py PHOTO OUT_DIR

trunk_clean.png  the photo's trunk with people, eyes, cone and other parts filled in
parts.jpg        only the parts themselves; every other pixel is filled with nearby part colour
ground.jpg       leaf litter from the foreground, tiling
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import shapes as S


def mask(polys=(), lines=(), grow=0):
    im = Image.new("L", S.SIZE, 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([tuple(q) for q in p], fill=255)
    for pts, w in lines:
        d.line([tuple(q) for q in pts], fill=255, width=w, joint="curve")
    m = np.asarray(im) > 0
    return ndi.binary_dilation(m, iterations=grow) if grow else m


def box(b):
    x0, x1, y0, y1 = b
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def reflect_fill(img, good):
    """Fill everything that isn't `good` by mirroring real paint across the hole's edge."""
    a, ok = img.copy(), good.copy()
    H, W = ok.shape
    gy, gx = np.mgrid[:H, :W]
    for _ in range(6):
        ey, ex = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        my, mx = (2 * ey - gy).clip(0, H - 1), (2 * ex - gx).clip(0, W - 1)
        take = ~ok & ok[my, mx]
        a[take] = a[my, mx][take]
        ok |= take
    a[~ok] = a[ey, ex][~ok]
    # Soften the crease lines the mirroring leaves, inside the fill only.
    lines = ndi.gaussian_filter(a, (0.8, 0.8, 0))
    w = (ndi.distance_transform_edt(~good) > 1)[..., None] * 0.6
    return a * (1 - w) + lines * w


def ground_tile(img, size=2.0, n=1024, lap=0.35):
    """Sand and leaves from the empty foreground, seen from straight above at true scale.

    Covers `size` metres; opposite edges are cross-faded so it tiles."""
    full = size + lap
    m = int(round(n * full / size)); k = m - n
    x, d = np.meshgrid(-full / 2 + (np.arange(m) + .5) * full / m, 4.40 - (np.arange(m) + .5) * full / m)
    px, py = S.CX + S.F * x / d, S.CY + S.F * S.CAM_Z / d
    assert py.min() > 1110                       # below everyone's feet
    t = np.stack([ndi.map_coordinates(img[..., c], [py, px], order=1, mode="nearest") for c in range(3)], -1)
    # Even out the large-scale light and dark, then warm the sand.
    t = t - ndi.gaussian_filter(t, (90, 90, 0)) * 0.7 + t.mean((0, 1)) * 0.7
    w = np.linspace(0, 1, k)
    t[:, :k] = t[:, :k] * w[None, :, None] + t[:, n:] * (1 - w[None, :, None]); t = t[:, :n]
    t[:k] = t[:k] * w[:, None, None] + t[n:] * (1 - w[:, None, None]); t = t[:n]
    return (t * [0.80, 0.70, 0.57]).clip(0, 255).astype(np.uint8)


def main(photo, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    img = np.asarray(Image.open(photo).convert("RGB")).astype(float)
    yy = np.arange(S.SIZE[1])
    o = np.array(S.OUTLINE, float)
    L, R = np.interp(yy, o[:, 0], o[:, 1]), np.interp(yy, o[:, 0], o[:, 2])
    xs = np.arange(S.SIZE[0])[None]
    sx, sy = np.array(S.SPLINTERS, float).T
    top = np.interp(np.arange(S.SIZE[0]), sx, sy)[None]
    trunk = (xs > L[:, None] + 3) & (xs < R[:, None] - 3) & (yy[:, None] > top + 5) & (yy[:, None] < 1085)
    people = mask(S.PEOPLE, grow=2)
    cone = [(925,718),(985,680),(1008,682),(1031,705),(1034,735),(1018,756),(990,756),(925,738)]
    parts = mask(list(S.EYES.values()) + list(S.BROWS.values()) + [S.PLAQUE, S.FLOWER, S.RIBBON, S.MOUTH, S.PANEL, S.CARD, cone]
                 + [box(b) for b in S.ROCKS + [S.PINK]], [(S.BRANCH, 13), (S.BRANCH_FORK, 9)], grow=4)
    low = yy[:, None] > 1005    # soil between the roots is not trunk
    soil = low & (xs > 862) & (xs < 1030)
    work = mask([[(700, 370), (1290, 370), (1290, 1110), (700, 1110)]])
    y0, y1, x0, x1 = 360, 1112, 690, 1300
    crop = np.s_[y0:y1, x0:x1]
    good = trunk & ~people & ~parts & ~soil
    fill = reflect_fill(img[crop], good[crop])
    clean = img.copy(); clean[crop] = fill
    Image.fromarray(clean[crop].clip(0, 255).astype(np.uint8)).save(out / "trunk_clean.png")

    # Parts: keep only these pixels, then spread their colour outward.
    canopy = [(x, y) for x, y, _ in S.RIM]
    tubes = [(S.POLE, 15), (S.LEAN[:S.LEAN_SEEN + 1], 14), (S.BRANCH, 11), (S.BRANCH_FORK, 7),
             (canopy + canopy[:1], 9)]
    keep = mask(list(S.EYES.values()) + list(S.BROWS.values()) + [S.PLAQUE, S.FLOWER, S.RIBBON, S.MOUTH, S.PANEL, S.CARD]
                + S.PENNANTS + [box(b) for b in S.ROCKS + [S.PINK, S.SMALL_STUMP]], tubes)
    trunk_full = (xs > L[:, None] - 3) & (xs < R[:, None] + 3) & (yy[:, None] > top - 4)
    floats = mask([box((x - 11, x + 11, y - 12, y + 12)) for _, (x, y), _ in S.FLOATS], grow=1)
    cloth = mask([canopy, S.FLAP]) & ~trunk_full & ~floats
    keep = (keep | cloth) & ~people
    idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
    p = img[tuple(idx)]
    assert not (keep & people).any()
    Image.fromarray(ground_tile(img)).save(out / "ground.jpg", quality=90)
    Image.fromarray(p[:1160, 440:1260].astype(np.uint8)).save(out / "parts.jpg", quality=93)


if __name__ == "__main__":
    main(*sys.argv[1:])

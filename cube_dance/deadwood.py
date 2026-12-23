"""The mossy log behind the stage. Geometry in metres, built only at scene load."""

import numpy as np
from scipy.ndimage import map_coordinates

from .stage import Hill


def _surface(p, color):
    across, around = np.gradient(p, axis=(0, 1))
    normal = np.cross(across, around)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    grid = np.concatenate([p, normal, np.broadcast_to(color, p.shape)], axis=2)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    return np.stack((a, c, b, a, d, c), axis=2).reshape(-1, 9).astype("f4")


def _timber(hill, rng):
    # A long, partially buried gum, with longitudinal splits and a ragged end.
    u, angle = np.meshgrid(np.linspace(0, 1, 154), np.linspace(0, 2 * np.pi, 145), indexing="ij")

    def noise(length, bands):
        field = rng.normal(size=(length, bands))
        return map_coordinates(
            field, [u * (length - 1), angle * (bands / (2 * np.pi))], order=1, mode="grid-wrap"
        )

    warp = angle + 0.025 * noise(7, 8) + 0.014 * noise(29, 18)
    grain = noise(13, 67)
    rough = noise(94, 114)
    cracks = np.maximum(0, np.cos(38 * warp + 1.6 * grain)) ** 4
    channels = np.clip(0.48 * grain + 0.32 * rough - 0.36, 0, 1)
    erosion = 0.063 * cracks + 0.095 * channels
    rad = 0.46 + 0.034 * noise(7, 12) + 0.015 * rough - erosion
    x = 0.52 + u * 3.64 + noise(3, 62) * (0.043 * u**15 + 0.085 * (1 - u) ** 10)
    z = -4.55 + 0.20 * u + rad * np.cos(angle)
    # The upper silhouette rises more gently than the bank under the right end.
    y = hill.height(0.52 + u * 3.64, -4.55 + 0.20 * u) + 0.395 - 0.21 * u + rad * np.sin(angle)
    moss = np.clip(
        0.72 + 0.55 * np.sin(angle) + 0.48 * noise(12, 10) + 0.27 * noise(35, 32) - erosion * 6 - 0.26 * u, 0, 1
    )
    bark = np.array([0.32, 0.22, 0.155]) * np.clip(1 + 0.25 * grain + 0.28 * rough, 0.2, 1.7)[..., None]
    green = (
        np.array([0.43, 0.49, 0.146]) * np.clip(0.92 + 0.19 * rough + 0.26 * noise(26, 23), 0.4, 1.5)[..., None]
    )
    albedo = bark + (green - bark) * moss[..., None]
    albedo *= (1 - 0.86 * np.clip(erosion * 12, 0, 1))[..., None]
    xyz = np.stack([x, y, z], axis=-1)
    parts = [_surface(xyz, albedo)]
    for end in [0, -1]:
        rim = xyz[end]
        centre = rim.mean(axis=0)
        r = np.linspace(0.001, 1, 24)[:, None, None]
        cap = centre + r * (rim - centre)
        radius = r[:, :, 0]
        wear = rng.normal(size=cap.shape[:2])
        wear[:, -1] = wear[:, 0]
        cap[:, :, 0] += (1 - radius) * ((0.07 if end == 0 else -0.07) + 0.055 * radius * wear)
        color = (0.63 + 0.19 * np.sin(66 * r) + 0.12 * rng.normal(size=r.shape)) * np.array([0.32, 0.21, 0.13])
        parts.append(_surface(cap[:, ::-1] if end else cap, color))
    return np.concatenate(parts)


def _grass(hill, rng, x, z, height):
    # Narrow, arching blades under their own weight, with a dry outer skirt.
    n = 171
    theta = rng.uniform(0, 2 * np.pi, (n, 1))
    r = rng.random((n, 1))
    t = np.linspace(0, 1, 10)[None, :]
    reach = height * (0.04 + r * (0.13 + 0.39 * t**1.6) + 0.21 * t**1.9)
    y = hill.height(x, z) - 0.05 + height * (t * rng.uniform(1.25, 1.65, (n, 1)) - (0.53 + 1.06 * r) * t**3)
    stem = np.stack((x + reach * np.cos(theta), y, z + reach * np.sin(theta)), axis=-1)
    side = np.stack((-np.sin(theta), np.zeros_like(theta), np.cos(theta)), axis=-1)
    width = rng.uniform(0.004, 0.012, (n, 1)) * (1 - t**3)
    blade = (
        stem[:, :, None, :] + (side * width[..., None])[:, :, None, :] * np.array([-1, 1])[None, None, :, None]
    )
    base = np.where(r > 0.65, np.array([0.37, 0.26, 0.14]), np.array([0.32, 0.41, 0.14]))
    tint = base[:, None, None, :] * (0.36 + 0.85 * t.reshape(1, -1, 1, 1))
    normals = np.broadcast_to([0, 0.8, 0.6], blade.shape)
    g = np.concatenate([blade, normals, np.broadcast_to(tint, blade.shape)], axis=3)
    a, b, c, d = g[:, :-1, 0], g[:, :-1, 1], g[:, 1:, 1], g[:, 1:, 0]
    return np.stack((a, c, b, a, d, c), axis=2).reshape(-1, 9).astype("f4")


def deadwood(hill: Hill):
    rng = np.random.default_rng(315)
    timber = _timber(hill, rng)
    parts = []
    for x, z, h in [(1.96, -3.98, 0.93), (1.56, -3.8, 0.73), (2.01, -3.83, 0.49), (3.86, -4.02, 0.22)]:
        parts.append(_grass(hill, rng, x, z, h))
    parts.append(_litter(hill, rng))
    return np.vstack(
        [
            np.column_stack((mesh, np.full(len(mesh), bark, dtype="f4")))
            for mesh, bark in [(timber, 1), (_snag(hill, rng), 1), (np.concatenate(parts), 0)]
        ]
    )


def _snag(hill, rng):
    """Smaller weathered stump on the opposite side of the clearing."""
    t, a = np.meshgrid(np.linspace(0, 1, 35), np.linspace(0, 2 * np.pi, 74), indexing="ij")
    ridge = np.sin(13 * a + 1.6 * t) + np.cos(21 * a - 0.5 * t)
    r = 0.31 + 0.115 * (1 - t) ** 3 + 0.02 * ridge + 0.025 * np.sin(4 * a)
    x, z = -3.55 + r * np.cos(a), -3.55 + r * np.sin(a)
    y = hill.height(-3.55, -3.55) - 0.17 + t * 0.98 + (0.08 * ridge + 0.07 * np.cos(5 * a)) * t**9
    surface = np.stack((x, y, z), axis=-1)
    tint = (0.72 + 0.26 * ridge + 0.10 * rng.normal(size=t.shape))[..., None] * np.array([0.245, 0.205, 0.178])
    top = surface[-1]
    middle = top.mean(axis=0) - [0, 0.14, 0]
    cap = middle + np.linspace(1, 0.001, 8)[:, None, None] * (top - middle)
    return np.concatenate([_surface(surface, tint), _surface(cap, [0.15, 0.115, 0.09])])


def _litter(hill, rng):
    """Curled strips of dry bark and dropped leaves in the lee of the log."""
    x = rng.uniform(0.1, 4.9, (580, 1))
    z = rng.normal(-3.94, 0.42, x.shape)
    a = rng.uniform(0, 2 * np.pi, x.shape)
    across = np.stack([-np.sin(a), np.zeros_like(a), np.cos(a)], axis=2)
    length = rng.uniform(0.045, 0.235, x.shape)
    along = np.linspace(-0.5, 0.5, 5)[None, :]
    px = x + length * np.cos(a) * along
    pz = z + length * np.sin(a) * along
    py = hill.height(px, pz) + 0.013 + 0.11 * length * (along * 2) ** 2
    mid = np.stack([px, py, pz], axis=2)
    width = (
        length[:, :, None]
        * np.sin(np.pi * (along + 0.5))[:, :, None]
        * rng.uniform(0.045, 0.155, (len(x), 1, 1))
    )
    outer = mid + width * [0, 0.55, 0]
    grid = np.stack([outer - across * width, mid, outer + across * width], axis=2)
    col = rng.uniform(0.3, 0.95, (len(x), 1, 1, 1)) * [0.27, 0.165, 0.09]
    g = np.concatenate(
        (grid, np.broadcast_to([0.0, 1.0, 0.0], grid.shape), np.broadcast_to(col, grid.shape)), axis=3
    )
    a, b, c, d = g[:, :-1, :-1], g[:, :-1, 1:], g[:, 1:, 1:], g[:, 1:, :-1]
    return np.stack((a, b, c, a, c, d), axis=3).reshape(-1, 9).astype("f4")

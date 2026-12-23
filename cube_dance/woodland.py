"""Static, seeded stand-in for the gums and understory around the clearing."""

from __future__ import annotations

import math

import numpy as np

from .stage import Stage


def foliage_mask() -> bytes:
    """Cutout of a spray of fine, hanging leaves, shared by all the branches."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(53)
    image = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(image)
    for _ in range(72):
        x, y = rng.normal(0, 0.42, 2)
        if x * x + y * y > 0.76:
            continue
        x, y = 256 + x * 225, 268 + y * 212
        draw.line((256, 230, x, y), 255, width=2)
        for _ in range(18):
            a, b = rng.normal([x, y], [18, 12])
            dx, dy = rng.uniform(-22, 22), rng.uniform(13, 46)
            width = rng.uniform(1.7, 4.5)
            draw.polygon(
                [
                    (a, b),
                    (a + dx * 0.5 - width, b - dy * 0.35),
                    (a + dx, b - dy),
                    (a + dx * 0.5 + width, b - dy * 0.45),
                ],
                255,
            )
    return image.tobytes()


def _limbs(segments):
    """Tapered segments. The ends flare into the soil and overlap at forks."""
    data = np.asarray(segments)
    start, end, radii = data[:, :3], data[:, 3:6], data[:, 6:8]
    axis = end - start
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    side = np.cross(axis, [0, 0, 1])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    front = np.cross(axis, side)
    angle = np.linspace(0, math.tau, 8)[None, :, None]
    normals = np.cos(angle) * side[:, None] + np.sin(angle) * front[:, None]
    rings = []
    for k, center in enumerate((start, end)):
        # Extend both ends slightly so daylight cannot show through a bend.
        ring = center + (2 * k - 1) * 0.42 * radii[:, k : k + 1] * axis
        pos = ring[:, None] + normals * radii[:, k, None, None]
        rings.append(np.concatenate((pos, normals, np.broadcast_to(data[:, None, 8:], pos.shape)), axis=2))
    a, b = rings
    return (
        np.stack((a[:, :-1], a[:, 1:], b[:, 1:], a[:, :-1], b[:, 1:], b[:, :-1]), axis=2)
        .reshape(-1, 9)
        .astype("f4")
    )


def _leaves(clusters, rng):
    # Two intersecting sprays per cluster, with independent tilt and size.
    data = np.repeat(clusters, 2, axis=0)
    n = len(data)
    angle = np.repeat(rng.uniform(0, math.pi, n // 2), 2) + (np.arange(n) % 2) * math.pi / 2
    u = np.stack((np.cos(angle), rng.uniform(-0.4, 0.4, n), np.sin(angle)), axis=1)
    v = np.stack((rng.uniform(-0.5, 0.5, n), rng.uniform(0.5, 1, n), rng.uniform(-0.5, 0.5, n)), axis=1)
    quad = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]])
    pos = data[:, None, :3] + data[:, None, 3:4] * (u[:, None] * quad[:, 0:1] + v[:, None] * quad[:, 1:])
    uv = np.broadcast_to((quad + 1) / 2, (n, 6, 2))
    shade = np.broadcast_to(data[:, None, 4:], (n, 6, 1))
    return np.concatenate((pos, uv, shade), axis=2).reshape(-1, 6).astype("f4")


def build_woodland(stage: Stage, seed: int = 73) -> tuple[np.ndarray, np.ndarray]:
    """Build once in world metres. Leave the rig, crowd and Stumpy in the clearing."""
    rng = np.random.default_rng(seed)
    hill = stage.hill
    segments, sprays = [], []

    def in_clearing(x, z, margin):
        if max(abs(x), abs(z)) > hill.extent - 1 or math.hypot(x, z - 6) < 12.6 + margin:
            return True
        if stage.stump:
            sx, sz = stage.stump["position"]
            return math.hypot(x - sx, z - sz) < 4 + margin
        return False

    # Offset the clearing downhill so the nearest trunks start behind the rig.
    def gum(x, z, trunk_radius=None):
        foot = np.array([x, hill.height(x, z), z])
        height = rng.uniform(11, 25)
        width = trunk_radius or rng.uniform(0.09, 0.28)
        tint = rng.uniform(0.45, 1.3) * np.array([0.19, 0.21, 0.23])
        lean = rng.normal(0, 0.055, 3)
        if trunk_radius:
            lean *= 0.27
        lean[1] = 1
        root = foot - [0, 0.25, 0]
        radius = width * 1.55
        for y, scale in ((0.05, 1), (0.25, 0.85), (0.48, 0.69), (0.7, 0.5), (0.86, 0.34), (1, 0.08)):
            tip = foot + lean * (height * y) + rng.normal(0, y * 0.5, 3)
            segments.append((*root, *tip, radius, width * scale, *tint))
            if y >= 0.25:
                a = rng.uniform(0, math.tau)
                d = np.array([math.cos(a), rng.uniform(0.35, 1.65), math.sin(a)])
                elbow = tip + d * rng.uniform(0.6, 1.6)
                end = elbow + (d + rng.normal(0, 0.44, 3)) * rng.uniform(0.7, 1.6)
                segments.append((*tip, *elbow, width * 0.42, width * 0.23, *tint))
                segments.append((*elbow, *end, width * 0.23, 0.02, *tint))
                if y > 0.25 or rng.random() < 0.35:
                    for _ in range(4):
                        center = end + rng.normal(0, [0.58, 0.36, 0.58])
                        sprays.append((*center, rng.uniform(0.95, 2.3), rng.uniform(0.4, 1)))
            root, radius = tip, width * scale

    for x, z in rng.uniform(-33, 33, (420, 2)):
        if not in_clearing(x, z, 1.4):
            gum(x, z)

    # Tall, closely spaced trunks behind the left edge of the rig in the
    # audience view. The locations are visual estimates from the album.
    for x, z, r in [
        (-2.33, -6.5, 0.16),
        (-1.45, -6.1, 0.14),
        (-1.15, -6.9, 0.105),
        (4.62, -5.25, 0.14),
        (5.79, -5.4, 0.2),
        (6.03, -5.75, 0.11),
    ]:
        gum(x, z, r)

    for x, z in rng.uniform(-23, 23, (850, 2)):
        if in_clearing(x, z, 0):
            continue
        size = rng.uniform(0.35, 1.32)
        for _ in range(3):
            dx, dz = rng.normal(0, 0.6, 2)
            y = hill.height(x + dx, z + dz) + size * rng.uniform(0.03, 0.85)
            sprays.append((x + dx, y, z + dz, size, rng.uniform(0.5, 1.3)))
    if not segments:
        return np.empty((0, 9), "f4"), np.empty((0, 6), "f4")
    return _limbs(segments), _leaves(sprays, rng)

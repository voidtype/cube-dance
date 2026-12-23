"""Stumpy's practical lights. Meshes in scene metres, independent of fixture outputs."""

import itertools
import math

import numpy as np

from .stump import stump_frame
from .truss import cylinder

UP = np.array([0.0, 1.0, 0.0])
BLACK = (0.08, 0.07, 0.11)
METAL = (0.25, 0.23, 0.33)


def _ring(axis, sides):
    radial = np.cross(axis, UP if abs(axis[1]) < 0.95 else [1, 0, 0])
    radial /= np.linalg.norm(radial)
    theta = np.arange(sides)[:, None] * (math.tau / sides)
    return np.cos(theta) * radial + np.sin(theta) * np.cross(axis, radial)


def _strip(a, b):
    return np.stack(
        [a, np.roll(a, 1, axis=0), b, b, np.roll(a, 1, axis=0), np.roll(b, 1, axis=0)], axis=1
    ).reshape(-1, 3)


def lights(stage):
    """Opaque position/normal/RGB, then additive position/RGB/throw fraction."""
    if not stage.stump:
        return np.empty((0, 9), "f4"), np.empty((0, 7), "f4")
    origin, rotation, scale = stump_frame(stage)
    solid, mist = [], []

    def put(p, n, c):
        solid.append(np.column_stack([p, np.broadcast_to(n, p.shape), np.broadcast_to(c, p.shape)]))

    def wire(a, b, r=0.006, c=BLACK):
        put(*cylinder(a, b, r, 8), c)

    def disc(p, axis, r, c):
        rim = p + r * _ring(axis, 20)
        put(
            np.stack([rim, np.roll(rim, -1, axis=0), np.broadcast_to(p, rim.shape)], axis=1).reshape(-1, 3),
            axis,
            c,
        )

    def ground(x, z):
        delta = rotation @ [x * scale, 0, z * scale]
        return (stage.hill.height(origin[0] + delta[0], origin[2] + delta[2]) - origin[1]) / scale

    def bulb(p, colour):
        wire(p + 0.045 * UP, p + 0.017 * UP, 0.016, METAL)
        ring = _ring(UP, 10)
        for a, b in itertools.pairwise(np.linspace(-1.57, 1.57, 7)):
            n = _strip(ring * np.cos(a) + UP * np.sin(a), ring * np.cos(b) + UP * np.sin(b))
            put(p + 0.031 * n, n, np.asarray(colour) * 1.16)

    # A swag under each lip of the canopy, threaded between the hanging floats.
    anchors = np.array(
        [
            [-1.0, 2.33, 0.22],
            [-0.63, 2.39, 0.65],
            [0.03, 2.43, 0.94],
            [0.63, 2.38, 0.61],
            [0.79, 2.33, 0.19],
            [0.70, 2.26, -0.45],
            [-0.05, 2.35, -0.96],
            [-0.88, 2.25, -0.72],
            [-1.0, 2.33, 0.22],
        ]
    )
    for i, (a, b) in enumerate(itertools.pairwise(anchors)):
        t = np.linspace(0, 1, 13)[:, None]
        run = a * (1 - t) + b * t - UP * (0.13 * 4 * t * (1 - t))
        for u, v in itertools.pairwise(run):
            wire(u, v)
        for j in (3, 9):
            bulb(run[j] - 0.044 * UP, (1.68, 0.87, 0.38) if (i + j) % 3 else (0.58, 0.26, 1.85))

    # Lead down the left edge instead of crossing the artwork.
    cable = [
        anchors[0],
        [-0.64, 2.05, 0.24],
        [-0.55, 1.72, 0.21],
        [-0.58, 1.23, 0.19],
        [-0.66, 0.79, 0.16],
        [-0.83, 0.43, 0.17],
        [-1.08, ground(-1.08, 0.24) + 0.04, 0.24],
    ]
    for a, b in itertools.pairwise(cable):
        wire(a, b, 0.009)
    for a, b in itertools.pairwise(cable[1:-1]):
        bulb((np.array(a) + b) * 0.5 + [-0.02, -0.028, 0.01], (1.68, 0.22, 1.17))

    def fixture(base, axis, colour, size, reach):
        # Folded metal yoke, pivot screws, cooling ribs and a seven-lens face.
        side = np.cross(axis, UP)
        side /= np.linalg.norm(side)
        centre = base + UP * 0.19 * size
        lens = centre + 0.102 * size * axis
        for sign in (-1, 1):
            foot = base + sign * side * 0.135 * size
            wire(foot, foot + 0.19 * size * UP, 0.012 * size, METAL)
            wire(centre + sign * 0.11 * size * side, centre + sign * 0.155 * size * side, 0.021 * size, METAL)
        wire(base - 0.15 * size * side, base + 0.15 * size * side, 0.015 * size, METAL)
        wire(centre - 0.1 * size * axis, lens, 0.114 * size, BLACK)
        disc(centre - 0.1 * size * axis, -axis, 0.114 * size, BLACK)
        for t in (-0.09, -0.062, -0.034, 0.08):
            wire(centre + axis * t * size, centre + axis * (t + 0.011) * size, 0.119 * size, METAL)
        disc(lens, axis, 0.114 * size, colour * 0.29)
        for v in np.vstack([np.zeros(3), _ring(axis, 6)]):
            disc(lens + 0.002 * axis + 0.068 * size * v, axis, 0.028 * size, 1.8 * colour + 0.4)
        tail = centre - 0.102 * size * axis
        drop = tail - UP * (tail[1] - ground(tail[0], tail[2]) - 0.016)
        wire(tail, drop, 0.008)
        # Route the feed around the roots. The cable conforms to the bank.
        last = drop
        for end in ([1.14 * np.sign(base[0]), -0.98], [-1.07, -1.14], [-1.08, 0.24]):
            for x, z in np.linspace(last[[0, 2]], end, 8)[1:]:
                nxt = np.array([x, ground(x, z) + 0.015, z])
                wire(last, nxt, 0.008)
                last = nxt
        # Nested additive shells approximate scattering in the existing haze.
        # Each layer is depth-tested against intervening foliage and structures.
        ring = _ring(axis, 20)
        for f in np.linspace(0.12, 1, 10):
            start = lens + ring * (0.103 * size * f)
            end = lens + axis * reach + ring * ((0.103 * size + reach * 0.102) * f)
            p = _strip(start, end)
            t = ((p - lens) @ axis) / reach
            rgb = colour * (1 - f * f) ** 2 * 0.054
            mist.append(np.column_stack([p, np.broadcast_to(rgb, p.shape), t]))

    spread, angle = np.deg2rad([stage.stump.get("par_spread", 34), stage.stump.get("par_elevation", 27)])
    for sign in (-1, 1):
        x, z = 1.42 * sign, -1.16
        axis = np.array([sign * np.sin(spread) * np.cos(angle), np.sin(angle), -np.cos(spread) * np.cos(angle)])
        fixture(
            np.array([x, ground(x, z) + 0.025, z]),
            axis,
            np.array([0.24, 0.52, 1.0] if sign < 0 else [0.75, 0.28, 1.0]),
            1.0,
            19.0,
        )
        x, z = 0.91 * sign, 1.03
        axis = np.array([-0.39 * sign, 1.0, -0.52])
        fixture(
            np.array([x, ground(x, z) + 0.025, z]),
            axis / np.linalg.norm(axis),
            np.array([0.39, 0.07, 1.0]),
            0.72,
            2.45,
        )

    solids, beams = np.vstack(solid), np.vstack(mist)
    for mesh in (solids, beams):
        mesh[:, :3] = mesh[:, :3] @ rotation.T * scale + origin
    solids[:, 3:6] = solids[:, 3:6] @ rotation.T
    return solids.astype("f4"), beams.astype("f4")

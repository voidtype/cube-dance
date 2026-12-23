"""The clad panels as a mesh that takes on the colour of its own LEDs.

Each panel is a small grid; every vertex blends its nearest LEDs, a cheap stand-in
for light spilling through the fabric. Needs a model with ``panels``
(:class:`cube_dance.hardware.model.HardwareCubeModel`).
"""

from __future__ import annotations

import numpy as np

BASE = np.array([0.075, 0.08, 0.09], np.float32)  # unlit fabric
SPILL = 0.75
NEAR = 10


class PanelMesh:
    def __init__(self, model) -> None:
        pos, idx, wt, tri = [], [], [], []
        for p in model.panels:
            nu, nv = (20, 4) if p["kind"] == "long" else (6, 6)
            a, b = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1), indexing="ij")
            # 4 mm behind the LEDs, so they always sit in front.
            verts = (p["center"] - 0.004 * p["normal"]
                     + a.reshape(-1, 1) * p["u"] + b.reshape(-1, 1) * p["v"])
            leds = np.concatenate([np.arange(s, s + k) for s, k in p["spans"]])
            d = np.linalg.norm(verts[:, None] - model.positions[leds][None], axis=2)
            near = np.argsort(d, axis=1)[:, :NEAR]
            idx.append(leds[near])
            wt.append(SPILL / NEAR * np.exp(-np.take_along_axis(d, near, 1) ** 2 / 0.018))
            grid = np.arange(verts.shape[0]).reshape(nu + 1, nv + 1) + sum(len(x) for x in pos)
            q = [grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]]
            tri += [np.stack([q[0], q[1], q[2]], -1).reshape(-1), np.stack([q[0], q[2], q[3]], -1).reshape(-1)]
            pos.append(verts)
        self.positions = np.concatenate(pos).astype(np.float32)
        self.triangles = np.concatenate(tri).astype(np.int32)
        self._idx = np.concatenate(idx)
        self._wt = np.concatenate(wt).astype(np.float32)

    def colors(self, led: np.ndarray) -> np.ndarray:
        return (BASE + np.einsum("vk,vkc->vc", self._wt, led[self._idx])).astype(np.float32)

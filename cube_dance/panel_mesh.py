"""The clad panels: canvas boxes with LED strips glowing through the cloth.

Only the geometry and strip layout live here. The look (dots, halos, cloth) is worked
out per pixel in the panel shader in ``render/scene.py``, which reads LED colours
straight from the colour texture. Needs a model with ``panels``
(:class:`cube_dance.hardware.model.HardwareCubeModel`).
"""

from __future__ import annotations

import numpy as np

DEPTH = 0.028        # frame thickness, estimated from the workshop photos
MAX_STRIPS = 6       # a corner face: four sides and two diagonals
DIAGONAL_LEDS = 25

# (corner a, b along u and v; is it the back?) and which face of the box it is.
_QUAD = np.array([(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)], np.float64)


class PanelMesh:
    """``vertices``: (n, 10) float32 = position, normal, local metres (x, y), panel, side.

    ``side`` is 1 for the front, 0 for the folded edges, -1 for the back.
    ``strips``: (panels, 2 * MAX_STRIPS, 4) float32. For each strip: first LED's local
    x, y and last LED's x, y; then first LED index, count, blur, 0. Unused: count 0.
    """

    def __init__(self, model) -> None:
        verts = []
        self.strips = np.zeros((len(model.panels), 2 * MAX_STRIPS, 4), np.float32)
        half = []
        for i, p in enumerate(model.panels):
            hu, hv = np.linalg.norm(p["u"]), np.linalg.norm(p["v"])
            eu, ev, n = p["u"] / hu, p["v"] / hv, np.asarray(p["normal"], float)
            half.append((hu, hv))

            def quad(center, a, b, normal, local, side):
                pos = center + _QUAD[:, :1] * a + _QUAD[:, 1:] * b
                verts.append(np.hstack([pos, np.tile(normal, (6, 1)), local, np.full((6, 1), i), np.full((6, 1), side)]))

            c, back = np.asarray(p["center"], float), -DEPTH * n
            face = _QUAD * [hu, hv]
            quad(c, p["u"], p["v"], n, face, 1)
            quad(c + back, p["u"], p["v"], -n, face, -1)
            for sgn in (-1, 1):
                quad(c + sgn * p["u"] + back / 2, back / 2, p["v"], sgn * eu, np.c_[np.full(6, sgn * hu), _QUAD[:, 1] * hv], 0)
                quad(c + sgn * p["v"] + back / 2, p["u"], back / 2, sgn * ev, np.c_[_QUAD[:, 0] * hu, np.full(6, sgn * hv)], 0)

            if len(p["spans"]) > MAX_STRIPS:
                raise ValueError(f"panel {i} has {len(p['spans'])} strips; the shader draws {MAX_STRIPS}")
            diagonals = 0
            for k, (start, count) in enumerate(p["spans"]):
                ends = model.positions[[start, start + count - 1]] - c
                # On the real panel one diagonal lies further behind the cloth and looks softer.
                blur = 0.0
                if p["kind"] == "corner" and count == DIAGONAL_LEDS:
                    blur, diagonals = float(diagonals > 0), diagonals + 1
                self.strips[i, 2 * k] = (*(ends[0] @ np.c_[eu, ev]), *(ends[1] @ np.c_[eu, ev]))
                self.strips[i, 2 * k + 1] = (start, count, blur, 0)
        self.vertices = np.concatenate(verts).astype(np.float32)
        self.half = np.array(half, np.float32)
        self._spans = [np.concatenate([np.arange(s, s + k) for s, k in p["spans"]]) for p in model.panels]
        self._starts = np.r_[0, np.cumsum([len(s) for s in self._spans])[:-1]]
        self._order = np.concatenate(self._spans)
        self._counts = np.array([len(s) for s in self._spans], np.float32)[:, None]

    def average(self, led: np.ndarray) -> np.ndarray:
        """Mean LED colour of each panel: the light bouncing around inside it."""
        return (np.add.reduceat(led[self._order], self._starts, axis=0) / self._counts).astype(np.float32)

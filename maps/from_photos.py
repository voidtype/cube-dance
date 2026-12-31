"""Writes maps/strip_map.json: where each strip really is, read from photos of the colour codes (show_codes.py).

All sides are as the crowd sees them: x right, y up, z towards the crowd. The DJ faces the crowd.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cube_dance.hardware.model import build_hardware_model  # noqa: E402
from cube_dance.hardware.strip_map import StripMap  # noqa: E402

UP = np.array([0., 1, 0])
SIDE = {"FRONT": np.array([0., 0, 1]), "BACK": np.array([0., 0, -1]), "RIGHT": np.array([1., 0, 0]), "LEFT": np.array([-1., 0, 0])}
right_of = lambda n: np.cross(UP, n)  # to the right for someone looking at that side
TOP = ["HorizTop", "HTop-Inside-top", "HTop-Inside-bot", "HTop-Bottom-inside", "HTop-Bottom-outside", "HTop-Outside-bot", "HTop-Outside-top", "HTop-Top-outside"]
BOT = ["HorizBot", "HBot-Outside-bottom", "HBot-Outside-top", "HBot-Inside-outside"]
COL = ["Column", "C-Inside-right-left", "C-Inside-right-right", "C-Outside-left-left", "C-Outside-left-right", "C-Outside-right-left", "C-Outside-right-right", "C-Inside-left-left"]
SHORT = lambda g: [("Top" if g == "CTop" else g[1:])] + [f"{g}-{k}" for k in ("top", "diag-left", "bot", "left", "diag-right")]


def lines():
    """(strip, where it starts, where it ends)"""
    for k, side in ((2, "BACK"), (4, "RIGHT"), (6, "FRONT"), (8, "LEFT")):
        n = SIDE[side]; r = right_of(n) * .93
        slots = [(1.33, 1.28), (1.33, 1.02), (1.28, .97), (1.02, .97), (.97, 1.02), (.97, 1.28), (1.02, 1.33), (1.28, 1.33)]
        for i, ((out, y), at) in enumerate(zip(slots, (1, 0, 7, 6, 5, 4, 3, 2) if k == 8 else (5, 4, 3, 2, 1, 0, 7, 6))):
            c, d = n * out + UP * y, r if i % 2 == 0 else -r
            yield f"{TOP[at]}-{k}", c - d, c + d
    for k, side in ((1, "BACK"), (3, "RIGHT"), (5, "FRONT"), (7, "LEFT")):
        n = SIDE[side]; r = right_of(n) * .93
        for i, (out, y) in enumerate([(1.33, -1.28), (1.33, -1.02), (1.28, -.97), (1.02, -.97)]):
            c, d = n * out + UP * y, r if i % 2 else -r
            yield f"{BOT[i]}-{k}", c - d, c + d
    for k, sx, sz, faces in ((1, -1, -1, dict(LEFT=4, BACK=6, FRONT=2, RIGHT=0)), (3, 1, -1, dict(FRONT=0, RIGHT=6, BACK=4, LEFT=2)),
                             (5, 1, 1, dict(RIGHT=4, BACK=2, FRONT=6, LEFT=0)), (7, -1, 1, dict(FRONT=4, LEFT=6, BACK=0, RIGHT=2))):
        for side, first in faces.items():
            n = SIDE[side]; r = right_of(n); corner = np.array([sx, 0, sz], float)
            deep = n * (1.33 if n @ corner > 0 else -.97)
            across = sorted((1.02 * (r @ corner), 1.28 * (r @ corner)))
            for i, a in enumerate(across):  # left one runs up, right one runs down
                c = deep + r * a; d = UP * (.93 if i == 0 else -.93)
                yield f"{COL[first + i]}-{k}", c - d, c + d
    # Corner boxes: start and end of the six strips on a face, as (across, up). turn: quarter turns anticlockwise.
    six = [((-1, 1), (1, 1)), ((1, 1), (-1, -1)), ((-1, -1), (1, -1)), ((-1, -1), (-1, 1)), ((-1, 1), (1, -1)), ((1, -1), (1, 1))]
    boxes = [("CLeft", 1, "BACK", -1, -1, 0), ("CRight", 1, "LEFT", -1, -1, 0), ("CLeft", 3, "RIGHT", -1, -1, 0), ("CRight", 3, "BACK", -1, -1, 0),
             ("CLeft", 5, "FRONT", -1, -1, 0), ("CRight", 5, "RIGHT", -1, -1, 0), ("CLeft", 7, "LEFT", -1, -1, 0), ("CRight", 7, "FRONT", -1, -1, 0),
             ("CRight", 2, "LEFT", 1, 0, 0), ("CLeft", 4, "RIGHT", 1, 0, 0), ("CLeft", 8, "FRONT", 1, 0, 1), ("CRight", 6, "FRONT", 1, 0, 3)]
    where = {1: (-1, -1), 3: (1, -1), 5: (1, 1), 7: (-1, 1), 2: (-1, -1), 4: (1, -1), 6: (1, 1), 8: (-1, 1)}  # each box's real corner (x, z)
    for g, k, side, _, _, turn in boxes:
        n = SIDE[side]; r = right_of(n); y = -1.175 if k % 2 else 1.175
        c = np.array([where[k][0] * 1.175, y, where[k][1] * 1.175]); c = c - n * (n @ c) + n * 1.35
        for name, (a, b) in zip(SHORT(g), six):
            for _ in range(turn):
                a, b = (-a[1], a[0]), (-b[1], b[0])
            yield f"{name}-{k}", c + .15 * (r * a[0] + UP * a[1]), c + .15 * (r * b[0] + UP * b[1])


GUESS = {"CTop-2": "CTop-8", "CTop-4": "CTop-6", "CTop-6": "CTop-4", "CTop-8": "CTop-2",  # box tops, not in the photos
         "CLeft-6": "CRight-6", "CRight-8": "CLeft-8"}  # front top boxes' outer sides, behind the trusses: the model has no such place


def build(config=HERE / "all-corners.toml"):
    m = build_hardware_model(config_path=str(config))
    out = StripMap(m.fixture_slices)
    out.path = HERE / "strip_map.json"
    ends = {s: (m.positions[a], m.positions[a + n - 1]) for s, (a, n) in m.fixture_slices.items()}
    worst = 0
    for strip, p, q in lines():
        d = {(s, f): max(np.linalg.norm(p - e[f]), np.linalg.norm(q - e[1 - f])) for s, e in ends.items() if out.fits(strip, s) for f in (0, 1)}
        (place, flip), off = min(d.items(), key=lambda t: t[1])
        out.put(strip, place, bool(flip)); worst = max(worst, off)
    seen = set(out.places)
    for a, b in GUESS.items():
        (g, k), (h, j) = a.split("-"), b.split("-")
        for s, t in zip(SHORT(g), SHORT(h)):
            out.put(f"{s}-{k}", f"{t}-{j}")
    return m, out, seen, worst


if __name__ == "__main__":
    m, sm, seen, worst = build()
    assert sorted(sm.order()) == list(range(len(m.positions))), "every light must be used exactly once"
    sm.save()
    print(len(seen), "strips placed from the photos,", len(sm.places) - len(seen), "guessed; furthest from its place:", round(worst, 3), "m")

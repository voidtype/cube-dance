"""The shadow wall at the science museum: jump, flash, and your shadow stays behind on the glowing wall.

The front of the cube is coated in sleepy mint phosphor. Each kick sends a warm figure leaping, each snare fires
a flash at one side of the wall, and whoever was in the air is left there as a hard dark cut-out while the green
sinks around it. In the quiet parts somebody writes on the wall with a torch, one stroke for each note. At the
drop the flash goes off from every side at once, three shadows peel off the wall and finish their jumps, and the
next time round they do it as somersaults.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Captured In Time", "artist": "BCee", "bpm": 174, "seconds": 308}
SWATCHES = {"mint": "#38f59a", "deep": "#067a55", "flash": "#d8fff0", "peach": "#ff8a4a", "lilac": "#a86bff"}
POSES, GRID, REACH = 10, 176, 2.3


def _limb(px, py, a, b, r):
    """Metres to a rounded limb from a to b."""
    ax, ay = a
    bx, by = b[0] - ax, b[1] - ay
    t = np.clip(((px - ax) * bx + (py - ay) * by) / (bx * bx + by * by + 1e-6), 0, 1)
    return np.hypot(px - ax - t * bx, py - ay - t * by) - r


def _figure(rng, px, py):
    """Someone caught in mid-jump, big enough to touch the frame with hands and feet."""
    lean = rng.uniform(-0.25, 0.25)
    neck, hips = (lean, 0.42), (0.0, -0.25)
    d = np.minimum(_limb(px, py, neck, hips, 0.24), np.hypot(px - 1.5 * lean, py - 0.80) - 0.25)
    for side in (-1, 1):
        for root, length, low, high in ((neck, 0.78, -0.1, 1.25), (hips, 0.80, -1.45, -0.35)):
            a = rng.uniform(low, high)
            b = a + rng.uniform(-0.7, 0.7)
            mid = (root[0] + side * length * np.cos(a), root[1] + length * np.sin(a))
            end = (mid[0] + side * length * np.cos(b), mid[1] + length * np.sin(b))
            d = np.minimum(d, np.minimum(_limb(px, py, root, mid, 0.17), _limb(px, py, mid, end, 0.15)))
    return d


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    line = np.linspace(-REACH, REACH, GRID)
    px, py = np.meshgrid(line, line, indexing="ij")
    figures = np.stack([_figure(cube.rng, px, py) for _ in range(POSES)]).astype(np.float32)
    front = z > 0.75
    # distance along the front frame, clockwise from the bottom left, 0 to 4
    lap = np.where(np.abs(x) > np.abs(y), np.where(x < 0, 0.5 + y / 2.6, 2.5 - y / 2.6), np.where(y > 0, 1.5 + x / 2.6, 3.5 - x / 2.6))
    walls = np.stack([x < -0.1, x > 0.1, y > 0.1, y < -0.1, x + y > 0.3, x - y > 0.3]).astype(np.float32)
    return {"hero": Hero("lead", 330, 1000), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "figures": figures, "near": np.where(z > 0.95, 1.0, 0.09).astype(np.float32),
            "round": np.where(z > 0.95, 1.0, 0.55).astype(np.float32),
            "front": front.astype(np.float32), "lap": (lap % 4).astype(np.float32), "walls": walls,
            "glow": np.zeros(cube.n, np.float32), "sleep": np.zeros(cube.n, np.float32), "blink": 9.0, "lit": np.zeros(cube.n, np.float32),
            "wall": 0, "torch": 1.2, "torch_to": 1.2, "way": 1, "crowd": 1.0,
            "pose": np.array([0, 1, 2]), "spot": np.array([-0.55, 0.65, 0.0]), "from": np.array([-0.55, 0.65, 0.0]),
            "air": np.array([9.0, 9.0, 9.0]), "leap": 0}


def body(st, k, spin):
    """Metres from every light to jumper k, wherever they are in their leap."""
    t = min(st["air"][k] / 2.0, 1.0)
    cx = st["from"][k] + (st["spot"][k] - st["from"][k]) * t
    cy = -0.55 + 2.6 * t * (1 - t) * 1.25
    dx, dy = st["x"] - cx, st["y"] - cy
    if spin:
        a = 2 * np.pi * t * (1 if k % 2 else -1)
        c, s = np.cos(a), np.sin(a)
        dx, dy = dx * c + dy * s, dy * c - dx * s
    scale = (GRID - 1) / (2 * REACH)
    i = np.clip((dx + REACH) * scale, 0, GRID - 1).astype(np.intp)
    j = np.clip((dy + REACH) * scale, 0, GRID - 1).astype(np.intp)
    return st["figures"][st["pose"][k]][i, j]


def render(f, rgb):
    st, c, hero = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = st["sleep"][:] = st["lit"][:] = 0
        st["air"][:] = 9.0
        st["blink"], st["crowd"] = 9.0, 1.0
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    brace = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0  # the wall falls asleep before a drop
    want = 3.0 if storm > 0.5 else 2.0 if s.drive > 0.7 and not brace else 1.0
    st["crowd"] = want
    spin = storm > 0.5 and (s.drops + s.scene) % 2 == 0
    st["air"] += beats
    st["blink"] += beats

    # --- a kick: somebody jumps -------------------------------------------------------------------------
    if (ear.kick or s.drop) and s.drive > 0.35:
        n = 3 if s.drop else 1
        for _ in range(n):
            k = st["leap"] % int(want)
            st["leap"] += 1
            if st["air"][k] > 1.2 or s.drop:
                st["air"][k] = 0.0
                st["pose"][k] = (st["pose"][k] + 3) % POSES
                st["from"][k] = st["spot"][k]
                st["spot"][k] = (-0.95, 0.15, 0.9, -0.35, 0.6)[(st["leap"] * 2 + k) % 5]
    bodies = [body(st, k, spin) for k in range(int(want)) if st["air"][k] < 2.0]
    if bodies:
        d = np.min(bodies, axis=0)
    # --- a snare: the flash, and the shadow stays --------------------------------------------------------
    fire = s.drop or ear.snap and (s.drive > 0.35 or st["blink"] > 3.5)
    if fire:
        st["wall"] = (st["wall"] + (1 if s.scene % 2 else 3 if st["wall"] % 2 else 1)) % 6
        wall = np.ones_like(st["x"]) if s.drop else st["walls"][st["wall"]].copy()
        # with nobody in the air, the flash finds the last one who was
        shade = (d if bodies else body(st, 0, False)) < 0.0
        wall *= st["round"] if s.drop else st["near"]
        lit = np.where(shade, 0.0, wall)
        st["glow"] = np.where(shade & (wall > 0), 0.0, np.maximum(st["glow"], lit * (1.0 if s.drive > 0.35 else 0.6))).astype(np.float32)
        st["sleep"] = np.where(lit > 0.9, 1.0, 0.0).astype(np.float32)
        st["lit"], st["blink"] = lit.astype(np.float32), 0.0
    st["glow"] *= np.exp(-beats / (1.9 - 1.1 * brace))
    # --- the torch: one stroke for each note, brightest when nobody is jumping --------------------------
    calm = 1 - s.drive
    if hero.note:
        st["torch"] = st["torch_to"]
        st["way"] = 1 if hero.pitch > 0.5 else -1
        st["torch_to"] += st["way"] * (0.35 + 0.5 * abs(hero.pitch - 0.5))
    was = st["torch"]
    st["torch"] += (st["torch_to"] - st["torch"]) * (1 - np.exp(-beats / 0.22))
    a, b = sorted((was, st["torch"]))
    mid, half = (a + b) / 2, (b - a) / 2 + 0.085
    gap = np.abs((st["lap"] - mid + 2) % 4 - 2)
    pen = (gap < half) * st["front"] * hero.shine
    st["glow"] = np.maximum(st["glow"], pen * (0.45 + 0.55 * calm)).astype(np.float32)

    # --- paint -------------------------------------------------------------------------------------------
    glow = st["glow"] * (st["glow"] > 0.22)  # it goes out with a hard edge, not a long fade
    rgb += np.outer(glow * (0.55 + 0.45 * storm) * alive, c["mint"])
    doze = st["sleep"] * (0.20 + 0.16 * ear.voice) * alive * (1 - brace) * (glow < 0.35)
    rgb += np.outer(doze, c["deep"])
    pop = np.exp(-st["blink"] / 0.22)
    if pop > 0.02:
        rgb += np.outer(st["lit"] * pop * (0.35 + 0.35 * storm) * alive, c["flash"])
    if bodies:
        # the jumpers themselves, warm and solid in front of the wall, with a bright outline
        where = st["near"] + (st["round"] - st["near"]) * 0.6 * storm
        skin = np.clip(0.5 - d / 0.03, 0, 1) * where
        line = np.clip(1 - np.abs(d + 0.05) / 0.05, 0, 1) * where
        rgb *= (1 - skin)[:, None]
        tone = c["lilac"] if spin else c["peach"]
        rgb += np.outer(skin * (0.55 + 0.45 * ear.rumble) * alive * (1 - 0.6 * brace), tone)
        rgb += np.outer(line * 0.35 * alive * (1 - brace), c["flash"])
    rgb *= s.light
    rgb += np.outer(pen * s.hero_light * (0.35 + 0.65 * calm) * alive, c["flash"])
    np.clip(rgb, 0, 1, out=rgb)

"""A rubber stamp the size of a wall. A thin white outline draws itself neatly round one face of the
cube, like a form being filled in. Then a black face slides down over it, and where it lands it leaves a
harsh red bar right through. The bars are the bass: they swell and bleed as it growls. Old ones dry out.

Intro: one form at a time, slowly. Breakdown: forms nobody stamps, drawn by a tired pen.
Drop: the stamp jams. It stutters over the same corner, bar on top of crooked bar, until a black
stroke goes through the pile and strikes out even the red. Then, eight bars each: stamping round the
walls, one long bar through all four posts at once, the jam again wandering from corner to corner, and
the ink gone wrong, red forms with black struck through. The second drop jams two corners and starts
from the wrong ink.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "CANCELLED", "artist": "Buunshin", "bpm": 172, "seconds": 245}
SWATCHES = {"paper": "#e8f0ff", "ink": "#ff0808", "dry": "#8a0010"}
KNOBS = {"ink": Knob(1.0, 0.3, 1.4), "paper": Knob(1.0, 0, 1.4), "bleed": Knob(1.0, 0, 2.0)}
PADS = {"stamp": Pad("fire", "ink"), "jam": Pad("hold", "ink")}
WALLS = ((2, 1), (0, 1), (1, 1), (2, -1), (0, -1), (1, 1))  # axis and side, in the order they're stamped
TILTS = (0.42, -0.30, 0.79, -0.52, 0.25, -0.79)             # how crooked each one lands
CORNERS = (5, 7, 3, 1, 6, 4)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    walls = []
    for axis, side in WALLS:
        u, v = {0: (2, 1), 1: (0, 2), 2: (0, 1)}[axis]
        depth = p[:, axis] * side
        rim = np.maximum(np.abs(p[:, u]), np.abs(p[:, v]))
        walls.append({"u": p[:, u], "v": p[:, v], "wall": depth > 0.95,
                      "line": (depth > 1.25) & (rim > 1.25),
                      "round": ((np.arctan2(p[:, v], p[:, u]) / (2 * np.pi) + 0.375) % 1.0).astype(np.float32)})
    normals = cube.rng.normal(size=(16, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    gaps = [np.abs(p - cube.corner_xyz[c]).max(axis=1).astype(np.float32) for c in range(8)]
    return {"hero": Hero("bass", 45, 240), "score": Score(), "p": p, "walls": walls, "gaps": gaps,
            "normals": normals, "grain": cube.rng.random(cube.n).astype(np.float32), "at": cube.corner_xyz,
            "clock": 0.0, "n": 0, "bars": [], "hit": 0.0, "swell": 0.0, "long": 0.0, "long_to": 0.3}


def _jam(st, rgb, corner, t, c, ink, wide):
    """Crooked bars piling up over one corner, a new one each half beat, then one black stroke through them."""
    step = int(t * 2)
    near = st["gaps"][corner] < 0.85 + 0.09 * min(step, 9)
    off = st["p"] - st["at"][corner]
    pile = np.zeros(len(rgb), np.float32)
    for j in range(step - 5, step + 1):
        turn = st["normals"][(j * 5 + corner) % 16]
        shift = 0.22 * ((j * 7) % 5 - 2) / 2
        fresh = 1.0 if j == step else 0.62
        pile = np.maximum(pile, (np.abs(off @ turn - shift) < wide) * fresh)
    if step == 0:  # the first blow is solid ink
        pile[:] = 1.0
    pile *= near
    rgb *= (1 - near)[:, None]
    rgb += c["ink"] * (pile * ink)[:, None]
    cut = (t - 12) / 1.5
    if cut > 0:  # struck out
        place = (off[:, 1] * 0.8 + off[:, 0] * 0.6 * -np.sign(st["at"][corner][0])) * -np.sign(st["at"][corner][1])
        front = -0.6 + 2.6 * min(cut, 1.0)
        rgb *= (1 - near * (np.abs(place) < 2) * (place < front))[:, None]
        if cut < 1.3:
            rgb += c["paper"] * (near * (np.abs(place - front) < 0.05))[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, p = st["hero"], st["p"]
    s = st["score"].follow(f, h)
    beats, ear = f.dt / s.span, s.ear
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["bars"].clear()
        st.update(clock=0.0, hit=0.0)
    second = s.drops >= 2
    calm = s.calm > 4 and s.since > 12
    scene = ((3, 2, 1, 0) if second else (0, 1, 2, 3))[s.scene % 4] if s.drops and not calm else 0
    jammed = s.since < 16 or f.pad["jam"].held
    if s.drop:
        st["clock"] = 0.0
        st["bars"].clear()

    # A clock in beats that leans on the beat it hears
    st["clock"] += 0.0 if f.freeze else beats
    if ear.beat:
        st["clock"] += 0.6 * (round(st["clock"]) - st["clock"])
    every = 16 if calm else 4 if s.drops else 8 if s.opened < 64 else 4
    n, phase = divmod(st["clock"], every)
    wall = st["walls"][int(n) % len(WALLS)]
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-beats / 0.12))
    wide = 0.13 + 0.13 * st["swell"] * k["bleed"]
    ink = alive * k["ink"] * (0.55 + 0.45 * st["swell"])

    landed = int(n) != st["n"]
    if (landed and not calm and not jammed) or f.pad["stamp"].pressed:
        st["bars"] = st["bars"][-3:] + [[0.0, (int(n) - 1) % len(WALLS), TILTS[int(n) % len(TILTS)]]]
        st["hit"] = 1.0
    st["n"] = int(n)
    st["hit"] *= np.exp(-beats / 0.5)
    wrong = scene == 3 and not jammed  # the ink's in the wrong place

    if not jammed and scene in (0, 3):
        # --- the bars already stamped, the newest wet -------------------------------------
        for bar in st["bars"]:
            bar[0] += beats
            w = st["walls"][bar[1]]
            wet = float(np.exp(-max(0.0, bar[0] - 1.5) / 1.6))
            left = float(np.clip(1.5 - bar[0] / 10, 0, 1))
            slant = w["v"] * np.cos(bar[2]) - w["u"] * np.sin(bar[2])
            on = w["wall"] & (np.abs(slant) < (wide if wet > 0.5 else 0.13) + 0.10 * (bar[0] < 0.5))
            if wrong:
                rgb[w["line"]] = c["ink"] * (left * ink)
                gap = w["wall"] & (np.abs(slant) < 0.42)
                rgb[gap] = 0
                rgb += c["paper"] * ((w["wall"] & (np.abs(np.abs(slant) - 0.45) < 0.035)) * (0.9 * wet * alive))[:, None]
            else:
                rgb[w["line"]] = np.maximum(rgb[w["line"]], c["paper"] * (0.22 * left * alive * k["paper"]))
                rgb[on] = (c["dry"] + (c["ink"] - c["dry"]) * wet) * (left * (ink if wet > 0.3 else 0.6 * alive))
                if bar[0] < 3:  # spatter
                    spot = w["wall"] & (np.abs(slant) < 0.6) & (st["grain"] > 0.94)
                    rgb[spot] = np.maximum(rgb[spot], c["ink"] * (0.8 * (1 - bar[0] / 3) * alive))

        # --- the form being filled in, and the stamp coming down on it ----------------------
        pen = min(1.0, phase / (every * 0.55))
        drawn = wall["line"] & (wall["round"] < pen)
        tone = c["ink"] if wrong else c["paper"]
        neat = alive * k["paper"] * (0.30 if calm else 0.75)
        rgb[drawn] = np.maximum(rgb[drawn], tone * neat)
        if pen < 1:
            tip = wall["wall"] & (np.abs(wall["round"] - pen) < 0.012)
            rgb[tip] = c["paper"] * (alive * (0.6 if calm else 1.0))
        fall = (phase - (every - 1.0)) / 1.0
        if fall > 0 and not calm:
            front = 1.45 - 2.9 * fall**2.2
            rgb[wall["wall"] & (wall["v"] > front)] = 0
            edge = wall["wall"] & (np.abs(wall["v"] - front) < 0.035)
            rgb[edge] = c["paper"] * alive
        if not calm:  # the whole wall jumps when it lands
            w = st["walls"][st["bars"][-1][1]] if st["bars"] else wall
            rgb[w["line"]] += tone * (0.6 * st["hit"] * alive)

    elif not jammed and scene == 1:
        # --- one bar through every post, and each growl knocks it crooked another way ---------
        if h.note:
            st["long_to"] = -np.sign(st["long_to"]) * (0.25 + 0.3 * h.pitch)
        st["long"] += (st["long_to"] - st["long"]) * (1 - np.exp(-beats / 0.15))
        turn = np.pi / 2 * (int(n) % 4) + 0.5
        slant = p[:, 1] - 1.2 * st["long"] * (p[:, 0] * np.cos(turn) + p[:, 2] * np.sin(turn))
        for side in (0, 3):  # two copies of the form, front and back
            rgb[st["walls"][side]["line"]] = c["paper"] * (0.45 * alive * k["paper"] * (0.6 + 0.4 * ear.thump))
        rgb[np.abs(slant) < 0.55] = 0
        rgb += c["ink"] * ((np.abs(slant) < 1.25 * wide) * ink)[:, None]
        rgb += c["dry"] * ((np.abs(np.abs(slant) - 0.42) < 0.05) * alive * (0.4 + 0.6 * ear.crack))[:, None]

    # --- jammed -------------------------------------------------------------------------
    if jammed or scene == 2:
        t = s.since if s.since < 16 else st["clock"] % 16
        turn = s.drops if s.since < 16 else int(st["clock"] // 16) + 2
        if s.since < 16:  # the form it's stuck on, shaken loose at first
            shake = float(np.exp(-s.since / 1.2))
            for side in (0, 1, 3) if second else (0, 1):
                rgb[st["walls"][side]["line"]] = c["paper"] * (alive * (0.5 + 0.5 * shake))
        else:
            rgb[st["walls"][int(st["clock"] // 16) % 6]["line"]] = c["paper"] * (0.4 * alive * k["paper"])
        where = CORNERS[(turn - 1) % len(CORNERS)]
        _jam(st, rgb, where, t, c, max(ink, 0.8 * alive), wide * 1.05)
        if second:
            _jam(st, rgb, 7 - where, t, c, max(ink, 0.8 * alive), wide * 1.05)
    rgb *= max(s.light, 0.0)
    rgb *= 1 - (1 - s.hero_light) * 0.5
    f.light("stamp", c["ink"], 0.3 + 0.7 * st["hit"])

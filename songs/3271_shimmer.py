"""A car park wall hung with thousands of little metal plates, each hinged on its top edge.

Every plate really swings: a gust pushes it, a spring pulls it back, and what you see is the bit
of sky it's facing. At rest that's dull nickel with a thin glint along each lower lip. As a gust
rolls through, the dent turns silver, then lagoon, then pink, and leaves the plates rattling behind it.
Kicks send gusts in from one corner of the front, snares answer from another, and they pass through
each other. The bass leans on the bottom rows. The lead catches the sun: two matching patches of plates
flash on the front posts and top rail, higher for higher notes.

At the drop the wind hits flat on: every plate kicks up to horizontal, edge-on, so the wall goes black
and see-through. Then they come clattering down in one long bright tear across the front. After the first
drop the gusts cross corner to corner, after the second they collide in the middle, after the third they
burst out from the centre in rings.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shimmer", "artist": "Feed Me", "bpm": 128.0, "seconds": 349}
SWATCHES = {"nickel": "#59636b", "silver": "#c3d4dc", "lagoon": "#00bfae", "deep": "#00556b",
            "pink": "#ff5f9e", "sun": "#ffe9c4"}
KNOBS = {"wind": Knob(1.0, 0.3, 1.6), "rattle": Knob(1.0, 0.4, 2.0)}
PADS = {"gust": Pad("fire", "lagoon"), "lift": Pad("fire", "pink")}

TALL, WIDE = 0.17, 0.2  # one plate, in metres
R = 0.7071
# Where a gust comes from: (direction it blows, how far off centre it runs)
CROSS = (((R, -R, -0.15), 0.0), ((-R, -R, -0.15), 0.0), ((R, R, -0.15), 0.0), ((-R, R, -0.15), 0.0))
SIDES = (((1, 0, -0.1), 0.75), ((-1, 0, -0.1), -0.75), ((1, 0, -0.1), -0.75), ((-1, 0, -0.1), 0.75))


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    rows = np.floor((1.36 - xyz[:, 1]) / TALL)
    cell = np.stack((np.floor((xyz[:, 0] + 1.36) / WIDE), rows, np.floor((xyz[:, 2] + 1.36) / WIDE)), 1).astype(int)
    _, plate = np.unique(cell @ np.array([10000, 100, 1]), return_inverse=True)
    plate = plate.ravel()
    many = np.bincount(plate)
    at = np.stack([np.bincount(plate, xyz[:, k]) / many for k in range(3)], 1).astype(np.float32)
    n = len(many)
    sky = [np.array(list(bytes.fromhex(SWATCHES[k][1:])), np.float32) / 255 for k in SWATCHES]
    nickel, silver, lagoon, deep, pink, sun = sky
    # What a plate reflects at each angle, from swung back to edge-on
    angles = np.array([-0.7, -0.45, -0.3, 0.0, 0.3, 0.46, 0.66, 0.95, 1.2, 1.5], np.float32)
    seen = np.stack((lagoon * 0.6, deep * 0.7, nickel * 0.12, nickel * 0.07, nickel * 0.1, silver * 0.8, lagoon, pink, pink * 0.8, pink * 0.0))
    return {
        "hero": Hero("lead", 300, 1300), "score": Score(),
        "plate": plate, "at": at, "drop_in": ((1.36 - xyz[:, 1]) / TALL - rows).astype(np.float32),
        "grain": cube.rng.random(n).astype(np.float32), "angles": angles, "seen": seen,
        "low": np.clip((-0.45 - at[:, 1]) / 0.5, 0, 1), "front": np.clip((at[:, 2] - 0.7) / 0.3, 0, 1),
        "ring": np.hypot(at[:, 0], at[:, 1]) + 0.25 * (1.2 - at[:, 2]),
        "tear": (0.5 - 0.27 * at[:, 0] - 0.12 * at[:, 1] - 0.03 * at[:, 2] + 0.02),
        "a": np.zeros(n, np.float32), "v": np.zeros(n, np.float32), "glint": np.zeros(n, np.float32),
        "sunlit": np.zeros(n, np.float32), "gusts": [], "turn": 0, "rest": 0.0, "lift": 99.0,
    }


def _blow(s, strength, width, pace, kind, which):
    """Start a gust just off the edge of the cube."""
    if kind == 2:
        s["gusts"].append([None, 0.0, -0.1, width, pace, strength])
    else:
        way, off = (CROSS, SIDES)[kind][which % 4]
        s["gusts"].append([np.array(way, np.float32), off, -1.9 if kind == 0 else -1.6, width, pace, strength])
    del s["gusts"][:-6]


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, at, beats = o.ear, s["at"], f.dt / o.span
    if f.discontinuity:
        s["gusts"].clear()
        s["a"][:] = s["v"][:] = s["glint"][:] = s["sunlit"][:] = 0
        s["lift"] = 99.0
    drive, alive = o.drive, min(1.0, 3 * f.energy)
    hush = float(np.clip(o.togo / 8, 0.12, 1))  # the wind drops away before a chorus
    wind = f.knob["wind"] * hush

    # --- weather --------------------------------------------------------------
    kind = (max(0, o.drops - 1) + o.scene) % 3 if o.drops else 0
    s["rest"] += beats
    if o.drop or f.pad["lift"].pressed:
        s["lift"] = 0.0
        s["gusts"].clear()
    s["lift"] = min(99.0, s["lift"] + beats)
    blown = s["lift"] < 2.6
    if not blown:
        if drive > 0.4 and ear.beat:
            s["turn"] += 1
            _blow(s, (0.75 + 0.35 * o.storm) * wind, 0.23 + 0.08 * o.storm, 1.7, kind, s["turn"])
            s["rest"] = 0.0
        elif drive > 0.4 and ear.snap and s["rest"] > 0.4:
            _blow(s, 1.0 * wind, 0.18, 2.4, (kind + 1) % 2, s["turn"] + 2)
            s["rest"] = 0.0
        elif drive <= 0.4 and alive > 0.1 and s["rest"] > 3.5:  # one slow breath at a time
            s["turn"] += 1
            _blow(s, 0.85 * wind, 0.34, 0.6, 0 if o.drops % 2 == 0 else 1, s["turn"])
            s["rest"] = 0.0
    if f.pad["gust"].pressed:
        _blow(s, 1.1, 0.5, 1.4, 1, s["turn"])

    push = 0.36 * ear.rumble * drive * hush * s["low"] * (0.6 + 0.8 * s["grain"])
    for g in s["gusts"]:
        g[2] += g[4] * beats
        if g[0] is None:
            u, side = s["ring"], 1.0
        else:
            u = at @ g[0]
            side = at[:, 0] * -g[0][1] + at[:, 1] * g[0][0] - g[1]
            side = np.exp(-np.square(side / (0.8 if g[1] else 1.1)))
        push = push + g[5] * side * np.exp(-np.square((u - g[2]) / g[3]))
    s["gusts"] = [g for g in s["gusts"] if g[2] < 2.6]
    push = np.minimum(push, 1.15)

    # --- the drop: all up, then down in one tear --------------------------------
    a, v, lift = s["a"], s["v"], s["lift"]
    if lift < 99:
        due = 0.35 + 2.0 * s["tear"]
        up = lift < due
        falls = ~up & (lift - beats < due)
        push = np.where(up, 1.5, push)
        a[up] += (1.5 - a[up]) * (1 - np.exp(-f.dt / 0.012))
        v[up] = 0
        v[falls] = -5.0 / o.span * 0.46
        s["glint"][falls] = 1.0
    if beats > 0:
        rate = 2 * np.pi / (o.span * (1.0 + 0.35 * s["grain"]))
        step = min(f.dt, 0.05) / 3
        for _ in range(3):
            v += step * (rate * rate * (push - a) - 0.5 / f.knob["rattle"] * rate * v)
            a += step * v
        np.clip(a, -0.7, 1.55, out=a)
    s["glint"] *= np.exp(-beats / 1.3)

    # --- the lead catches the sun -------------------------------------------------
    if h.note and lift > 2.0:
        p = float(np.clip(h.pitch, 0, 1))
        x, y = (1.17, -1.1 + 3.4 * p) if p < 0.65 else (1.17 - 3.2 * (p - 0.65), 1.17)
        gap = np.hypot(np.abs(at[:, 0]) - x, at[:, 1] - y) + 1.5 * (1 - s["front"])
        hit = np.clip(1.5 - gap / 0.23, 0, 1)
        s["sunlit"] = np.maximum(s["sunlit"], hit)
        v += 4 * hit
    s["sunlit"] *= np.exp(-beats / (0.45 + 0.6 * h.level))

    # --- what each plate shows -------------------------------------------------------
    plates = np.stack([np.interp(a, s["angles"], s["seen"][:, k]) for k in range(3)], 1)
    plates *= (0.72 + 0.28 * s["grain"])[:, None] * (0.35 + 0.65 * alive) * (1 - 0.35 * h.shine)
    plates += s["glint"][:, None] * (c["sun"] * 0.75 + c["pink"] * 0.25)
    down = np.cos(np.clip(a, 0, 1.5))[s["plate"]]
    covered = np.clip((down + 0.12 - s["drop_in"]) * 9, 0, 1)  # an open plate leaves a gap under it
    rgb += plates[s["plate"]] * covered[:, None]
    lip = np.abs(s["drop_in"] - 0.92 * down) < 0.09
    rest = 0.45 * np.clip(s["grain"] * 4 - 2.4, 0, 1) * (lift > 2.4) * alive * hush
    rgb += (lip * rest[s["plate"]])[:, None] * c["silver"]
    rgb *= o.light
    rgb += (s["sunlit"][s["plate"]] * o.hero_light * alive)[:, None] * c["sun"]
    np.clip(rgb, 0, 1, out=rgb)

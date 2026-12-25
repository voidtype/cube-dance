"""Personal: a fingerprint is the one signature nobody else has. The cube is the glass it's left on.

1. The touch. Every bass note is a fingertip landing somewhere on the frame. Hard ridges run
   outward from that point to an oval edge: white-hot at the growing rim, orange while the skin
   is warm, then blue ink that dries thin and vanishes. Pressing harder makes the ridges fatter.
2. Three real patterns: the whorl (a spiral), the loop (nested hairpins) and the arch (bent bars).
3. The scanner. A thin sheet of cold light reads the glass. In the intro it's nearly alone, with
   one blue touch at a time. In the breakdown the cube is black but covered in old prints, which
   only show in the strip being read. In the drop each snare throws it to a new slice.
4. The match. First drop: one giant orange thumb spreads over the cube from a single corner.
   Second drop: a blue print and an orange one spread from opposite corners, and where their
   ridges agree the light goes white: identified. After that every touch has a twin.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Personal", "artist": "Aktive", "bpm": 174, "seconds": 181}
SWATCHES = {"ink": "#1430ff", "wet": "#0a86ff", "hot": "#ff4a00", "rim": "#ffd9a0", "scan": "#8fe4ff"}
KNOBS = {"ridges": Knob(1.0, 0.6, 1.6), "ink": Knob(1.0, 0.3, 1.5), "scanner": Knob(1.0, 0, 1.5)}
PADS = {"thumb": Pad("fire", "hot"), "scan": Pad("hold", "scan")}
TAU = 2 * np.pi
WHORL, LOOP, ARCH = 0, 1, 2


def frame_at(c):
    """Axes of the skin at a touch: out of the cube, along the finger, across it."""
    out = c / np.linalg.norm(c)
    up = np.array([0.35, 1.0, 0.2]) - out * (out @ np.array([0.35, 1.0, 0.2]))
    up /= np.linalg.norm(up)
    return np.stack((np.cross(up, out), up, out)).astype(np.float32)


def print_of(xyz, c, kind):
    """Distance from the touch in metres (an oval), and which ridge each light is on, in metres."""
    q = (xyz - c) @ frame_at(c).T
    a, b, d = q[:, 0], q[:, 1], q[:, 2]
    r = np.sqrt((1.12 * a) ** 2 + (0.9 * b) ** 2 + d * d)
    if kind == WHORL:
        ridge = r + 0.27 * np.arctan2(b, a) / TAU + 0.04 * np.sin(4 * b + 1.5)
    elif kind == LOOP:  # hairpins round a line that leaves by the bottom
        ridge = np.sqrt((1.1 * a) ** 2 + np.maximum(b, 0.25 * b) ** 2 + d * d)
    else:
        ridge = b + 0.55 * np.exp(-(a * a) / 0.35) + 0.35 * d + 4.0
    return r.astype(np.float32), ridge.astype(np.float32)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    corners = np.asarray(cube.corner_xyz, np.float32)
    mids = [(corners[i] + corners[i ^ b]) / 2 for i in range(8) for b in (1, 2, 4) if i < i ^ b]
    sites = np.concatenate((corners, np.asarray(mids, np.float32)))
    prints = [[print_of(xyz, c, k) for k in range(3)] for c in sites]
    near = []  # only the lights a normal touch can reach, to keep it quick
    for site in prints:
        near.append([(i, r[i], ridge[i]) for r, ridge in site for i in [np.flatnonzero(r < 1.75)]])
    # Old prints for the breakdown: a few touches that never overlap much
    old = np.zeros(cube.n, np.float32)
    for site, kind in ((0, WHORL), (3, LOOP), (5, WHORL), (6, ARCH), (9, LOOP), (17, WHORL)):
        r, ridge = prints[site][kind]
        old = np.maximum(old, (r < 0.95) * (np.cos(TAU * ridge / 0.28) > -0.2))
    return {"hero": Hero("bass"), "score": Score(), "xyz": xyz, "sites": sites, "prints": prints, "near": near, "old": old,
            "touches": [], "at": 0, "count": 0, "gap": 9.0, "read": 0.0, "slice": (1, 0.0), "slices": 0,
            "flick": 0.0, "giant": 99.0, "twin": False, "paired": False, "corner": 7, "rest": 0.0}


def touch(s, site, kind, size, heat=1.0, slide=None):
    s["touches"].append({"site": site, "kind": kind, "size": size, "age": 0.0, "heat": heat, "slide": slide})
    del s["touches"][:-5]


def press(s, sc, note_pitch):
    """One bass note, one touch. Where it lands depends on the scene."""
    n = s["count"] = s["count"] + 1
    raging = sc.storm > 0.5
    kind = (WHORL, LOOP, ARCH)[(n // 4 + sc.scene) % 3]
    if not raging:  # a single careful fingertip
        s["at"] ^= (1, 4, 2, 4)[n % 4]
        return touch(s, s["at"], (WHORL, LOOP)[n // 4 % 2], 1.0, 0.0)
    scene = sc.scene % 4
    if scene == 1:  # a hand: fingertips along one side after another
        side = (8, 11, 15, 18, 13, 9, 16, 19, 10, 12, 17, 14)
        return touch(s, side[n % 12], kind, 1.0 + 0.3 * note_pitch)
    s["at"] ^= (1, 4, 2)[n % 3] if scene != 3 else (7, 3)[n % 2]
    if scene == 2:  # a finger that slips along the edge and smears
        return touch(s, s["at"], kind, 1.05, 1.0, s["at"] ^ (4, 2, 1)[n % 3])
    touch(s, s["at"], kind, 1.25 + 0.4 * note_pitch)
    if s["paired"]:
        touch(s, s["at"] ^ 7, kind, 1.25 + 0.4 * note_pitch, 0.0)


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    h, xyz = s["hero"], s["xyz"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["touches"].clear()
        s["giant"] = 99.0
    s["rest"] = max(s["rest"], sc.calm if sc.opened > 40 else 0.0)  # a real breakdown came first
    raging, calm = sc.storm > 0.5, float(np.clip((sc.calm - 2) / 4, 0, 1))
    pitch = 0.36 / k["ridges"]  # metres from ridge to ridge

    # --- the giant thumb: the drop
    s["giant"] += beats
    thumb = f.pad["thumb"].pressed
    if sc.drop or thumb:
        s["giant"], s["twin"] = 0.0, (sc.drops > 0 or s["rest"] > 10) and not thumb
        s["corner"] = (3, 1)[sc.drops % 2] if s["twin"] else 6
        s["touches"].clear()
        s["paired"], s["rest"] = s["twin"], 0.0
    huge = s["giant"] < 8

    # --- a touch for each bass note, at most two a beat
    s["gap"] += beats
    heard = h.note or ear.kick and s["gap"] > 1.9
    if heard and alive > 0.3 and not huge and s["gap"] > (0.45 if raging else 1.9 if not calm else 3.8):
        s["gap"] = 0.0
        press(s, sc, h.pitch)

    # --- the scanner
    s["read"] += beats * (0 if f.freeze else -1 if f.reverse else 1)
    s["flick"] *= np.exp(-beats / 0.5)
    if ear.snap and raging and s["flick"] < 0.4:
        s["slices"] += 1
        s["slice"], s["flick"] = (s["slices"] % 3, (-0.75, 0.4, 0.0, 0.8, -0.35)[s["slices"] % 5]), 1.0
    if raging and not f.pad["scan"].active:
        axis, where = s["slice"]
        gap = np.abs(xyz[:, axis] - where)
        rgb += (gap < 0.045)[:, None] * c["scan"] * (0.65 * s["flick"] * (not huge) * k["scanner"])
    else:
        sweep = s["read"] / 16 % 2
        tilt = 0.5 * np.sin(s["read"] / 21)
        gap = xyz[:, 1] + tilt * xyz[:, 0] - 1.75 * np.cos(np.pi * sweep)
        gap = np.abs(gap)
        rgb += (gap < 0.04)[:, None] * c["scan"] * (0.75 * alive * k["scanner"])
        # Old prints show only where they're being read, and glow a little after the voice
        width = 0.35 + 0.35 * ear.voice
        seen = s["old"] * np.clip(1.3 - gap / width, 0, 1) * max(calm, 0.0)
        rgb += seen[:, None] * c["wet"] * (0.9 * alive * k["ink"])
    rgb *= sc.light

    # --- prints, the hero: pressure fattens the ridges
    force = 0.35 * h.level + 0.25 * ear.thump
    for t in s["touches"]:
        t["age"] += beats
    s["touches"] = [t for t in s["touches"] if t["age"] < 5]
    for t in s["touches"]:
        age = t["age"]
        if t["slide"] is None:
            some, r, ridge = s["near"][t["site"]][t["kind"]]
        else:
            go = 1 - np.exp(-age / 1.0)
            a, b = s["sites"][t["site"]], s["sites"][t["slide"]]
            at = a + (b - a) * go
            some = np.flatnonzero(np.square(xyz - at).sum(axis=1) < 2.0)
            r, ridge = print_of(xyz[some], at, t["kind"])
        reach = t["size"] * (1 - np.exp(-(age + 0.12) / (0.28 if raging else 0.7)))
        warm = t["heat"] * np.exp(-max(0.0, age - 1.2) / 0.5)
        dry = np.clip((5 - age) / 4, 0, 1) ** 1.3
        fat = 0.1 + 0.8 * force * np.exp(-age) - 0.6 * (1 - dry)
        wave = np.cos(TAU * ridge / pitch) + fat
        lit = np.clip(4 * wave, 0, 1) * (r < reach)
        rim = np.clip(1 - np.abs(r - reach) / 0.09, 0, 1) * np.exp(-age / 0.45)
        tint = c["hot"] * warm + (c["ink"] * 0.6 + c["wet"] * 0.4) * (1 - warm) * (k["ink"] * (0.35 + 0.65 * dry))
        edge = c["rim"] if t["heat"] else c["scan"]
        rgb[some] = np.maximum(rgb[some], (lit[:, None] * tint + rim[:, None] * edge) * (alive * sc.hero_light))

    if huge:
        age = s["giant"]
        reach = 4.7 * (1 - np.exp(-(age + 0.15) / 1.1)) * (1 if age < 5 else max(0.0, (8 - age) / 3) ** 1.5)
        go = np.clip(1.5 * (8 - age), 0, 1) * max(alive, 0.6 * (age < 1))
        both = None
        for side, tint in ((s["corner"], c["hot"]), (s["corner"] ^ 7, c["wet"]))[:2 if s["twin"] else 1]:
            r, ridge = s["prints"][side][WHORL]
            far = min(reach, 2.6) if s["twin"] else reach
            # Ridges crawl outward, wider than any other touch
            wave = np.cos(TAU * (ridge / 0.46 - 0.25 * age)) - 0.25 + 0.6 * force
            lit = np.clip(5 * wave, 0, 1) * (r < far)
            rim = np.clip(1 - np.abs(r - far) / 0.14, 0, 1)
            np.maximum(rgb, (lit[:, None] * tint + rim[:, None] * c["rim"]) * go, out=rgb)
            both = lit if both is None else both * lit
        if s["twin"]:
            rgb += both[:, None] * (0.9 * go)
    np.clip(rgb, 0, 1, out=rgb)

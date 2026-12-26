"""A gentleman's life laid down in rock. Sepia, moss, claret and ochre beds fall out of the dark one at a time and
settle, folded a little, each with an ivory fossil winking in it when the tune speaks. The drop faults the whole
stack: a white-hot crack opens across the front and the left half slides down, so no year lines up with its
neighbour, and it slips again on every beat. Later the halves grind past each other, the beds tip, and years race by."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Memoirs Of Gregory Otterman", "artist": "Culprate", "bpm": 120.0, "seconds": 225}
SWATCHES = {"sepia": "#d0701c", "moss": "#5f9a10", "claret": "#c00030", "ochre": "#ffa818", "slate": "#1c6a88", "bone": "#ffeccb"}
# (bed, thickness, brightness), from the oldest up. The mudstone between them is dark.
BEDS = (("claret", .15, 1.0), (None, .06, 0), ("sepia", .09, .8), (None, .05, 0), ("moss", .13, .9), (None, .09, 0), ("bone", .035, .9),
        (None, .06, 0), ("ochre", .12, 1.0), (None, .10, 0), ("claret", .06, .9), ("slate", .10, .9), (None, .08, 0), ("sepia", .13, .9), (None, .06, 0))
FOSSILS = ((-.88, .45, .9), (.88, -.1, .9), (-.35, -.9, .95), (.88, .6, .9), (-.88, -.35, .9), (.4, .9, .95), (.88, -.6, .9), (-.45, .9, .95), (.3, -.9, .95), (-.88, .05, .9))


def setup(cube):
    g = Place(cube)
    at = np.stack((g.x, g.y, g.z), 1)
    tops = np.cumsum([b[1] for b in BEDS])
    return {
        "hero": Hero("lead", 280, 760), "score": Score(), "tops": tops / tops[-1], "deep": float(tops[-1]),
        "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32), "up": g.up.astype(np.float32),
        "fore": (0.10 + 0.90 * np.clip((g.z + 0.75) / 1.5, 0, 1)).astype(np.float32),
        "grit": (0.70 + 0.30 * g.grain).astype(np.float32),
        "crack": (g.x - 0.28 * g.y + 0.07 * np.sign(np.sin(16 * g.y)) + 0.05 * np.sin(9 * g.z)).astype(np.float32),
        "bones": np.array([np.linalg.norm(at - p, axis=1) for p in FOSSILS]).astype(np.float32),
        "laid": 2, "count": 0, "fall": 9.0, "slip": 0.0, "speed": 0.0, "goal": 0.0, "notch": 0, "grind": 0.0, "pull": 0.0,
        "tip": 0.0, "lean": 1.0, "fold": 0.0, "shock": 9.0, "jolt": 0.0, "wink": np.zeros(len(FOSSILS)), "at": 0,
    }


def paint(rgb, mask, tone):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), tone)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    if f.discontinuity:
        st.update(laid=2, count=0, fall=9.0, slip=0.0, speed=0.0, goal=0.0, grind=0.0, pull=0.0, shock=9.0, jolt=0.0)
        st["wink"][:] = 0
    alive = min(1.0, 3 * f.energy)
    going = float(np.clip(1.5 * s.drive, 0, 1))
    broken = (s.drops > 0 or st["count"] > 96) and s.drive > 0.35  # mixed in late, it has already slipped
    pinch = float(np.clip((6 - s.togo) / 6, 0, 1))
    scene = s.scene % 4 if broken else -1
    if s.drops >= 2 and scene >= 0:
        scene = (0, 2, 3, 1)[scene]

    # --- time passing
    if ear.beat:
        st["count"] += 1
        st["lean"] = -st["lean"]
        if broken:
            st["notch"] = (st["notch"] + 1) % 4
            st["goal"] = (0.17, 0.30, 0.22, 0.38)[st["notch"]]
            st["pull"] += 0.11
        elif st["count"] % 8 == 0:  # a phrase has gone by: another bed
            st["laid"] = st["laid"] % 8 + 1 if st["laid"] < 8 else 2
            st["fall"] = 0.0
    if ear.kick and going > 0.3 and st["shock"] > 0.5:
        st["shock"] = 0.0
    if ear.snap:
        st["jolt"] = 1.0
    if h.note:
        st["at"] = (st["at"] + 1) % len(FOSSILS)
        st["wink"][st["at"]] = 1.0
    if s.drop:
        st["speed"], st["goal"] = 4.0, 0.38
    st["fall"] += beats
    st["shock"] += beats
    st["jolt"] *= np.exp(-beats / 0.25)
    hold = np.where((np.arange(len(FOSSILS)) == st["at"]) & h.on, 0.0, 1.0)
    st["wink"] *= np.exp(-hold * beats / 0.9)
    goal = st["goal"] if broken else 0.0
    st["speed"] += (90 * (goal - st["slip"]) - 9 * st["speed"]) * beats * 0.8
    st["slip"] = float(np.clip(st["slip"] + st["speed"] * beats, -0.2, 0.7))
    st["grind"] += (st["pull"] - st["grind"]) * (1 - np.exp(-beats * 6))
    st["tip"] += ((0.30 * st["lean"] if scene == 2 else 0.0) - st["tip"]) * (1 - np.exp(-beats / 0.5))
    st["fold"] += beats * (0.03 + 0.10 * going)

    # --- which bed every light is in
    left = st["crack"] < 0
    bend = (0.035 + 0.05 * ear.rumble) * np.sin(4.2 * st["x"] + 2.6 * st["z"] + 6.283 * st["fold"])
    depth = st["up"] + bend + st["tip"] * st["x"]
    if broken:
        depth = depth + st["slip"] * left
        if scene == 1:  # the halves grind past each other
            depth = depth + np.where(left, 1.0, -1.0) * st["grind"]
        elif scene == 3:  # the years race by
            depth = depth * 0.75 - 2.2 * st["grind"]
        if s.drops >= 2:  # the second fault cuts the other way too
            depth = depth + 0.21 * (st["y"] > 0.1 * st["x"])
    bed = np.searchsorted(st["tops"], (depth / st["deep"]) % 1.0, side="right") % len(BEDS)
    tones = np.array([c[name] * much if name else np.zeros(3) for name, _, much in BEDS], np.float32)
    # one bed after another takes the light, so the stack is never all lit alike
    turn = np.array([0.68 + 0.32 * ((k // 2 + st["count"]) % 3 == 0) for k in range(len(BEDS))], np.float32)
    if broken:
        tones = tones * turn[:, None]
    power = alive * ((1.15 + 0.35 * ear.thump) if broken else (0.50 + 0.16 * going)) * (1 - 0.35 * st["wink"].max())
    show = st["fore"] * st["grit"]
    if not broken:
        height = st["laid"] / 8
        if st["fall"] < 2.0:  # the newest bed is still coming down
            base = height - 1 / 8
            y0 = 1.0 - (1.0 - base) * min(1.0, (st["fall"] / 1.5) ** 2)
            paint(rgb, ((st["up"] > y0) & (st["up"] < y0 + 0.11)) * show, c["bone"] * (0.8 * alive))
            height = base
        show = show * (st["up"] < height + 0.02)
    rgb += tones[bed] * (show * power)[:, None]

    # --- a kick is a tremor running up through the rock
    if st["shock"] < 1.2 and going > 0.3:
        line = np.abs(st["up"] + bend - 1.15 * st["shock"]) < 0.06
        paint(rgb, line * st["fore"], c["bone"] * (alive * going * (0.85 if broken else 0.5) * (1 - 0.5 * st["shock"])))

    # --- the crack
    if broken:
        gape = 0.04 + 0.10 * st["jolt"] + 0.35 * np.exp(-s.since / 1.2)
        near = np.abs(st["crack"]) < gape
        rgb[near] *= 0.1
        glow = max(st["jolt"], float(np.exp(-s.since / 2.5)), 0.25)
        paint(rgb, near * st["fore"], c["bone"] * (1.2 * glow * alive))
        # the snare chips splinters off both posts where the beds don't meet
        chip = (np.abs(st["x"]) > 0.97) & ((st["up"] * 9 + 0.5 * left + st["count"] * 0.37) % 1.0 < 0.3)
        paint(rgb, chip * st["fore"], c["bone"] * (0.9 * st["jolt"] * alive))
    rgb *= s.light * (1 - 0.6 * pinch)

    # --- the fossils: an ivory ring that opens as the note is held
    for gap, w in zip(st["bones"], st["wink"]):
        if w > 0.05:
            size = 0.15 + 0.14 * w
            inside = gap < size
            rgb[inside] *= 0.15
            paint(rgb, inside & ((gap > size - 0.09) | (gap < 0.06)), c["bone"] * (1.25 * w * alive * s.hero_light))

"""A rat trap as big as the cube, seen edge-on. A steel bar hinged in the middle of the floor is cranked back over
the top, a creaking notch a beat, stretching a rust-coloured coil behind it. A yellow wedge of cheese sits in the
right-hand corner and a thin pink tail flicks round it; now and then two eyes blink on the top rail.

The drop snaps the bar right over in one blow. The cheese bursts into crumbs and the tail is gone. From there the
trap keeps going off: over to the right on the kick, back to the left on the snare, scorching the frame where it
passed while the bass shakes the coil. Every eight bars it changes, to a gin trap with two jaws, then upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rat Trap", "artist": "Feed Me", "bpm": 145.0, "seconds": 228}
SWATCHES = {"steel": "#e4ecff", "rust": "#ff4a08", "cheese": "#ffc800", "tail": "#ff4fa0"}
INKS = ("steel", "rust", "cheese", "tail")
SHUT, SET, BINS = 0.06, 0.94, 160
TAU = 2 * np.pi


def swing(x, y, z):
    """How far round the bar has to swing to reach each light: 0 on the right half of the floor, 1 on the left."""
    ax, ay = np.abs(x), np.abs(y)
    flat = ay >= ax
    w = np.where(flat & (y < 0), np.where(x > 0, x / 8, 1 + x / 8),
                 np.where(flat, 0.5 - x / 8, np.where(x > 0, 0.25 + y / 8, 0.75 - y / 8)))
    return np.clip(w + 0.02 * (z - 1), 0, 0.9999).astype(np.float32)  # the bar is a little bent


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = at.x, at.y, at.z
    ways = [swing(x, y, z), swing(x, -y, z)]
    wedge = np.flatnonzero((x > 0.12) & (y < -1.02 + 0.95 * (x - 0.12)) & (z > -0.35) | (x > 0.12) & (y < -0.8) & (z > 0.7))
    p = np.stack((x, y, z), 1)
    spots = p[wedge][rng.integers(0, len(wedge), 9)]
    holes = np.linalg.norm(p[wedge][:, None] - spots[None], axis=2).min(axis=1) < 0.09
    front = z > 0.7
    tail = np.flatnonzero(front)
    return {"hero": Hero("bass", 45, 320), "score": Score(), "ways": ways, "bins": [(w * BINS).astype(np.int32) for w in ways],
            "wedge": wedge[~holes], "tail_at": tail, "tail_w": ways[0][tail], "strip": (at.run[tail] % 3).astype(np.float32),
            "eye_at": np.flatnonzero(front & (y > 0.8)), "x": x.astype(np.float32), "grain": at.grain,
            "near": np.where(front, 1.0, 0.75).astype(np.float32), "ink": np.zeros((cube.n, 4), np.float32),
            "bar": 0.2, "goal": 0.2, "heat": np.zeros(BINS, np.float32), "hop": 0.0, "hit": 0.0, "busy": False,
            "blown": 99.0, "cheese": 1.0, "flick": 0.0, "wag": 0.0, "creak": 0.0, "shake": 0.0, "went": False}


def scorch(heat, a, b):
    """Everything the bar passed over this frame is hot."""
    lo, hi = sorted((int(a * BINS), int(b * BINS)))
    if hi > lo:
        heat[max(0, lo):min(BINS, hi + 1)] = 1.0


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(bar=0.2, goal=0.2, hop=0.0, hit=0.0, busy=False, blown=99.0, cheese=1.0, flick=0.0, creak=0.0)
        st["heat"].fill(0)
    alive = min(1.0, 3 * f.energy)
    was = st["busy"]
    st["busy"] = busy = bool((s.since < 16 or s.drops > 0 and ear.drive > (0.3 if was else 0.55)) and s.togo > 4)
    heat = st["heat"]
    heat *= np.exp(-beats / 0.22)
    st["blown"] += beats

    # --- the bar ------------------------------------------------------------------------
    if s.drop or busy and not was:
        st["goal"], st["hit"], st["blown"], st["cheese"], st["went"] = SHUT, 1.0, 0.0, 0.0, True
        if s.drop:
            st["bar"] = SET
    elif busy:
        if (ear.kick or ear.snap or ear.beat) and s.since > 0.9:
            if ear.snap and not ear.kick:
                to = SET
            elif ear.kick:
                to = SHUT
            else:
                to = st["goal"]
            if to == st["goal"]:
                st["hop"] = 1.0  # already there: it jumps and claps down again
            st["goal"], st["hit"] = to, 1.0
    else:
        if was:  # sprung: somebody has to set it again
            st["goal"] = 0.12
        if ear.beat or ear.kick or ear.snap and not s.drive > 0.5:
            left = s.togo if s.togo < 90 else 60
            st["goal"] = min(SET, st["goal"] + min(0.2, (SET - st["goal"]) / max(left - 1, 1)))
            st["creak"] = 1.0
        st["cheese"] = min(1.0, st["cheese"] + beats / 8)
    if s.togo < 4:  # the last notches, quickly
        st["goal"] += (SET - st["goal"]) * (1 - np.exp(-beats / 0.8))
    before = st["bar"]
    st["bar"] += (st["goal"] - before) * (1 - np.exp(-beats / (0.17 if busy else 0.14)))
    st["hop"] *= np.exp(-beats / 0.22)
    st["hit"] *= np.exp(-beats / 0.40)
    st["creak"] *= np.exp(-beats / 0.30)
    hop = 0.14 * 4 * st["hop"] * (1 - st["hop"]) * (1 if st["goal"] < 0.5 else -1)
    pull = max(0.0, st["bar"] - 0.3) / 0.64
    bar = float(np.clip(st["bar"] + hop + (not busy) * 0.012 * pull * st["creak"] * np.sin(40 * f.t), 0.0, 1.0))

    code = (s.scene + max(0, s.drops - 1)) % 4 if busy else 0
    jaws, over = code % 2 == 1, code >= 2
    w, bins = st["ways"][over], st["bins"][over]
    if busy:
        if jaws:  # half the way each, meeting in the middle
            scorch(heat, before / 2, st["bar"] / 2), scorch(heat, 1 - before / 2, 1 - st["bar"] / 2)
        else:
            scorch(heat, before, st["bar"])

    # --- steel and rust ---------------------------------------------------------------------
    ink = st["ink"]
    ink.fill(0)
    st["shake"] += beats * (3 + 9 * h.pitch)
    buzz = h.level * np.sin(TAU * st["shake"]) * 0.22
    if jaws:
        swung = np.minimum(w, 1 - w) * 2
        place = bar
    else:
        swung, place = w, bar
    # The coil runs from the bar to whichever end it came from, and stretches as the bar goes
    from_left = busy and st["goal"] < 0.5
    room = max(0.05, (1 - place) if from_left else place)
    along = (swung - np.float32(place)) / room if from_left else (np.float32(place) - swung) / room
    turns = 7 if jaws else 12
    wire = np.abs((along * turns + np.float32(buzz)) % 1.0 - 0.5)
    thick = (0.08 + 0.065 * h.level) if busy else 0.09 + 0.07 * pull
    strength = (0.34 + 0.50 * h.level) if busy else 0.16 + 0.34 * pull + 0.25 * st["creak"]
    ink[:, 1] = ((along > 0) & (wire < thick)) * np.float32(strength)
    if busy:
        hot = np.where(heat < 0.45, 0, heat).astype(np.float32)[bins]  # a short scorch with a hard end
        ink[:, 1] = np.maximum(ink[:, 1], hot * 0.62)
        ink[:, 0] = np.square(np.square(hot)) * 0.3
    half = 0.026 + 0.036 * float(np.clip((0.16 - min(place, 1 - place)) / 0.08, 0, 1)) * (1 if busy else 0.6)
    half *= 1.7 if jaws else 1.0
    steel = np.abs(swung - np.float32(place)) < half
    ink[:, 1] *= ~steel
    lamp = s.light
    ink *= np.float32(lamp)
    ink[:, 0] = np.maximum(ink[:, 0], steel * np.float32((0.65 + 0.35 * max(st["hit"], st["creak"])) * s.hero_light))

    # --- bait, tail and eyes, until it goes off --------------------------------------------------
    if h.note:
        st["flick"] = 1.0
    st["flick"] *= np.exp(-beats / 0.7)
    if not busy and st["cheese"] > 0.02:
        wedge = st["wedge"]
        here = ~steel[wedge]
        ink[wedge, 2] = here * np.float32(st["cheese"] * (0.55 + 0.25 * st["flick"]) * lamp)
        ink[wedge, 1] *= 0.0
        st["wag"] += beats * (0.10 + 0.35 * st["flick"])
        tail, tw = st["tail_at"], st["tail_w"]
        end = 0.36 + 0.16 * np.sin(TAU * st["wag"] * 0.5) + 0.05 * st["flick"]
        curl = 1 + 1.3 * np.sin(TAU * (tw * 5 - np.float32(st["wag"])))  # it wriggles from strip to strip
        on = (tw > 0.03) & (tw < end) & (np.abs(st["strip"] - curl) < 0.5)
        ink[tail] *= ~on[:, None]
        ink[tail, 3] = on * np.float32(st["cheese"] * (0.6 + 0.4 * st["flick"]) * lamp)
        eyes = st["eye_at"]
        look = 0.35 * np.sin(0.23 * f.t)
        blink = (0.13 * f.t) % 1.0 < 0.55 and (0.9 * f.t) % 1.0 > 0.08
        if blink and pull < 0.75:
            ink[eyes, 3] = np.maximum(ink[eyes, 3], (np.abs(np.abs(st["x"][eyes] - np.float32(look)) - 0.13) < 0.045)
                                      * np.float32(0.9 * lamp))
    if st["blown"] < 7 and st["went"]:  # crumbs, thrown the way the bar was going
        out = 0.08 + 0.75 * (1 - np.exp(-st["blown"] / 1.6))
        crumb = (st["grain"] > 0.72) & (np.abs(st["ways"][0] - np.float32(out)) < 0.05 + 0.10 * out) & ~steel
        ink[crumb, 2] = 1 - st["blown"] / 7
        ink[crumb, :2] *= 0.2
    ink *= (st["near"] * np.float32(alive))[:, None]
    rgb += ink @ np.stack([f.colour[k] for k in INKS]).astype(np.float32)

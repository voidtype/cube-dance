"""Everybody's strides hit the floor. Each post is a pair of legs in its own trousers: brown cord, bottle-green check,
blue denim, mustard. They shift their weight from leg to leg on the beat, and their boots send light along the
floorboards. The guitar riff is the brass buckle on the belt across the top: every note makes it jump and winks at the
knees, which knock.

The chorus is the old pub tradition. All the trousers drop to the ankles in one go, bounce, and leave bare pink shins
and loud spotted undies, and everybody shuffles round the ring regardless. Every eight bars they're hauled up in jerks
and fall again. In the verse they come up too, not very well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Eagle Rock - 2011 Remaster", "artist": "Daddy Cool", "bpm": 125.41, "seconds": 250}
SWATCHES = {"cord": "#b04a08", "check": "#067a2c", "denim": "#1746e0", "mustard": "#ffae00", "skin": "#ff5f6e",
            "brass": "#ffd45a", "white": "#fff6e6", "red": "#ff1020", "sky": "#18b4ff", "lime": "#8cff00",
            "pink": "#ff1f9c", "boards": "#c83c00"}
CLOTH = ("denim", "mustard", "check", "cord")
UNDIES = (("white", "red"), ("sky", "white"), ("pink", "lime"), ("lime", "pink"))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    leg = (np.abs(x) > 0.68) & (np.abs(z) > 0.68)
    right = np.abs(x) > 0.85  # the outer leg of each pair
    side = np.where(np.abs(z) >= np.abs(x), x, z)
    front = z > 0.68
    ridge = at.run % 2 == 0
    square = ((y * 3.5) % 1 < 0.5) ^ right
    seam = np.abs((y * 2.0) % 1 - 0.5) < 0.40
    weave = np.stack((np.where(seam, 1.0, 0.25), np.ones(cube.n), np.where(square, 1.0, 0.12), np.where(ridge, 1.0, 0.15)))
    spots = ((y * 4.2 + 0.5 * right) % 1) < 0.5
    return {"hero": Hero("stab", 330, 1100), "score": Score(fade=False), "y": y, "leg": leg, "right": right,
            "side": side, "front": front, "which": at.quarter, "weave": weave.astype(np.float32), "spots": spots,
            "where": np.where(front, 1.0, 0.30).astype(np.float32),
            "top": 0.95, "fall": 0.0, "loose": 0.0, "weight": 0.0, "turn": 0.0, "since": 9.0, "belt": 0.0,
            "at": 0.0, "jump": 0.0, "knock": 0.0, "n": 0, "down": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = min(1.0, 0.12 + 3 * f.energy)
    storm, drive = s.storm, s.drive
    where = st["where"]
    if f.discontinuity:
        st["top"], st["fall"], st["down"] = 0.95, 0.0, False

    # --- up or down? ---
    chorus = storm > 0.7
    n = ear.beats % 32 if s.since > 900 else int(s.since) % 32
    want = chorus and not (n >= 28 and s.since > 20)
    if s.drop:
        st["top"], want = 0.95, True
    if want:
        st["fall"] += 9.0 * min(beats, 0.2)
        st["top"] -= st["fall"] * min(beats, 0.2)
        if st["top"] < -0.62:
            st["top"], st["fall"] = -0.62, -0.38 * st["fall"] if st["fall"] > 0.8 else 0.0
    else:
        if st["down"]:
            st["fall"] = 0.0
        if ear.beat and st["top"] < 0.9:
            st["fall"] = 0.42  # a good tug on every beat
        pull = min(st["fall"], beats * 2.2)
        st["fall"] -= pull
        st["top"] = min(0.95, st["top"] + pull - 0.05 * beats * (st["top"] < 0.9))
    st["down"] = want

    # --- the dance: weight from leg to leg, and round the ring ---
    if ear.beat:
        st["since"], st["n"] = 0.0, st["n"] + 1
        if st["n"] % (2 if chorus else 16) == 0:
            st["turn"] += 1
    st["since"] += beats
    foot = st["n"] % 2
    st["weight"] += (foot - st["weight"]) * (1 - np.exp(-beats / 0.10))
    on = np.where(st["right"], st["weight"], 1 - st["weight"]).astype(np.float32)  # 1 on the leg that's standing
    hop = 0.16 * (1 - on) * np.exp(-st["since"] / 0.5)
    yy = y - hop  # the free leg is lifted
    pair = (st["which"] + int(st["turn"])) % 4
    leg = st["leg"]
    sag = 0.10 * st["right"] * (st["top"] < 0.9)
    top = st["top"] - sag
    everyone = min(1.0, 0.35 + s.opened / 32)

    cloth = leg & (yy < top) & (yy > -1.0 + 0.8 * hop)
    paint = np.stack([c[k] for k in CLOTH])
    weave = st["weave"][pair, np.arange(len(y))]
    push = (0.10 + 0.66 * on) * (0.70 + 0.25 * ear.thump)
    rgb += paint[pair] * (cloth * weave * push * where * alive * np.where(st["front"], 1, everyone))[:, None]

    bare = leg & (yy >= top) & (top < 0.8)
    if top.min() < 0.8:
        shin = bare & (yy < 0.22)
        rgb += c["skin"] * (shin * (0.10 + 0.88 * on) * where * alive)[:, None]
        pants = bare & (yy >= 0.22) & (yy < 0.92)
        one, two = (np.stack([c[u[k]] for u in UNDIES]) for k in (0, 1))
        spot = st["spots"] ^ bool(st["n"] % 2)
        loud = (0.80 + 0.20 * ear.crack) * where * alive * pants
        rgb += np.where(spot[:, None], one[pair], two[pair]) * loud[:, None]
        # trousers in a heap: they spill along the floor by the boots
        heap = (y < -0.68) & ~leg & (np.abs(st["side"]) > 0.52 - 0.10 * ear.thump)
        rgb += paint[pair] * (heap * 0.8 * where * alive)[:, None]

    # --- boots on the boards: light runs in from both posts and meets on the next beat ---
    reach = 0.72 - 0.72 * min(1.0, st["since"])
    tang = np.abs(st["side"])
    board = (y < -0.68) & (np.abs(tang - reach) < 0.13 + 0.06 * ear.rumble)
    rgb += c["boards"] * (board * drive * where * alive * 1.1)[:, None]
    # the snare tightens every waistband
    band = leg & (np.abs(y - 0.86) < 0.09)
    rgb += c["white"] * (band * ear.crack * drive * 0.55 * where * alive)[:, None]

    if s.togo < 1 and not chorus:  # everybody holds their breath, and their belt
        rgb *= 0.3

    # --- knees knock with the riff ---
    st["knock"] *= np.exp(-beats / 0.30)
    if h.note:
        st["knock"] = 1.0
        st["at"] = -np.sign(st["at"] or 1.0) * (0.12 + 0.34 * h.pitch)
        st["jump"] = 1.0
    st["jump"] *= np.exp(-beats / 0.7)
    knee = leg & (np.abs(yy + 0.16) < 0.06 + 0.09 * st["knock"])
    rgb += c["brass"] * (knee * st["knock"] * where * alive * 0.9)[:, None]

    # --- the belt and its buckle, the riff itself ---
    st["belt"] += (st["at"] - st["belt"]) * (1 - np.exp(-beats / 0.09))
    rail = (y > 0.68) & ~leg
    gap = np.abs(st["side"] - np.where(st["front"], st["belt"], -st["belt"]))
    size = 0.24 + 0.12 * st["jump"]
    rgb[rail & (gap < size + 0.08)] = 0
    frame = rail & (gap < size) & (gap > size - 0.10)
    pin = rail & (gap < 0.035)
    glow = (0.50 + 0.90 * max(st["jump"], 0.5 * h.level)) * alive
    rgb += c["brass"] * ((frame | pin) * glow * where)[:, None]
    holes = rail & (gap >= size + 0.08) & ((tang * 5.0) % 1 < 0.45)
    rgb += c["cord"] * (holes * where * alive * (0.06 + 0.55 * ear.crack * drive))[:, None]

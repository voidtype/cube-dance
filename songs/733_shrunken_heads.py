"""A shelf of shrunken heads. A stitched bone-white head as big as the cube sits on one corner with
a blood-red cord round it. Every kick pulls the cord tighter and the head, stitches and all, gets
smaller, until it's a walnut in its corner. It stays there as a trophy and the next one is strung up.

The drop snaps the cord: red strands fly off and the walnut swells out past the frame in poison
green. From then on the synth stabs are the heads talking: each one shoves a head out as far as the
sound is open. First one green head, then two on opposite corners pushing each other's edge back
and forth, and from the second drop four of them that take turns to puff up. In the breakdown only
the row of trophies is left, and each note wakes one.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Shrunken Heads", "artist": "Wolfgang Gartner", "bpm": 128.0, "seconds": 246}
SWATCHES = {"bone": "#ffe3b8", "cord": "#c00010", "poison": "#5cff00", "bile": "#12c832"}
KNOBS = {"squeeze": Knob(1.0, 0.4, 1.6), "stitches": Knob(1.0, 0, 1.6), "puff": Knob(1.0, 0.5, 1.4)}
PADS = {"snap": Pad("fire", "poison"), "cord": Pad("hold", "cord")}
SHELF = [3, 6, 0, 5, 7, 2, 4, 1]   # every other corner first, so the first four never touch
SMALL, BIG = 0.42, 2.75


def setup(cube):
    far = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32)
    return {"hero": Hero("stab"), "score": Score(), "far": far, "size": BIG, "goal": BIG, "which": 0, "pulls": 0,
            "kept": np.zeros(8, np.float32), "pull": 0.0, "wake": np.zeros(8, np.float32), "puffs": np.full(8, SMALL, np.float32),
            "turn": 0, "snap": 99.0, "push": 0.5, "talk": 0.0, "loose": 0.0}


def head(rgb, d, size, skin, inner, level, stitch, thick=0.17):
    """A hard bright rim, and stitches inside that scale with the head."""
    rim = np.clip(2 - 2 * np.abs(d - size) / thick, 0, 1)
    within = d < size
    seam = ((d / size * 6.5) % 1 < 0.42) * within * stitch
    rgb += (rim * level)[:, None] * skin + (seam * level * (1 - rim))[:, None] * inner


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, far = st["hero"], st["far"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda rate: 1 - np.exp(-beats * rate)
    if f.discontinuity:
        st.update(size=BIG, goal=BIG, which=0, pulls=0, snap=99.0)
        st["kept"][:] = 0
        st["puffs"][:] = SMALL
    st["snap"] += beats
    st["pull"] *= np.exp(-beats * 2.2)
    st["talk"] = 1.0 if h.note else st["talk"] * np.exp(-beats * 2.0)
    st["wake"] *= np.exp(-beats * 0.6)
    if s.drop or f.pad["snap"].pressed:
        st["snap"], st["size"] = 0.0, SMALL
        st["kept"][:] = 0
        st["puffs"][:] = SMALL
    here = SHELF[st["which"] % 8]
    loud = 0.30 + 0.35 * min(1.0, 1.6 * f.energy)
    still = s.calm > 6
    raging = (s.storm > 0.5 and s.drops > 0) or st["snap"] < 16

    if st["snap"] < 3.5:
        # --- the cord snaps -------------------------------------------------------------
        t = st["snap"]
        size = SMALL + 4.6 * (1 - np.exp(-1.1 * t))
        d = far[:, here]
        fade = np.clip((3.5 - t) / 1.0, 0, 1)
        head(rgb, d, size, c["poison"], c["poison"], fade, 0.85, 0.5)
        for i in range(3):           # strands of cord thrown ahead of it
            strand = np.abs(d - (SMALL + 0.5 + (2.6 + 0.9 * i) * t)) < 0.07
            rgb += (strand * fade)[:, None] * c["cord"]
        st["kept"][here] = 0
        st["goal"] = st["size"] = BIG
        st["pulls"] = 0
    elif raging and not still:
        # --- the heads talk --------------------------------------------------------------
        act = min(s.drops, 4)
        wide = np.clip(0.35 + 0.65 * h.pitch, 0, 1) * k["puff"]
        if act >= 2 and s.scene % 2 == 0:
            # four heads: each stab puffs up the next, the rest shrivel
            if h.note:
                st["turn"] += 1
                st["puffs"][st["turn"] % 4] = 1.1 + 1.15 * wide
            st["puffs"] += (SMALL + 0.06 * ear.thump - st["puffs"]) * ease(0.55)
            for j in range(4):
                one = float(st["puffs"][j])
                awake = np.clip((one - SMALL) / 0.5, 0, 1)
                tone = c["poison"] if (j + act) % 2 else c["bone"]
                head(rgb, far[:, SHELF[(j + 4 * (act == 3)) % 8]], one, tone, c["bile"] if (j + act) % 2 else c["cord"],
                     0.45 + 0.55 * awake, 0.8 * awake * k["stitches"])
        elif s.scene % 2:
            # two heads on opposite corners shove the edge between them
            if h.note:
                st["turn"] += 1
            side = 1 if st["turn"] % 2 else -1
            st["push"] += (0.5 + side * (0.08 + 0.20 * wide * h.level) - st["push"]) * ease(5)
            a = 4.35 * st["push"]
            other = here ^ 7
            head(rgb, far[:, here], a, c["poison"], c["bile"], 1.0, 0.9 * k["stitches"], 0.28)
            head(rgb, far[:, other], 4.35 - a, c["bone"], c["cord"], 0.95, 1.0 * k["stitches"], 0.28)
        else:
            # one green head, choking and swelling
            goal = 1.2 + 2.3 * wide * h.level
            st["push"] = 0.5
            st["loose"] += (goal - st["loose"]) * ease(6 if goal > st["loose"] else 1.8)
            d = far[:, here]
            head(rgb, d, st["loose"], c["poison"], c["bile"], 1.0, 1.0 * k["stitches"], 0.34)
            rope = (d > st["loose"] + 0.2) * (np.abs(d - 3.45 + 0.35 * ear.thump) < 0.10)
            rgb += (rope * 0.8)[:, None] * c["cord"]
    elif still:
        # --- the shelf at night -----------------------------------------------------------
        if h.note:
            st["turn"] += 1
            st["wake"][SHELF[st["turn"] % 8]] = 1.0
        for j in range(8):
            w = float(st["wake"][j])
            if w > 0.03 or j == here:
                head(rgb, far[:, j], SMALL + 0.65 * w * h.level, c["bone"], c["cord"], max(w, 0.18), 0.6 * w)
        st["goal"] = st["size"] = BIG
        st["pulls"] = 0
    else:
        # --- strung up: a pull on every kick ----------------------------------------------
        if ear.beat and (ear.thump > 0.3 or ear.rumble > 0.3) or ear.kick and not a_beat(f):
            st["pull"] = 1.0
            st["pulls"] += 1
            st["goal"] = max(SMALL, st["goal"] * 0.88 ** k["squeeze"])
            if st["pulls"] > 16:
                st["kept"][here] = 1.0
                st["which"] = (st["which"] + 1) % 8
                here = SHELF[st["which"]]
                st["kept"][here] = 0
                st["goal"], st["pulls"] = BIG, 0
                st["size"] = SMALL
        st["size"] += (st["goal"] - st["size"]) * ease(7)
        size = st["size"] * (1 + 0.05 * h.level * h.shine)
        d = far[:, here]
        head(rgb, d, size, c["bone"], c["bone"], loud, (0.20 + 0.45 * h.level) * k["stitches"], 0.16)
        gap = 0.10 + 0.32 * (1 - st["pull"]) * min(1.0, size)
        rope = np.zeros(len(d), np.float32)
        for i in range(2):
            rope += np.abs(d - size - 0.12 - gap * (i + 1)) < 0.055
        rgb += (rope * (0.55 + 0.45 * st["pull"]) * loud)[:, None] * c["cord"]
    if not raging or still:
        for j in np.flatnonzero(st["kept"]):   # trophies
            if j != here:
                lamp = 0.30 + 0.35 * h.level * (j % 2 == st["pulls"] % 2)
                head(rgb, far[:, j], SMALL, c["bone"], c["cord"], lamp * loud, 0.6, 0.12)
    if f.pad["cord"].active:
        rgb *= 0.4
        rgb += (np.abs(far[:, here] - 1.0 - 0.5 * ear.thump) < 0.12)[:, None] * c["cord"]
    rgb *= min(s.light, 1.0) if st["snap"] > 0.5 else 1.0


def a_beat(f):
    return getattr(f.audio, "beat_confidence", 0.0) > 0.4

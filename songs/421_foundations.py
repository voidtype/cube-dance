"""Piledriving. One post at a time, a square steel hammer drops on a concrete-grey footing, and each heavy hit
drives the footing lower until it's home and the rig moves to the next post. The drums do the work: a kick is a
blow, a snare rings the steel. In the breakdown the hammers hang from the roof and drip dust. At the drop all four
strike rock together and acid-white cracks tear along the floor between their feet; the bass forces the cracks
wider with every growl. Later scenes strike in opposite pairs, and after the second drop the cracks climb the posts
and meet across the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Foundations", "artist": "Mefjus/Noisia", "bpm": 172, "seconds": 234}
SWATCHES = {"steel": "#7f9fc4", "concrete": "#8d8578", "acid": "#e9ffa0", "spark": "#ff6a1a"}
ORDER = np.arange(4)


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    # The crack: along each rail it hops between the rail's strips, with short gaps where it jumps
    rail = np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)  # the way each floor rail runs
    cell = ((rail + 1) * 5.5).astype(int).clip(0, 10)
    side = (np.abs(at.x) > np.abs(at.z)) * 2 + ((np.where(np.abs(at.x) > np.abs(at.z), at.x, at.z)) > 0)
    outer = np.maximum(np.abs(at.x), np.abs(at.z)) > 0.93
    pick = rng.integers(0, 2, (4, 11))[side, cell].astype(bool)
    high = np.abs(at.y) > 0.93
    rung = ((at.y + 1) * 6).astype(int).clip(0, 11)
    pick_up = rng.integers(0, 2, (4, 12))[at.quarter, rung].astype(bool)
    sx = np.abs(at.x) > 0.93
    column = np.minimum(np.abs(at.x), np.abs(at.z)) > 0.55
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "column": column,
            "outer": outer & high, "line": (pick == high) | (outer & high & (cell % 3 == 0)),
            "climb": column & (pick_up == sx), "reach": 1 - np.abs(rail),
            "floor": at.y < -0.80, "roof": at.y > 0.80,
            "foot": np.full(4, 0.35), "hammer": np.full(4, 9.0), "ring": np.zeros(4), "post": 0,
            "beats": 0, "crack": 0.0, "wide": 0.0, "dust": 0.0, "done": 0.0, "wait": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    ear, storm = s.ear, s.storm
    q = g.quarter
    if f.discontinuity:
        st["hammer"][:], st["foot"][:], st["crack"], st["done"] = 9.0, 0.35, 0.0, 0.0
    st["hammer"] += beats
    st["wait"] += beats
    st["ring"] *= np.exp(-beats / 0.5)
    st["dust"] += beats

    # --- who strikes ----------------------------------------------------------------
    raging = storm > 0.5
    if s.drop:
        st["hammer"][:], st["foot"][:], st["ring"][:] = 0.0, -0.9, 1.0
        st["crack"], st["beats"], st["wait"] = 0.4, 0, 0.0
    elif raging:
        st["foot"] += (-0.9 - st["foot"]) * min(1.0, beats)
        if ear.beat:
            st["beats"] += 1
            if st["beats"] % 2 == 0:
                pairs = s.scene % 2 == 1
                strike = ORDER % 2 == st["beats"] // 2 % 2 if pairs else ORDER >= 0
                st["hammer"][strike], st["ring"][strike] = 0.0, 0.8
                if st["beats"] % 16 == 0 and s.drops < 2 and s.scene < 2:
                    st["crack"] = 0.0  # fresh rock
    elif (ear.kick or ear.beat) and st["wait"] > 1.4 and s.drive > 0.15:
        p = st["post"]
        if st["foot"][p] < -0.8:  # home: on to the next post
            st["post"] = p = (p + 1) % 4
            st["foot"][p] = 0.55
        st["foot"][p] = max(-0.9, st["foot"][p] - 0.30)
        st["hammer"][p], st["ring"][p], st["wait"] = 0.0, 1.0, 0.0
    if ear.snap:
        st["ring"][st["post"]] = max(st["ring"][st["post"]], 0.6)

    # --- footings and hammers ---------------------------------------------------------
    resting = s.drive < 0.3 and not raging
    alone = np.zeros(4)
    alone[st["post"]] = 1.0
    age = st["hammer"]
    lift = np.clip((age - 0.45) / 1.0, 0, 1)
    lift = lift * lift * (3 - 2 * lift)
    foot = st["foot"][q]
    top = 0.86
    ground = st["foot"] + 0.34
    height = (ground + (top - ground) * lift)[q]
    present = np.ones(4) if raging or resting else alone
    shown = present[q] * st["column"]
    old = st["column"] * (0.22 + 0.5 * st["ring"][q])
    slab = inside(np.abs(g.y - foot) - 0.10, 0.02) * np.where(present[q] > 0, 0.75 + 0.25 * st["ring"][q], old)
    rgb += (slab * st["column"] * (0.4 if resting else 1.0))[:, None] * c["concrete"]
    block = inside(np.abs(g.y - height) - 0.24, 0.02)
    fall = np.exp(-age / 0.22)[q] * (g.y > height)  # the streak it came down
    glow = 0.4 if resting else 1.0
    rgb += (shown * np.maximum(block * glow, 0.7 * fall))[:, None] * c["steel"]
    # Sparks: a short hot collar where steel met concrete
    collar = inside(np.abs(g.y - foot - 0.12) - 0.05, 0.02) * np.exp(-age / 0.35)[q]
    rgb += (shown * collar)[:, None] * c["spark"]
    if resting:
        grit = (g.y * 1.5 + st["dust"] * 0.12 + g.lane) % 1 < 0.05
        rgb += (st["column"] * grit * (g.y < height) * 0.35)[:, None] * c["concrete"]
    rgb *= s.light * (1 - 0.35 * h.level * raging)

    # --- the hero: the cracks, forced open by the bass ----------------------------------
    if raging:
        st["crack"] = min(5.0, st["crack"] + beats * (1.6 if st["crack"] < 1.1 else 0.7 if s.drops >= 2 or s.scene >= 2 else 0.4) * (0.5 + h.level))
        st["wide"] += (h.level - st["wide"]) * (1 - np.exp(-f.dt / 0.05))
        wide, crack = st["wide"], st["crack"]
        reach = g.arm if s.scene % 2 else st["reach"]
        climbs = s.drops >= 2 or s.scene >= 2  # up the posts and over the roof, then again from the feet
        behind = 1.15 if climbs else 9.0  # a climbing crack closes up again behind its tip
        if climbs and crack > 3.3 + behind:
            st["crack"] = 0.0
        split = np.where(st["line"], 1.0, np.clip((wide - 0.55) * 2.2, 0, 1) * (g.lane > 0.5))
        way = np.where(st["floor"] & ~st["column"], reach, 9.0)
        if climbs:
            way = np.where(st["climb"], 1.0 + 0.5 * (g.y + 1), way)
            way = np.where(st["roof"] & ~st["column"], 2.0 + reach, way)
            split = np.where(st["climb"], 1.0, split)
        gone = crack - way
        tip = np.clip(1 - np.abs(gone) / 0.18, 0, 1)
        light = (gone > 0) * (gone < behind) * split * (0.50 + 0.60 * wide + 0.5 * tip)
        rgb += (np.minimum(light, 1) * s.hero_light)[:, None] * c["acid"]
    elif h.level > 0.05:
        # Before the drop there's only a hairline at the foot being driven
        hair = st["floor"] & ~st["column"] & st["line"] & (q == st["post"]) & (st["reach"] < 0.55 * h.level)
        rgb += (hair * 0.6 * h.level * s.hero_light)[:, None] * c["acid"]

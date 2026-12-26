"""The wake of a boat that has already gone.

A stern light burns in one top front corner. Each sung note sends two pale lines out from it, one down the post
and one along the roof, an open V that spreads and softens on navy water while the light itself dwindles to a pin.
The drop is the wake reaching the harbour wall in the opposite corner and coming back: the wall flares gold on
the kick and throws thick gold fronts home, the snare sends pale ones out to meet them, and they flare where they
cross. Later the crossing sets into a lattice, two boats pass with their wakes fanned behind them, and the harbour
lamps shake in the water. The second time the lamps are coral and a wake runs from both top corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Loved You So", "artist": "High Contrast", "bpm": 174.0, "seconds": 224}
SWATCHES = {"navy": "#0a2a9a", "pale": "#a9cdff", "gold": "#ffac38", "coral": "#ff6a4a", "stern": "#ff3a1a"}


def setup(cube):
    at = Place(cube)
    deep = 0.7 * np.clip((0.7 - at.z) / 1.4, 0, 1)  # the back of the cube is further over the water
    out = (at.x + 1 + 1 - at.y) / 2
    return {
        "hero": Hero("voice", 280, 1100), "score": Score(), "at": at,
        "out": (out + deep).astype(np.float32),            # from the stern light, 0 to 2 in front
        "home": (2 - out + deep).astype(np.float32),       # from the harbour wall
        "other": ((1 - at.x + 1 - at.y) / 2 + deep).astype(np.float32),  # from the other top corner
        "face": (0.20 + 0.80 * np.clip(0.5 + 0.8 * at.z, 0, 1)).astype(np.float32),
        "flat": ~at.post & ~at.corner,
        "sung": [], "sent": [], "back": [], "tide": 0.0, "lattice": 0.0, "push": 0.0, "boat": 0.0,
        "pin": 1.0, "wall": 0.0, "lamp": 0.0, "rest": 9.0,
    }


def crest(far, went, width, soft):
    """A line of light that has travelled this far: a hard side in front and a long soft one behind."""
    d = went - far
    return np.where(d < 0, np.clip(1 + d * 30, 0, 1), np.clip(1 - (d - width) / soft, 0, 1))


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    out, home, face = st["out"], st["home"], st["face"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        for name in ("sung", "sent", "back"):
            st[name].clear()
        st["pin"] = 1.0
    storm = s.drops > 0 and s.storm > 0.6
    second = s.drops >= 2
    scene = ((2, 1, 3, 0) if second else (0, 1, 2, 3))[s.scene % 4] if storm else -1
    warm = c["coral"] if second else c["gold"]
    sway = s.drive * (1.0 if storm else 0.55)

    st["wall"] = 1.0 if ear.kick else st["wall"] * np.exp(-beats / 0.7)
    st["lamp"] = 1.0 if ear.snap else st["lamp"] * np.exp(-beats / 0.6)
    st["push"] = 1.0 if ear.kick else st["push"] * np.exp(-beats / 0.5)
    st["tide"] += beats * (0.05 + 0.10 * sway + 0.12 * st["push"] * sway)

    # --- the water: long navy swells sliding away from the boat --------------------------
    swell = (out * 1.5 - st["tide"]) % 1.0
    water = np.clip((0.13 + 0.14 * ear.rumble - np.abs(swell - 0.5)) * 9, 0, 1)
    rgb += c["navy"] * (water * face * alive * (0.42 if not storm else 0.30) * (0.8 + 0.5 * ear.rumble))[:, None]

    # --- crests in flight -----------------------------------------------------------------
    if storm and scene in (0, 3) or not storm and s.drive > 0.5:
        if ear.kick and storm:
            st["back"] = st["back"][-2:] + [0.0]
        if ear.snap:
            st["sent"] = st["sent"][-2:] + [0.0]
    if s.drop:  # the wake lands: the first gold is already well on its way
        st["back"], st["sent"], st["sung"] = [0.35, 0.95], [0.6], []
    for name, speed in (("sent", 0.62), ("back", 0.80)):
        st[name] = [w + beats * speed for w in st[name] if w < 3.2]
    if storm and scene in (0, 3):
        big = 1.0 if scene == 0 else 0.5
        gold = np.zeros(len(out), np.float32)
        for w in st["back"]:
            np.maximum(gold, crest(home, w, 0.18 + 0.05 * w, 0.08 + 0.05 * w) * (1 - 0.22 * w), out=gold)
        pale = np.zeros(len(out), np.float32)
        for w in st["sent"]:
            np.maximum(pale, crest(out, w, 0.07, 0.05 + 0.05 * w) * (1 - 0.22 * w), out=pale)
            if second:
                np.maximum(pale, crest(st["other"], w, 0.07, 0.05 + 0.05 * w) * (1 - 0.22 * w), out=pale)
        meet = np.minimum(gold, pale)
        rgb *= (1 - np.maximum(gold, pale))[:, None]
        rgb += warm * (gold * face * alive * big)[:, None] + c["pale"] * ((pale * 0.6 + meet) * face * alive * big)[:, None]
        if scene == 0:  # the wall itself: the corner and what it leans on
            wall = np.clip((0.34 + 0.40 * st["wall"] + 0.8 * np.exp(-s.since / 1.5) - home) * 14, 0, 1)
            rgb *= (1 - wall)[:, None]
            rgb += warm * (wall * alive * (0.45 + 0.75 * st["wall"]))[:, None]
    elif not storm:
        for w in st["sent"]:
            rgb += c["pale"] * (crest(out, w, 0.03, 0.03 + 0.05 * w) * np.clip(1 - w / 2.4, 0, 1) * face * alive * 0.55)[:, None]
        # With the drums in, the boat's engine knocks along the floor
        knock = (at.y < -0.7) * (np.abs(at.x) < 0.25 + 0.6 * st["push"])
        rgb += c["navy"] * (knock * face * st["push"] * s.drive * alive * 1.2)[:, None]

    if scene == 1:  # the crossing sets into a lattice
        st["lattice"] += beats * 0.16 + 0.30 * ear.kick
        one = np.abs((out * 2.0 - 0.5 * st["lattice"]) % 1.0 - 0.5) < 0.25 + 0.10 * st["push"]
        two = np.abs((home * 2.0 - 0.5 * st["lattice"] * (1.0 if not second else 1.5)) % 1.0 - 0.5) < 0.25 + 0.10 * st["lamp"]
        both = one & two
        rgb *= np.where(one | two, 0.15, 1.0)[:, None]
        rgb += warm * ((0.22 * (one ^ two) + (0.8 + 0.5 * st["push"]) * both) * face * alive)[:, None]
        rgb += c["pale"] * (both * st["lamp"] * 0.7 * face * alive)[:, None]
    elif scene == 2:  # two boats pass, one on the water and one on the roof, their wakes fanned out behind
        st["boat"] += beats / 8 + 0.02 * ear.kick
        for k, up in enumerate((-1.0, 1.0)):
            go = (st["boat"] + 0.5 * k) % 1.0
            where = -1.3 + 3.4 * go
            along = at.x * (1 if k == 0 else -1)
            height = np.abs(at.y - up)
            q = 0.95 * (where - along) - height  # above 0 is inside the V
            fan = (q > 0) & (q % 0.52 < 0.20 + 0.12 * st["push"])
            fade = np.clip(1.15 - 0.30 * q, 0.1, 1)
            tone = warm if k == 0 else c["pale"]
            rgb *= np.where(fan, 0.2, 1.0)[:, None]
            rgb += tone * (fan * fade * face * alive * (0.55 + 0.45 * (st["push"] if k == 0 else st["lamp"])))[:, None]
            hull = (np.abs(along - where) < 0.24) & (height < 0.25) & (at.z > 0)
            rgb[hull] = c["stern"] * alive
    elif scene == 3:  # harbour lamps, broken up by the water
        shake = np.sin(at.y * 9 + 3.2 * st["tide"] * 6.283) + 0.8 * np.sin(at.y * 17 - 9 * st["tide"] + 2 * at.x)
        lamp = at.post & (shake > 0.35 - 1.1 * st["push"])
        rgb *= np.where(lamp, 0.1, 1.0)[:, None]
        rgb += warm * (lamp * face * alive * (0.55 + 0.6 * st["push"]))[:, None]
        heads = at.corner & (at.y > 0)
        rgb += c["pale"] * (heads * face * alive * st["lamp"])[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the boat, and the singer ---------------------------------------------------------
    st["pin"] += ((0.12 if s.opened > 8 else 0.55) - st["pin"]) * (1 - np.exp(-beats / 40))
    size = 0.06 + 0.30 * st["pin"] + 0.10 * h.level
    light = np.clip((size - out) * 30, 0, 1)
    rgb *= (1 - light)[:, None]
    rgb += c["stern"] * (light * alive * s.hero_light * (0.6 + 0.6 * h.level))[:, None]
    st["rest"] += beats
    if h.note and st["rest"] > 1.4:  # one V a phrase of sound, so the lines stay lines
        st["rest"] = 0.0
        st["sung"] = st["sung"][-3:] + [0.0]
    st["sung"] = [w + beats * (0.42 if storm else 0.24) for w in st["sung"] if w < 2.6]
    for w in st["sung"]:
        line = crest(out, w, 0.05 + 0.02 * w, 0.03 + 0.13 * w)
        if second:
            line = np.maximum(line, crest(st["other"], w, 0.05 + 0.02 * w, 0.03 + 0.13 * w))
        rgb += c["pale"] * (line * np.clip(1.1 - 0.42 * w, 0, 1) * face * alive * s.hero_light * 0.95)[:, None]

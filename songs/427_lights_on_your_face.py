"""Someone's face in the dark, lit by cars going past.

There's a face on every side of the cube, but you never see it whole. A pair of amber headlights slides
round in the black, slow, then quick as it goes by, and the frame only shows where the light catches it:
a brow, a cheekbone, the edge of a jaw, a chin. Then it's gone, and two small red tail lights follow.
Each clear note warms whatever is caught. In the drop the car stops: its beams burn one post solid and
the faces tear into slivers of white, mint and coral that slip out of line, a few at a time, with every
hit. The next time round the car spins instead, and the slivers are dragged round the frame in strips.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The lights on your face. - DROELOE Remix", "artist": "The Caracal Project/DROELOE",
        "bpm": 175, "seconds": 208}
SWATCHES = {"amber": "#ff9a2e", "beam": "#ffe2ae", "tail": "#ff0c08", "white": "#f6faff",
            "mint": "#52ffb8", "coral": "#ff4b3e"}
KNOBS = {"tear": Knob(1.0, 0.0, 2.0), "traffic": Knob(1.0, 0.3, 2.0)}
PADS = {"stop": Pad("fire", "beam"), "full beam": Pad("hold", "amber")}
ROW = 0.16  # how deep a sliver is


def features(up, u, post):
    """The parts of a face that stick out far enough to catch the light. ``u`` runs -1 to 1 across a side."""
    side = np.abs(u)
    brow = ~post & (up > 0.85) & (side > 0.16) & (side < 0.66)
    chin = ~post & (up < -0.85) & (side < 0.34)
    cheek = post & (up > 0.02) & (up < 0.52)
    jaw = post & (up > -0.80) & (up < -0.42)
    temple = post & (up > 0.84)
    return brow * 1.0 + chin * 0.95 + cheek * 1.0 + jaw * 0.6 + temple * 0.45


def setup(cube):
    at = Place(cube)
    turn = at.around * 4                              # 0-4, whole numbers in the middle of a side
    side = np.round(turn).astype(int) % 4
    flat = np.where(side % 2 == 0, at.z, at.x)        # across that side
    post = at.post | at.corner
    # Slivers: posts are cut across, rails are cut along their length
    row = np.where(post, np.floor((at.y + 1.05) / ROW), np.floor((flat + 1.05) / ROW) + 14).astype(int)
    level = np.where(at.y > 0, 1, 0)
    corner = at.near
    piece = np.where(post, corner % 8 * 28 + row, 224 + (side * 2 + level) * 28 + row)
    names, piece = np.unique(piece, return_inverse=True)
    many, rng = len(names), cube.rng
    return {"hero": Hero("lead", 400, 1000), "score": Score(), "at": at, "flat": flat.astype(np.float32), "post": post,
            "turn": turn.astype(np.float32), "face": features(at.y, flat, post).astype(np.float32),
            "piece": piece, "many": many, "slip": np.zeros(many), "to": np.zeros(many), "show": np.zeros(many),
            "tone": rng.choice(3, many, p=[0.4, 0.3, 0.3]), "drift": rng.uniform(-1, 1, many),
            "car": 0.6, "wait": 0.0, "stops": 0, "parked": 0.5, "shock": 0.0, "catch": 0.0, "clock": 0.0}


def around(turn, place):
    """How far round from a place, in sides, signed."""
    return (turn - place + 2) % 4 - 2


def render(f, rgb):
    st, c, rng, at = f.state, f.colour, f.cube.rng, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 0.5 + 2 * f.energy)
    if f.discontinuity:
        st["show"][:] = 0
        st["shock"] = 0.0
    st["clock"] += beats
    st["wait"] += beats
    storm = s.storm if s.drops else 0.0
    stop = s.drop or f.pad["stop"].pressed
    st["shock"] = 1.0 if stop else st["shock"] * np.exp(-beats / 2)
    st["stops"] += s.drop
    if h.note:
        st["catch"] = 1.0
    st["catch"] *= np.exp(-beats / 0.9)
    spin = st["stops"] > 0 and st["stops"] % 2 == 0
    face, turn, post, piece = st["face"], st["turn"], st["post"], st["piece"]

    # --- passing cars -----------------------------------------------------------------
    way = -1 if f.reverse else 1
    if storm < 0.5:
        # Slow at the corners of your eye, quick as it goes by
        near = 0.5 + 0.5 * np.cos(2 * np.pi * st["car"])
        st["car"] = (st["car"] + way * beats * f.knob["traffic"] * (0.10 + 0.24 * near)) % 4
    else:
        st["parked"] = (0.5 + s.scene + (st["stops"] % 4)) % 4
        slew = around(st["parked"], st["car"])
        st["car"] = (st["car"] + slew * (1 - np.exp(-beats / 0.25))) % 4
    calm = 1 - storm
    if calm > 0.02:
        for k in (0, 2):  # one on this side, one on the far side
            off = around(turn, st["car"] + k)
            two = np.exp(-np.square((np.abs(off) - 0.13) / 0.085))
            wide = np.clip(1 - np.abs(off) / 0.62, 0, 1)
            wash = 0.10 * two + 0.06 * wide
            caught = face * np.clip(two + 0.9 * wide**1.2, 0, 1) * (0.72 + 0.5 * st["catch"] * s.hero_light)
            hot = np.clip(two * (0.3 + 0.7 * st["catch"]), 0, 1)[:, None]
            tone = c["amber"] + (c["beam"] - c["amber"]) * hot
            rgb += tone * ((wash + caught) * alive * calm)[:, None]
            # and the tail lights, low down, once it has gone
            back = around(turn, st["car"] + k - way * 0.95)
            red = (np.abs(np.abs(back) - 0.10) < 0.045) & (np.abs(at.y + 0.96) < 0.12)
            rgb[red] += c["tail"] * (0.9 * alive * calm)

    # --- the car has stopped ------------------------------------------------------------
    if storm > 0.02 or st["show"].max() > 0.05:
        hit = storm > 0.3 and (s.ear.beat or h.note) and st["wait"] > 0.7
        if stop or hit:
            st["wait"] = 0.0
            some = rng.random(st["many"]) < (1.0 if stop else 0.34)
            count = int(some.sum())
            st["show"][some] = rng.random(count) < (0.8 if stop else 0.62)
            st["to"][some] = rng.uniform(-0.42, 0.42, count) * (rng.random(count) < 0.7) * f.knob["tear"]
            st["tone"][some] = rng.choice(3, count, p=[0.2, 0.25, 0.55] if spin else [0.45, 0.33, 0.22])
        st["slip"] += (st["to"] - st["slip"]) * (1 - np.exp(-beats / 0.12))
        if storm < 0.3:
            st["show"] *= np.exp(-beats / 2)
        slip = st["slip"][piece].astype(np.float32)
        if spin:  # each strip is dragged along at its own speed
            pull = (st["drift"][piece] * 0.35 + 0.25) * st["clock"] * 0.5
            slip = slip + (pull + 1) % 2 - 1
        up = np.where(post, (at.y + slip + 1) % 2 - 1, at.y)
        u = np.where(post, st["flat"], (st["flat"] + slip + 1) % 2 - 1)
        torn = features(up, u, post) > 0.4
        glow = torn * st["show"][piece] * (0.62 + 0.38 * s.ear.thump + 0.3 * h.level)
        tones = np.stack([c["white"], c["mint"], c["coral"]])
        rgb += tones[st["tone"][piece]] * (glow * storm * 1.05)[:, None]
        # Full beam on one post, twin bars with a hard side
        off = around(turn, st["car"])
        beam = (np.abs(np.abs(off) - 0.06) < 0.04 + 0.05 * st["shock"]) & post
        rgb[beam] = c["beam"] * (storm * (0.75 + 0.3 * s.ear.thump + 0.4 * st["shock"]))
    if f.pad["full beam"].held:
        rgb += c["amber"] * (face * 0.8)[:, None]
    rgb *= s.light
    f.light("stop", c["beam"], 0.2 + 0.8 * storm)

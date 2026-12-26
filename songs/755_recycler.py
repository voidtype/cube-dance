"""A machine that eats its own parts. Loose bars of light lie about the frame. Two toothed jaws of steel blue close from
opposite faces, one ratchet click a beat, and whatever is between them is crushed to four bricks, then two, then one
dense bale of lime. The bale is shoved into a corner, tipped up and rattled by the drums, then spat out again.

At the drop the bale bursts and its bars run out through the frame. They are bolted back in a new crossing order:
lime bars with steel ends that shunt round the corners in turns, and their teeth open and shut with the growl of
the bass. Every other scene the jaws come back and bite across the cube on the snares. From the second drop on the
bars run on a second belt the other way, and only turn lime where they pass through the crusher.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Recycler", "artist": "Break", "bpm": 174, "seconds": 331}
SWATCHES = {"steel": "#2f6fe0", "plate": "#9cc4ff", "lime": "#96ff00", "acid": "#e4ff6a"}
KNOBS = {"teeth": Knob(1.0, 0, 1.5), "speed": Knob(1.0, 0.5, 2.0)}
PADS = {"burst": Pad("fire", "lime"), "bite": Pad("fire", "steel")}
LONG = 0.72  # a bar's length in edges
# Two belts, each a closed walk of corners that crosses over itself
BELTS = ((0, 1, 3, 7, 5, 4, 6, 2), (5, 1, 0, 4, 6, 7, 3, 2, 6, 4))


def ease(w):
    """Hydraulic: a hard start and a dead stop."""
    w = min(1.0, max(0.0, w))
    return 1 - (1 - w) ** 3


def setup(cube):
    at, p = Place(cube), cube.xyz
    belts = []
    for walk in BELTS:
        legs = [cube.route(a, b) for a, b in zip(walk, walk[1:] + walk[:1]) if (a ^ b) in (1, 2, 4)]
        belts.append(legs)
    # Every edge cut into five pieces, some of them left lying about
    piece = np.digitize(p, (-0.8, -0.27, 0.27, 0.8)) @ np.array([25, 5, 1])
    loose = cube.rng.random((6, 125)).astype(np.float32)
    stretch = p.sum(axis=1) + 0.0
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "belts": belts, "piece": piece, "loose": loose,
            "tooth": ((stretch * 5.2) % 1.0).astype(np.float32), "count": 0, "since": 9.0, "cycle": 0, "start": 0,
            "bite": 9.0, "axis": 0, "burst": 9.0, "home": np.array([1.0, -1.0, 1.0]), "belt": [0.0, 0.0],
            "far": np.zeros(cube.n, np.float32), "rattle": 0.0, "teeth": 0.5}


def render(f, rgb):
    st, c, h, g, p = f.state, f.colour, f.state["hero"], f.state["at"], f.cube.xyz
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    party = s.drops > 0 and s.storm > 0.5
    if f.discontinuity:
        st["burst"] = st["bite"] = 9.0
        st["start"] = st["count"]
    # The ratchet: one click a beat, or by itself when there's no beat to hear
    st["since"] += beats
    if s.ear.beat and st["since"] > 0.5 or st["since"] > 1.15:
        st["count"], st["since"] = st["count"] + 1, 0.0
    click = ease(st["since"] / 0.35)
    st["rattle"] = max(st["rattle"] * np.exp(-beats / 0.35), float(s.ear.snap or s.ear.kick))
    st["teeth"] += (0.30 + 0.45 * h.pitch - st["teeth"]) * (1 - np.exp(-beats / 0.12))
    fade = np.clip(1.4 - 2 * s.storm, 0, 1) if s.drops else 1.0

    # --- the crusher
    if fade > 0.01 and not (s.drops and s.since < 8):
        due = s.togo < 33
        turn = 32 - s.togo if due else (st["count"] - st["start"] - 1) % 32 + click
        turn = np.floor(turn) + ease((turn % 1) / 0.35) if due else turn
        if not due and turn < 0.05 and st["count"] - st["start"] > 2:
            st["start"], st["cycle"] = st["count"] - 1, st["cycle"] + 1
            st["home"] = np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, 1), (1, -1, 1)][st["cycle"] % 4], float)
        home = st["home"]
        px, py, pz = np.clip(turn / 11, 0, 1), np.clip((turn - 11) / 6, 0, 1), np.clip((turn - 17) / 5, 0, 1)
        tip = np.clip((turn - 22) / 3, 0, 1)
        out = 0.0 if due else np.clip(turn - 30.5, 0, 1)  # spat out again
        lump = max(0.0, (px + py + pz) / 3)
        inside_ = np.abs(p[:, 0]) < 1.42 - 1.06 * px
        if py > 0:
            inside_ = inside_ & (p[:, 1] * home[1] > -1.42 + 2.15 * py)
        if pz > 0:
            inside_ = inside_ & (p[:, 2] * home[2] > -1.42 + 2.15 * pz)
        if tip <= 0:
            here = st["loose"][st["cycle"] % 6][st["piece"]]
            packed = inside_ & (here < 0.26 + 0.9 * lump)
            level = 0.30 + 0.75 * lump**1.5 + 0.35 * s.ear.thump * s.drive * lump
            tone = c["steel"] + (c["lime"] - c["steel"]) * (here < 0.13 + 1.1 * lump)[:, None]
            rgb += tone * (packed * level * fade * (0.6 + 0.4 * (st["tooth"] > 0.25 * (1 - lump))))[:, None]
            # the jaws that are moving, with teeth
            shut = 1.42 - 1.06 * px
            if py <= 0:
                gap = np.abs(p[:, 0]) - shut
                moving = turn < 11
            elif pz <= 0:
                gap = -(p[:, 1] * home[1] + 1.42 - 2.15 * py)
                moving = True
            else:
                gap = -(p[:, 2] * home[2] + 1.42 - 2.15 * pz)
                moving = True
            jaw = (gap > -0.03) & (gap < 0.34) & ((gap < 0.13) | (st["tooth"] > 0.5))
            rgb *= (1 - 0.85 * jaw)[:, None]
            rgb += (c["steel"] + (c["plate"] - c["steel"]) * (0.7 * np.exp(-3 * st["since"]))) * (jaw * (0.55 + 0.6 * (1 - st["since"]) * (st["since"] < 1) * moving) * fade)[:, None]
        else:  # one bale, shoved into the corner, up on its point and rattled
            shake = 0.10 * st["rattle"] * np.array([np.sin(9.1 * st["count"]), np.sin(5.3 * st["count"]), np.sin(7.7 * st["count"])])
            middle = home * [1.17 * tip, 1.14, 1.14] + shake * tip
            size = 0.40 + 0.05 * st["rattle"] * tip
            d = box(turned(p, 0.79 * tip + st["rattle"] * 0.35 * tip, 0.62 * tip, at=middle), size, size, size)
            bale = np.clip(0.5 - d * 30, 0, 1)
            crumbs = (d > 0) & (d < 0.15 + 0.9 * st["rattle"]) & (g.grain > 0.94)
            level = (0.85 + 0.4 * st["rattle"]) * (1 - out)
            rgb += (c["lime"] * (bale * level)[:, None] + c["plate"] * (crumbs * st["rattle"] * 0.8 * tip * (1 - out))[:, None]) * fade * max(s.hero_light, s.light)
            if out > 0:
                spill = np.abs(np.abs(p - middle).sum(axis=1) / 2.6 - 2.2 * out) < 0.16
                rgb += c["lime"] * (spill * 0.7 * (1 - out) * fade)[:, None]

    # --- after the drop: bars on their belts, shunting in turns
    if s.drop or f.pad["burst"].pressed:
        st["burst"] = 0.0
        st["far"][:] = np.abs(p - st["home"] * 1.3).sum(axis=1) / 2.6  # edges from the corner it was in
        st["belt"] = [0.0, 0.0]
    st["burst"] += beats
    show = np.clip(2 * s.storm - 0.6, 0, 1) if s.drops else 0.0
    growl = h.level * f.knob["teeth"]
    teeth = np.where(st["tooth"] < st["teeth"] + 0.35 * s.ear.thump, 1.0, 0.12)
    second = s.drops > 1
    crusher = s.scene % 2 == 1
    if show > 0.01:
        zone = None
        if second or crusher:  # a box that slides to and fro through the cube
            axis = (s.scene // 2) % 3
            mid = 0.95 * np.sin(s.since * np.pi / 8)
            zone = np.abs(p[:, axis] - mid) < 0.52
        for b, legs in enumerate(st["belts"][: 1 + second]):
            n, way = len(legs), 1 if b == 0 else -1
            for k in range(5 if not second else 4):
                # half of them move on the kick, the other half wait for the next beat
                mine = (st["count"] + k + b) // 2 + (click if (st["count"] + k + b) % 2 == 0 else 1.0) - 1
                head = (mine * way * 1.0 + k * n / (5 if not second else 4) + 0.81) % n
                for leg in (int(head), int(head - LONG) % n if head >= LONG else n - 1):
                    idx, along = legs[leg]
                    front = (head - leg + 1) % n - 1 if leg != n - 1 or head >= n - 1 else head + 1
                    behind = front - along
                    on = (behind > 0) & (behind < LONG)
                    cap = on & ((behind < 0.07) | (behind > LONG - 0.07))
                    if zone is None:
                        tone = np.broadcast_to(c["lime"], (len(idx), 3))
                    else:
                        tone = np.where(zone[idx][:, None], c["lime"], c["steel"])
                    rgb[idx] = np.maximum(rgb[idx], tone * (on * teeth[idx] * (0.80 + 0.6 * growl) * show)[:, None])
                    rgb[idx] = np.maximum(rgb[idx], c["plate"] * (cap * (0.6 + 0.4 * s.ear.thump) * show)[:, None])
                    if leg == (int(head - LONG) % n) and int(head) == leg:
                        break
        if crusher and s.ear.snap and st["bite"] > 1.5 or f.pad["bite"].pressed:
            st["bite"], st["axis"] = 0.0, (st["axis"] + 1) % 3
    st["bite"] += beats
    if st["bite"] < 1.4:  # the jaws slam from two faces and let go
        near = np.abs(p[:, st["axis"]])
        depth = 1.40 - 0.95 * (ease(st["bite"] / 0.25) if st["bite"] < 0.7 else 1 - ease((st["bite"] - 0.7) / 0.7))
        jaw = (near > depth) & ((near < depth + 0.14) | (st["tooth"] > 0.62))
        rgb *= (1 - 0.8 * jaw)[:, None]
        rgb += c["steel"] * (jaw * 1.3 * np.exp(-st["bite"] / 1.2))[:, None] + c["plate"] * (jaw * (near < depth + 0.14) * 0.6)[:, None]
    if st["burst"] < 4:  # the bale flying apart: chunks that run out along the frame
        front = 3.2 * ease(st["burst"] / 1.6) + 0.35
        chunk = st["loose"][s.drops % 6][st["piece"]]
        gone = st["far"] - front * (0.45 + 0.75 * chunk)
        fly = (np.abs(gone) < 0.20 + 0.25 * np.exp(-st["burst"])) & (chunk > 0.25)
        lit = fly * np.exp(-st["burst"] / 1.8)
        core = (st["far"] < 0.42) * np.exp(-st["burst"] / 0.8)
        rgb += (c["lime"] * lit[:, None] + c["acid"] * core[:, None]) * 1.2
    rgb *= s.light if s.togo > 9 or party else max(s.light, s.hero_light)
    f.light("burst", c["lime"], 0.3 + 0.7 * h.level)
    f.light("bite", c["steel"], 0.3 + 0.7 * st["rattle"])

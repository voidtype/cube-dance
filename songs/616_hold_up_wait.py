"""A traffic warden's palm. A flat orange slab shoves in through the front face and stops dead, and
red and cream lumps of light that were driving over the cube run into the back of it and queue up,
over the roof and down the back posts. Each word or stab shoves the palm in another notch.

The drop whips the palm off sideways and the whole queue tips over the front edge and falls down the
posts. From then on traffic runs for three beats, and on the fourth the palm slams back and everything
freezes where it is. Every eight bars the warden stands on another side. After the second drop he
uses both hands: the palm splits down the middle and claps shut like a pair of gates.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hold Up, Wait a Minute", "artist": "Cazztek", "bpm": 124, "seconds": 269}
SWATCHES = {"palm": "#ff6a00", "glow": "#ffb060", "brake": "#ff0a08", "cream": "#ffe2b0"}
LUMPS, GAP, STOP = 8, 0.185, 0.80


def _side(g, q, side):
    """The road seen from one side of the cube. ``q`` runs from the back (-1) to the palm (1)."""
    y = g["at"].y
    rail = (np.abs(y) > 0.85) & (np.abs(side) > 0.85)
    u = np.full(len(q), 99.0, np.float32)
    post = (np.abs(q) > 0.85) & (np.abs(side) > 0.85)
    u[post & (q < 0)] = ((y - 1) / 2)[post & (q < 0)]            # up the back posts, -1 to 0
    u[rail] = ((q + 1) / 2)[rail]                                # over the roof, and along the floor
    front = post & (q > 0) & (y < 0.86)
    u[front] = (1 + (1 - y) / 2)[front]                          # and down in front, 1 to 2
    cell = np.clip(((u + 1.2) * 300).astype(int), 0, 1023) + 1024 * (side > 0)
    floor = np.flatnonzero((q > 0.85) & (y < -0.85))             # where what falls lands
    return {"q": q, "side": side, "cell": cell, "floor": floor, "reach": np.abs(side[floor])}


def setup(cube):
    p = Place(cube)
    g = {"at": p, "hero": Hero("voice", 280, 1500), "score": Score()}
    x, z = p.x, p.z
    g["ways"] = [_side(g, z, x), _side(g, x, -z), _side(g, z, x), _side(g, -x, z)]
    # where each lump is on the road, for the left and the right lane, the first one in front
    g["u"] = np.stack([-0.2 - GAP * 1.6 * np.arange(LUMPS), -0.35 - GAP * 1.6 * np.arange(LUMPS)])
    g.update(v=np.zeros((2, LUMPS)), hit=np.zeros((2, LUMPS)), hue=np.tile(np.arange(LUMPS) % 3 == 1, (2, 1)),
             heap=np.zeros(2), away=0.0, shove=0.0, slam=0.0, way=0, waited=0.0)
    return g


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    fast = lambda t: 1 - np.exp(-beats / t)
    if f.discontinuity:
        g["u"][:] = -0.2 - GAP * 1.6 * np.arange(LUMPS)
        g["v"][:] = 0
    running = s.storm > 0.5
    beat = (ear.beats - s._began) % 4 if running else ear.beats % 64
    # --- the palm: up, or whipped away -----------------------------------------
    shut = beat == 3 if running and s.since > 3 else not running and not (s.drive > 0.5 and beat >= 60)
    if s.drop:
        g["slam"], g["waited"] = 0.0, 0.0
    if g["away"] > 0.5 and shut and ear.beat:
        g["slam"] = 1.0
    if s.scene % 4 != g["way"] and g["away"] > 0.9 and running:
        g["way"] = s.scene % 4
    g["away"] += ((0.0 if shut else 1.0) - g["away"]) * fast(0.05 if shut else 0.16)
    if h.note and g["shove"] < 0.3:
        g["shove"] = 1.0
    g["shove"] *= np.exp(-beats / 0.45)
    g["slam"] *= np.exp(-beats / 0.6)
    w = g["ways"][g["way"]]
    edge = STOP - 0.42 * g["shove"] - 0.12 * g["slam"]           # the face of the palm, in q
    # --- the traffic -----------------------------------------------------------
    u, v = g["u"], g["v"]
    block = (edge + 1) / 2 - 0.09
    held = g["away"] < 0.5
    pace = (1.05 if running else 0.42) * (0.25 + 0.75 * s.drive)  # edges a beat
    want = np.where(u > 1.0, pace * 1.7, pace)
    v += (want - v) * fast(0.22)
    if running and shut:
        v[:] = 0                                                 # everything stops dead
    u += v * beats
    g["hit"] *= np.exp(-beats / 0.5)
    if held:
        for lane in range(2):
            order = np.argsort(-u[lane])
            wall = block
            for i in order:
                if u[lane, i] > 0.98:
                    continue                                     # already past the hand
                if u[lane, i] > wall:
                    if v[lane, i] > 0.12:
                        g["hit"][lane, i] = 1.0
                    u[lane, i], v[lane, i] = wall, 0.0
                wall = u[lane, i] - GAP
    for lane in range(2):                                        # off the end: join the back again
        for i in np.flatnonzero(u[lane] > 2.15):
            u[lane, i] = min(-1.1, u[lane].min() - GAP * (1.0 if running else 1.9))
            v[lane, i] = pace
            g["heap"][lane] = 1.0
    g["heap"] *= np.exp(-beats / 0.7)
    glow = (0.20 + 0.10 * running + 0.75 * np.clip(v / 0.4, 0, 1) + 0.8 * g["hit"] + 0.12 * ear.thump) * (1.15 if running else 0.62)
    paint = np.zeros((2048, 3), np.float32)                      # the road as a strip of colour, left lane then right
    size = GAP * (0.62 if running and s.drops > 1 else 0.5 if running else 0.34)
    for lane, i in np.argwhere((u > -1.1) & (u < 2.1)):
        a, b = (np.clip((u[lane, i] + d + 1.2) * 300, 0, 1020) for d in (-size, size))
        paint[1024 * lane + int(a):1024 * lane + int(b)] = (c["cream"] * 0.8 if g["hue"][lane, i] else c["brake"]) * min(1.2, glow[lane, i])
    rgb += paint[w["cell"]]
    for lane in range(2):                                        # each one that lands spreads along the floor
        if g["heap"][lane] > 0.06:
            half = (w["side"][w["floor"]] > 0) == (lane == 1)
            rgb[w["floor"][half & (w["reach"] > 0.15 + 0.7 * (1 - g["heap"][lane]))]] = c["brake"] * min(1.0, 1.3 * g["heap"][lane])
    rgb *= s.light
    # --- the hand, last so it's on top ------------------------------------------
    if g["away"] < 0.97:
        two = s.drops >= 2
        slide = g["away"] * 2.3
        there = w["q"] > edge
        there &= (np.abs(w["side"]) > slide / 2) if two else (w["side"] > slide - 1.05)
        rgb[there] = 0
        if not running and g["shove"] < 0.55:                    # resting, only the two faces of the slab show
            there &= (w["q"] > 0.955) | (w["q"] < edge + 0.09)
        push = max(g["shove"], g["slam"])
        rgb[there] = (c["palm"] * ((0.36 if running else 0.13) + 0.14 * h.level + (0.5 if running else 0.2) * push)) * s.hero_light
        lip = there & (w["q"] < edge + 0.09)
        rgb[lip] = c["glow"] * ((0.75 if running else 0.45) + 0.25 * push) * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)

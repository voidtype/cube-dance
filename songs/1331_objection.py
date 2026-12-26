"""A courtroom with one very jumpy lawyer. The witness is a smooth sage line telling its story along one
unbroken path round the frame: a rail, a post, a rail, a post. Every few beats a tall plum block shoots up on
the post in front of it, throws an arm out along the roof, and the line has to go back the way it came.

Intro: the line and the lawyer, nothing else. Breakdown: the lawyer only half stands up, thinks better of it
and sits down. Drop: a walnut slab falls flat from the roof and bangs on the floor, overruled. Two plum blocks
stand in the way and the line bolts straight through them, leaving its own shape cut out of the plum. In the
second drop the slab swings in from the side and a second witness tells the same story from the far end.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Objection", "artist": "Waeys", "bpm": 174, "seconds": 209}
SWATCHES = {"sage": "#6fd08a", "paper": "#e6ffd8", "plum": "#8a0f86", "cuff": "#ff5fd0", "walnut": "#a8480c",
            "varnish": "#ffb060"}

WALK = (0, 1, 3, 7, 5, 4, 6, 2)      # every corner once, and home again
# post it stands on (floor, roof), then the roof corner its arm points at
STANDS = {1: (1, 3, 2), 3: (5, 7, 6), 5: (4, 6, 7), 7: (0, 2, 3)}


def setup(cube):
    n = cube.n
    u = np.full(n, 99.0, np.float32)
    for k in range(8):
        idx, along = cube.route(WALK[k], WALK[(k + 1) % 8])
        mid = ~cube.corners[idx]
        u[idx[mid]] = k + along[mid]
    for k in range(8):                # corners: how far past the turn, less how far before it
        c, back, on = WALK[k], WALK[k - 1], WALK[(k + 1) % 8]
        far = lambda other: np.abs(cube.xyz[cube.corner[c]] - cube.corner_xyz[c])[:, (4, 2, 1).index(c ^ other)] / 2.6
        u[cube.corner[c]] = (k + far(on) - far(back)) % 8
    path = np.flatnonzero(u < 90)
    stands = {}
    for k, (a, b, c) in STANDS.items():
        stands[k] = (*cube.route(a, b), *cube.route(b, c))
    big = []
    for a, b in ((1, 4), (5, 0)):     # the two blocks of a drop, on corners across from each other
        for pair in (a, b):
            off = np.abs(cube.xyz[:, [0, 2]] - cube.corner_xyz[pair][[0, 2]]).max(axis=1)
            big.append(np.flatnonzero(off < 0.72))
    return {"hero": Hero("voice", 300, 900), "shout": Hero("stab", 250, 1800), "score": Score(), "at": Place(cube),
            "path": path, "u": u[path], "stands": stands, "big": big, "bench": cube.route(0, 4),
            "p": 0.6, "v": 0.5, "kick_back": 0.0, "wait": 4.0, "blocks": [], "cut": np.zeros(n, np.float32),
            "slab": 99.0, "side": False, "tap": 0.0, "told": 0.0, "way": 1}


def object_(s, p, tall, stay):
    """The lawyer gets up on the next post the line would come to."""
    k = int(np.floor(p)) % 8
    k = (k + 2) % 8 if k % 2 else (k + 1) % 8
    s["blocks"] = [b for b in s["blocks"] if b[0] != k][-2:] + [[k, 0.0, tall, stay]]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    shout = st["shout"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["blocks"], st["slab"], st["wait"], st["kick_back"] = [], 99.0, 4.0, 0.0
        st["cut"][:] = 0
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.5
    scene = s.scene % 4 if wild else -1
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.4 and not wild

    # --- who's talking
    if s.drop:
        st["slab"], st["side"], st["blocks"] = 0.0, s.drops % 2 == 0, []
        st["cut"][:] = 0
        st["wait"] = 3.0
    st["slab"] += beats
    st["wait"] -= beats
    bold = scene == 1 or scene == 3
    if st["wait"] < 0 and (shout.note or ear.beat and st["wait"] < -2) and alive > 0.2 and scene != 0:
        object_(st, st["p"], 0.42 if calm else 1.0, 1.4 if calm else 1.7 if bold else 2.8)
        st["wait"] = 7.0 if calm else 3.4 if bold else 5.5
        st["kick_back"] = 0.8 if calm else 2.4
    if scene == 2 and ear.beat and ear.beats % 16 == 0:
        st["slab"], st["side"] = 0.0, not st["side"]      # order, order

    # --- the witness walks its path, and is sent back
    st["kick_back"] *= np.exp(-beats / 0.9)
    pace = (1.7 if wild else 0.42) * (0.45 + 0.75 * h.level) * (0.8 if calm else 1)
    if wild and s.since < 0.7:
        pace = 0.0                                        # everybody waits for the bang
    st["v"] += (pace - st["v"]) * (1 - np.exp(-beats / 0.4))
    st["p"] = (st["p"] + (st["v"] - st["kick_back"]) * beats) % 8
    st["told"] += ((1.0 if calm else 0.5) - st["told"]) * (1 - np.exp(-beats / 6))
    long = 1.1 + 1.3 * st["told"] + (0.5 if wild else 0)

    # --- the lawyer: post first, then the arm
    for b in st["blocks"]:
        b[1] += beats
    st["blocks"] = [b for b in st["blocks"] if b[1] < b[3] + 0.8]
    for k, age, tall, stay in st["blocks"]:
        post, y, arm, along = st["stands"][k]
        height = tall * (1 - (1 - min(1, age / 0.3)) ** 2) * np.clip(1 - (age - stay) / 0.7, 0, 1)
        top = y < height * 1.04
        rim = top & (y > height * 1.04 - 0.07)
        glow = 0.75 + 0.5 * np.exp(-age / 0.5)
        rgb[post] += c["plum"] * (top * glow * s.light)[:, None] + c["cuff"] * (rim * s.light)[:, None]
        if tall > 0.9:
            reach = 0.78 * np.clip((age - 0.22) / 0.22, 0, 1) * np.clip(1 - (age - stay + 0.2) / 0.4, 0, 1)
            out = (along < reach) & (along > 0.05)
            hand = out & (along > reach - 0.13)
            rgb[arm] += c["plum"] * (out * glow * s.light)[:, None] + c["cuff"] * (hand * 1.1 * s.light)[:, None]

    # --- the drop: blocks that get cut by whatever runs through them
    cut = st["cut"]
    cut *= np.exp(-beats / 4)
    if scene == 0 or scene == 3:
        rise = np.clip((s.since - 0.75) / 0.3, 0, 1) if s.since < 4 else 1.0
        pair = 0 if s.drops % 2 else 2
        some = st["big"][pair:pair + 2] if scene == 0 else st["big"][pair:pair + 1]
        for idx in some:
            wall = (g.up[idx] < rise * 1.05) * (1 - np.clip(cut[idx] * 1.6, 0, 1))
            rgb[idx] += c["plum"] * (wall * (0.6 + 0.35 * ear.rumble) * storm * s.light)[:, None]

    # --- the walnut slab, down from the roof or in from the side
    t = st["slab"]
    if t < 7:
        fall = min(1.0, t / 0.7) ** 2
        place = g.x if st["side"] else g.y
        gap = np.abs(place - (1.0 - 2.0 * fall))
        ring = np.exp(-max(0.0, t - 0.7) / 1.6)
        thick = 0.15 + 0.20 * (1 - fall)
        board = (gap < thick) * ring
        rgb += c["walnut"] * (board * 1.5 * s.light)[:, None]
        rgb += c["varnish"] * ((np.abs(gap - thick + 0.03) < 0.03) * ring * s.light)[:, None]
        if 0.7 < t < 1.6:                                 # the bang jumps back up a little way
            hop = (t - 0.7) / 0.9
            rgb += c["varnish"] * ((np.abs(gap - 0.7 * hop) < 0.05) * (1 - hop))[:, None]
    # a gavel tapping one rail on the floor
    st["tap"] = 1.0 if ear.kick else st["tap"] * np.exp(-beats / 0.45)
    if s.drive > 0.5 and (scene in (1, 2) or not wild and s.opened > 24):
        idx, along = st["bench"]
        hit = (np.abs(along - 0.5) < 0.10 + 0.22 * st["tap"]) * (0.25 + 0.75 * st["tap"])
        rgb[idx] += c["walnut"] * (hit * s.light)[:, None]

    # --- the witness, always on top
    path, u = st["path"], st["u"]
    heads = [st["p"]]
    if scene == 3 or wild and s.drops >= 2:
        heads.append((st["p"] + 4) % 8)
    bright = (0.45 + 0.75 * h.level) * (0.35 + 0.65 * alive) * s.hero_light
    line, tip = np.zeros(len(u), np.float32), np.zeros(len(u), np.float32)
    for head in heads:
        behind = (head - u) % 8
        # its voice makes a slow swell run down the line, never a gap
        swell = 0.78 + 0.22 * np.cos(2.2 * np.pi * behind)
        line = np.maximum(line, (behind < long) * (1 - (0.35 if wild else 0.75) * behind / long) * swell)
        tip = np.maximum(tip, behind < 0.13)
    on = np.clip(line * 3, 0, 1)[:, None]
    rgb[path] *= 1 - 0.95 * on
    rgb[path] += (c["sage"] * line[:, None] + (c["paper"] - c["sage"]) * tip[:, None]) * (1.15 * bright)
    if wild:
        cut[path] = np.maximum(cut[path], line > 0.5)

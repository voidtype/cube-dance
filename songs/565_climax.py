"""A house of cards. Pale-edged playing cards, red backs and black backs, are leaned together tier upon tier:
floor, four storeys of posts, then the roof, and each storey trembles more than the one below. The drop lets
go of the last card and the house folds flat from the bottom up, everything above riding down with it. After
that each kick throws the house back up and each snare flattens it and flips every card over. Later scenes
riffle the cards round the frame, or play the left half against the right. The melody is one gold ace.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Climax", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 269}
SWATCHES = {"ivory": "#fff0d8", "red": "#f00818", "ace": "#ffb020"}
CARDS = 4                       # to an edge


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    lat = np.zeros(cube.n, np.float32)
    for e in range(12):
        m = at.edge == e
        v = np.where(axis[m] == 1, p[m, 0], p[m, 1])
        lat[m] = (v - v.min()) / (np.ptp(v) + 1e-6) * 2 - 1
    post = axis == 1
    along = np.where(axis == 0, cube.xyz01[:, 0], np.where(post, cube.xyz01[:, 1], cube.xyz01[:, 2]))
    top = (at.y > 0) & ~post
    back = at.z < 0
    # Round the front square as a path, 0 to 16 cards, for the riffle and the ace. The depth rails join in.
    x01, y01 = cube.xyz01[:, 0], cube.xyz01[:, 1]
    path = np.where(post, np.where(at.x < 0, y01, 3 - y01), np.where(at.y > 0, 1 + x01, 4 - x01)) * CARDS
    path = np.where(axis == 2, np.where(at.y > 0, np.where(at.x < 0, 1, 2), np.where(at.x < 0, 0, 3)) * CARDS, path)
    return {"hero": Hero("lead", 310, 900), "score": Score(), "at": at, "lat": lat, "post": post, "top": top,
            "along": np.clip(along, 0, 0.9999).astype(np.float32), "back": back, "edge": at.edge, "left": at.x < 0,
            "near": np.where(back, 0.42, 1.0).astype(np.float32), "path": path.astype(np.float32),
            "front": (at.z > 0.75), "floor": (at.y < 0) & ~post,
            "built": 0.0, "wait": 0.0, "h": np.ones(2), "v": np.zeros(2), "to": np.ones(2), "turn": 0, "flip": 1.0,
            "ace": 6, "gold": 0.0, "shake": 0.0, "clock": 0.0, "slap": 0.0, "flat": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["built"], st["gold"], st["slap"] = 0.0, 0.0, 0.0
        st["h"][:], st["v"][:], st["to"][:] = 1, 0, 1
    alive = min(1.0, 5 * f.energy)
    busy = float(np.clip(1.6 * s.drive - 0.4, 0, 1)) * (1.0 if s.drops or s.opened > 16 else 0.0)
    st["clock"] += beats
    st["slap"] *= np.exp(-beats / 0.5)
    style = (s.scene + max(0, s.drops - 1)) % 3 if busy > 0.5 else 0

    # --- laying the cards, or throwing them about
    if busy < 0.4 and s.since > 4:
        st["to"][:] = 1.0
        if st["built"] >= 6.6:
            st["wait"] += beats
            if st["wait"] > 16 and s.togo > 60:           # stood long enough: start another, other way up
                st["built"], st["wait"] = 0.0, 0.0
                st["turn"] += 1
        else:
            st["built"] += beats * 0.3
            st["wait"] = 0.0
    else:
        st["built"], st["wait"] = 7.0, 0.0
        if ear.kick or s.drop:
            st["to"][:] = 1.0
            if style == 2:
                st["to"][:] = (1.0, 0.3) if st["turn"] % 2 else (0.3, 1.0)
        if ear.snap and st["flip"] > 0.9 and s.since > 0.5:
            st["to"][:] = 0.42
            if style == 2:
                st["to"][:] = (0.3, 1.0) if st["turn"] % 2 else (1.0, 0.3)
            st["turn"] += 1
            st["flat"] = 0.0
            st["flip"], st["slap"] = 0.0, 1.0
    if s.drop:
        st["slap"] = 1.0
    st["flat"] += beats
    if busy > 0.4 and style != 2 and st["flat"] > 0.6:
        st["to"][:] = 1.0                                 # nobody can keep this house down
    st["flip"] = min(1.0, st["flip"] + beats / 0.5)
    goal = st["to"].copy()
    if s.since < 1:                                       # the fold: flat on the floor, then thrown up again
        goal[:] = 0.06
    if busy < 0.4 and s.since > 4:
        st["h"] += (1 - st["h"]) * (1 - np.exp(-beats / 0.6))
        st["v"][:] = 0
    else:                                                 # a springy, slightly overshooting house
        for _ in range(2):
            st["v"] += ((goal - st["h"]) * 90 - st["v"] * 13) * min(beats, 0.12) / 2
            st["h"] += st["v"] * min(beats, 0.12) / 2
    high = np.clip(st["h"], 0.05, 1.0)

    # --- where each card is
    post, lat, near = st["post"], st["lat"], st["near"]
    tall = np.where(st["left"], high[0], high[1]).astype(np.float32)
    q = np.where(post, st["along"] / tall, st["along"]) * CARDS
    tier = np.where(post, np.floor(q) + 1, np.where(st["top"], 5, 0))
    risk = float(np.clip(st["built"] / 6, 0, 1)) * (1 - 0.7 * busy)
    st["shake"] += beats * (3 + 5 * risk)
    q = q + 0.018 * risk * tier * np.sin(st["shake"] * 2.1 + 1.7 * tier + st["edge"])
    cell = np.floor(q)
    lean = np.where((cell + st["edge"]) % 2 > 0.5, 1.0, -1.0)
    u = (q - cell - 0.5 + 0.13 * lean * lat) * 2             # -1 to 1 along the card, its ends cut at a slant
    if style == 1:                                       # the riffle: cards turning over in a wave round the frame
        lap = (st["path"] - 2.0 * st["clock"]) / 8
        wide = np.abs(np.cos(np.pi * np.floor(lap * 8) / 8)) * 0.85 + 0.1
        other = np.floor(lap) % 2
    else:
        wide = max(0.08, abs(np.cos(np.pi * st["flip"])))
        other = 0
    half = 0.84 * wide
    card = np.abs(u) < half
    rim = card & (np.abs(u) > half - 0.24)
    red = (cell + st["edge"] + st["turn"] + other) % 2 < 0.5
    there = np.where(post, st["along"] < tall, True)
    order = tier + 0.45 * st["back"] + 0.12 * (cell % CARDS)
    fresh = np.clip(1 - (st["built"] - order) / 0.5, 0, 1) * (st["built"] > order)
    there = there & (st["built"] > order)
    roof = np.where(st["top"], 0.45 + 0.55 * tall, 1.0)      # the roof dims as the house sinks away from it
    lit = there * near * roof * alive
    ivory = rim * lit * (0.42 + 0.5 * busy + 0.6 * fresh) + card * fresh * lit * 0.5
    back = card & ~rim
    crimson = (back & red) * lit * (0.42 + 0.5 * busy * (0.45 + 0.35 * ear.thump + 0.35 * ear.rumble))    # a black back stays black
    # it lands: the whole floor is one pale slap of cards, thinning out
    ivory += st["floor"] * near * (st["slap"] * max(busy, float(s.since < 2)) * 0.9)
    if s.since < 1:                                       # the folding edge comes down the posts
        ivory += post * (np.abs(st["along"] - tall) < 0.10) * near

    hold = 0.36 + 0.64 * float(np.clip((s.togo - 1) / 11, 0, 1))
    # --- the ace: each note lays it on another card of the front square
    if h.note:
        st["gold"] = 1.0
        step = 1 + int(4 * float(np.clip(h.pitch, 0, 1)))
        st["ace"] = (st["ace"] + step) % (4 * CARDS)
    st["gold"] *= np.exp(-beats / 1.6)
    spot = np.abs((st["path"] - st["ace"] - 0.5 + 8) % 16 - 8)
    twin = np.abs((st["path"] - (11 - st["ace"]) - 0.5 + 8) % 16 - 8)     # and its mirror image
    slant = 0.12 * lat
    ace = ((spot + slant < 0.5) | (twin - slant < 0.5)) * st["front"]
    gold = ace * max(st["gold"], 0.6 * h.shine * h.level)
    world = np.stack((ivory, crimson), 1) * (s.light * hold)
    world *= (1 - 0.9 * np.clip(gold * 1.5, 0, 1))[:, None]
    out = world @ np.stack([c["ivory"], c["red"]])
    out += (gold * s.hero_light * (0.5 + 0.5 * hold))[:, None] * c["ace"]
    rgb += out.astype(np.float32)

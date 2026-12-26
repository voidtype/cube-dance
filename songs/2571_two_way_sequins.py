"""Two-way sequins, stroked before a night out.

The cube is sewn over with scales that lie matt midnight plum until a hand drags across and turns
them to champagne, or the other way to rose. They stay as they were left, so the frame always
shows what the last strokes did: each sung syllable is a fresh palm, and brushing back leaves the
marks of four fingers. In the verses the kick smooths scales up from the floor and the snare
combs them down. At the drop two hands sweep in from opposite sides, champagne on the kick and
rose on the snare, and where they've both just been the scales stand on edge and twinkle between
the two. Every eight bars the hands change direction: side to side, up and down, round in loops,
corner to corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tonight", "artist": "Wilkinson", "bpm": 174, "seconds": 288}
SWATCHES = {"plum": "#4a1068", "champagne": "#ffc56e", "rose": "#ff2e78", "edge": "#fff4e2"}
SIDE, UP, LOOP, SLANT, BACKSLANT = range(5)


def setup(cube):
    g, rng = Place(cube), cube.rng
    # Scales come in little patches, so a stroke's edge is crisp but not ruled
    cell = np.floor(cube.xyz / 0.075).astype(int) + 40
    ragged = rng.random((90, 90, 90))[cell[:, 0], cell[:, 1], cell[:, 2]].astype(np.float32)
    angle = np.arctan2(g.x, g.y) / np.pi                         # -1 to 1 round the front, 0 at the top
    along = np.stack((g.x, g.y, angle, (g.x + g.y) / 2, (g.x - g.y) / 2)).astype(np.float32)
    across = np.stack((g.y, g.x, np.maximum(np.abs(g.x), np.abs(g.y)) * 2, (g.y - g.x) / 2, (g.x + g.y) / 2))
    along += (ragged - 0.5) * 0.07
    fingers = (across * 2.0 + 0.25) % 1.0 < 0.55                  # four of them over the front
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "ragged": ragged, "along": along,
            "fingers": fingers, "near": np.clip(0.40 + 0.65 * g.z, 0.05, 1.0).astype(np.float32),
            "side": np.zeros(cube.n, np.int8), "turned": np.zeros(cube.n, np.float32),
            "gold_at": np.full(cube.n, 99.0, np.float32), "rose_at": np.full(cube.n, 99.0, np.float32),
            "hands": [], "tilt": 0.0, "beats": 0.0, "wait": 0.0, "kicks": 0, "sung": 0, "kick": 9.0}


def stroke(st, way, start, end, beats, to, comb=0):
    """A hand going from start to end. comb 1 only turns what's under the fingers, 2 what's between."""
    st["hands"] = st["hands"][-7:] + [[way, start, end, beats, to, comb, 0.0]]


def render(f, rgb):
    st, c, g, h, dt = f.state, f.colour, f.state["at"], f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    side, turned = st["side"], st["turned"]
    if f.discontinuity:
        side[:], turned[:] = 0, 0
        st["gold_at"][:] = st["rose_at"][:] = 99
        st["hands"].clear()
    drive, storm = s.drive, s.storm
    lift = ear.lift * (1 - min(1.0, storm))
    alive = min(1.0, 3 * f.energy)
    st["beats"] += beats
    st["wait"] -= beats
    st["gold_at"] += beats
    st["rose_at"] += beats
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    thump = np.exp(-st["kick"] / 0.5)
    party = storm > 0.35
    way = (SIDE, UP, LOOP, SLANT)[(s.scene + 2 * (s.drops >= 2)) % 4]

    # --- the hands -----------------------------------------------------------------
    if s.drop:
        side[:] = 0
        st["hands"].clear()
        stroke(st, SIDE, -1.1, 0.35, 0.9, 1)
        stroke(st, SIDE, 1.1, -0.35, 0.9, 2)
        st["wait"] = 1.0
    elif party:
        if ear.kick and st["wait"] <= 0:                         # the left hand, and it pulls back
            st["kicks"] += 1
            far = 0.30 if st["kicks"] % 4 else 1.1
            stroke(st, way, -1.1, far, 0.45, 1)
            stroke(st, way, far, -1.1, 1.0, 0, 1 + st["kicks"] % 2)
            st["wait"] = 0.4
        if ear.snap and st["wait"] <= 0.2:                       # the right hand
            stroke(st, way, 1.1, -0.30, 0.45, 2)
            stroke(st, way, -0.30, 1.1, 1.0, 0, 2 - st["kicks"] % 2)
            st["wait"] = 0.3
    elif drive > 0.4:
        if ear.kick and st["wait"] <= 0:
            stroke(st, UP, -1.1, 0.15 - 0.7 * lift, 0.5, 1)
            st["wait"] = 0.4
        if ear.snap and st["wait"] <= 0.2:
            stroke(st, UP, 0.5, -1.1, 0.8, 0, 1 + st["kicks"] % 2)
            st["kicks"] += 1
            st["wait"] = 0.3
    if h.note and not s.drop and (not party or st["sung"] % 2 == 0 or h.since == 0) and lift < 0.8:
        n = st["sung"] = st["sung"] + 1
        if party:                                                # over the drop the voice only flashes its scales
            turned[(st["ragged"] + 0.37 * n) % 1.0 < 0.10] = 1.0
        elif st["wait"] <= 0.1 or drive < 0.4:
            slow = 1.0 if drive > 0.4 else 1.8
            path = (SLANT, LOOP, BACKSLANT, SIDE)[n % 4]
            turn = 1 if n % 2 else -1
            stroke(st, path, -1.1 * turn, 0.55 * turn if n % 3 else 1.1 * turn, slow, 2 - n // 4 % 2)
            if n % 3 == 0:
                stroke(st, path, 1.1 * turn, -0.3 * turn, 2 * slow, 0, 1)
            st["wait"] = 0.3
    for hand in st["hands"]:
        path, start, end, took, to, comb, gone = hand
        now = min(1.0, gone + beats / took)
        a, b = (start + (end - start) * (1 - (1 - v) ** 2) for v in (gone, now))
        u = st["along"][path]
        under = (u > min(a, b)) & (u <= max(a, b))
        if comb:
            under &= st["fingers"][path] == (comb == 1)
        turned[under & (side != to)] = 1.0
        side[under] = to
        if to:
            st["gold_at" if to == 1 else "rose_at"][under] = 0.0
        hand[6] = now
    st["hands"] = [hand for hand in st["hands"] if hand[6] < 1]
    # Left alone, scales drop back a patch at a time. A build empties the frame.
    rate = 0.07 + 0.22 * drive + 0.6 * lift**2
    chance = (st["ragged"] + 0.618 * np.floor(st["beats"] * 4)) % 1.0
    falling = (chance < rate / 4) & (side > 0)
    turned[falling] = 0.5
    side[falling] = 0

    # --- the scales ----------------------------------------------------------------
    st["tilt"] += beats * (0.06 + 0.10 * ear.rumble)
    facet = 0.72 + 0.28 * np.sin(6.283 * (st["ragged"] + st["tilt"]))
    level = st["near"] * alive
    shine = level * facet * (0.70 + 0.30 * thump * drive + 0.18 * h.level) * (1 - 0.45 * lift)
    gold, rose = side == 1, side == 2
    # Both hands were here a moment ago: up on edge, showing one face and then the other
    both = np.clip(1.6 - np.maximum(st["gold_at"], st["rose_at"]), 0, 1) * min(1.0, storm * 1.5)
    face = np.sin(6.283 * (3.7 * st["ragged"] + 0.75 * st["beats"])) > 0
    swap = both > 0.05
    gold, rose = np.where(swap, face, gold), np.where(swap, ~face, rose)
    rgb += c["plum"] * (level * (0.20 + 0.06 * facet) * ~(gold | rose))[:, None]
    rgb += c["champagne"] * (gold * shine)[:, None]
    rgb += c["rose"] * (rose * shine * 1.15)[:, None]
    # A scale catches the light as it turns over
    turned *= np.exp(-beats / 0.22)
    glint = np.clip(turned, 0, 1) * (0.35 + 0.65 * (st["ragged"] > 0.45)) + 0.5 * both * (facet > 0.93)
    rgb += c["edge"] * (glint * level * (0.75 - 0.30 * storm))[:, None]
    rgb *= s.light

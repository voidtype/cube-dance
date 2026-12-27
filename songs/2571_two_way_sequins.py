"""Two-way sequins, stroked before a night out.

The cube is sewn over with scales that lie matt midnight plum until a hand drags across and turns
them to champagne, or the other way to rose. They stay as they were left, so the frame always
shows what the last strokes did: each sung syllable is a fresh palm, and brushing back leaves the
marks of four fingers. In the verses the kick smooths scales up from the floor and the snare combs them
down, and one side of the front is always freshly stroked. After a drop has been and gone it all draws in
to one colour on one half of the front, waiting.

At the drop there are no loose scales left. Two whole hands run up the front posts, champagne on the left
and rose on the right, and clap together in the middle of the top rail. From there on it's hard halves:
they press together on the kick and pull apart, trade colours on the snare, and the voice is the white seam
between them. Every eight bars the hands change direction: side to side, up and down, corner to corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tonight", "artist": "Wilkinson", "bpm": 174, "seconds": 288}
SWATCHES = {"plum": "#4a1068", "champagne": "#ffc56e", "rose": "#ff2e78", "edge": "#fff4e2"}
SIDE, UP, LOOP, SLANT, BACKSLANT = range(5)  # ways to stroke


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
            "fingers": fingers, "flat": np.stack((g.x, g.y, (g.x + g.y) / 2, (g.x - g.y) / 2)).astype(np.float32),
            "climb": (1 - np.abs(angle)).astype(np.float32), "ring": ((angle * 2 + 2.5) % 1).astype(np.float32),
            "quarter": np.where(g.z > 0.8, np.floor(angle * 2 + 2.5) % 4, 9).astype(np.int8), "swap": False,
            "edge": 2, "last": 2, "fresh": 9.0, "tone": 1, "partying": False, "clap": 9.0, "near": np.clip(0.40 + 0.65 * g.z, 0.05, 1.0).astype(np.float32),
            "side": np.zeros(cube.n, np.int8), "turned": np.zeros(cube.n, np.float32),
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
        st["hands"].clear()
    drive, storm = s.drive, s.storm
    lift = ear.lift * (1 - min(1.0, storm))
    alive = min(1.0, 3 * f.energy)
    st["beats"] += beats
    st["wait"] -= beats
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    thump = np.exp(-st["kick"] / 0.5)
    party = storm > 0.35
    # Once a drop has gone by, and just before each one, hold back: one colour, half of the front
    held = not party and (s.drops > 0 or s.togo < 16)
    half = -1 if s.scene % 2 else 1
    st["clap"] = 0.0 if s.drop else st["clap"] + beats
    if s.drop:
        st["swap"] = False

    # --- the hands -----------------------------------------------------------------
    if party:                                                    # whole hands, drawn below
        st["hands"].clear()
        if ear.snap and st["wait"] <= 0 and s.since > 1.5:
            st["swap"], st["wait"] = not st["swap"], 0.7
    elif drive > 0.4:
        if ear.kick and st["wait"] <= 0:
            stroke(st, UP, -1.1, 0.15 - 0.7 * lift, 0.5, 1)
            st["wait"] = 0.4
        if ear.snap and st["wait"] <= 0.2:
            stroke(st, UP, 0.5, -1.1, 0.8, 0, 1 + st["kicks"] % 2)
            st["kicks"] += 1
            st["wait"] = 0.3
    if h.note and not party and lift < 0.8:
        n = st["sung"] = st["sung"] + 1
        if st["wait"] <= 0.1 or drive < 0.4:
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
        hand[6] = now
    st["hands"] = [hand for hand in st["hands"] if hand[6] < 1]
    # Left alone, scales drop back a patch at a time. A build empties the frame.
    rate = 0.06 + 0.16 * drive + 0.6 * lift**2
    chance = (st["ragged"] + 0.618 * np.floor(st["beats"] * 4)) % 1.0
    falling = (chance < rate / 4) & (side > 0)
    turned[falling] = 0.5
    side[falling] = 0

    # --- the scales ----------------------------------------------------------------
    st["tilt"] += beats * (0.06 + 0.10 * ear.rumble)
    facet = 0.72 + 0.28 * np.sin(6.283 * (st["ragged"] + st["tilt"]))
    level = st["near"] * alive
    shine = level * facet * (0.70 + 0.30 * thump * drive + 0.18 * h.level) * (1 - 0.45 * lift)
    if party:
        # Two hard halves with a dark gap between, closing on the kick
        kind = 0 if s.since < 32 else (0, 1, 2, 3)[s.scene % 4]
        u = st["flat"][kind]
        gap = 0.12 + 0.42 * (1 - float(thump)) ** 1.5
        shove = 0.16 * float(thump) * (1 if st["swap"] else -1)
        one, two = u < shove - gap, u > shove + gap
        if st["clap"] < 1:                                       # up both posts at once, into the middle
            there = st["climb"] < 0.55 + 0.47 * st["clap"] ** 0.7
            one, two = (u < 0) & there, (u >= 0) & there
        elif st["clap"] < 2.5:
            one, two = u < 0, u >= 0
        gold, rose = (two, one) if st["swap"] else (one, two)
        block = level * (1.0 + 0.30 * float(thump) + 0.10 * ear.rumble)
        rgb += c["plum"] * (level * 0.16 * ~(gold | rose))[:, None]
        rgb += c["champagne"] * (gold * block)[:, None]
        rgb += c["rose"] * (rose * block * 1.1)[:, None]
        # The voice is the seam
        seam = np.clip(1.5 - np.abs(u - shove) / (0.05 + 0.07 * h.level), 0, 1) * h.level * (st["clap"] > 0.75)
        if 0.75 < st["clap"] < 3:                                # the clap, white, running back out along the rail
            reach = 0.86 - 0.22 * (st["clap"] - 0.75)
            seam = np.maximum(seam, (st["climb"] > reach) * min(1.0, 3 - st["clap"]))
        rgb *= (1 - 0.8 * np.clip(seam, 0, 1))[:, None]
        rgb += c["edge"] * (seam * level)[:, None]
        side[:] = gold + 2 * rose                                # what's left when the music stops
    else:
        gold, rose = side == 1, side == 2
        if held:
            mine = st["at"].x * half > 0
            some = (gold | rose) & mine
            gold, rose = (some, rose & False) if s.scene % 4 < 2 else (gold & False, some)
            shine = shine * 0.70
        # One side of the front is always freshly stroked, end to end, and keeps till the next is done
        st["fresh"] += beats
        if st["fresh"] > (8 if drive > 0.4 else 12) or st["partying"]:
            pick = (1 if half < 0 else 3) if held else (st["edge"] + (1 if st["edge"] % 2 else 3)) % 4
            if pick != st["edge"]:
                st["last"], st["edge"], st["fresh"] = st["edge"], pick, 0.0
                st["tone"] = (1 if s.scene % 4 < 2 else 2) if held else 3 - st["tone"]
        fresh = (st["quarter"] == st["edge"]) & (st["ring"] < st["fresh"] / 2)
        if st["fresh"] < 2 and not held:
            fresh |= st["quarter"] == st["last"]
        rgb += c["plum"] * (level * (0.20 + 0.06 * facet) * ~(gold | rose | fresh))[:, None]
        rgb += c["champagne"] * (gold * ~fresh * shine)[:, None]
        rgb += c["rose"] * (rose * ~fresh * shine * 1.15)[:, None]
        rgb += c["champagne" if st["tone"] == 1 else "rose"] * (fresh * level * (0.62 + 0.20 * h.level + 0.15 * thump * drive))[:, None]
        # A scale catches the light as it turns over
        turned *= np.exp(-beats / 0.22)
        glint = np.clip(turned, 0, 1) * (0.35 + 0.65 * (st["ragged"] > 0.45))
        if held:
            glint = glint * mine
        rgb += c["edge"] * (glint * level * 0.70)[:, None]
    st["partying"] = party
    rgb *= s.light

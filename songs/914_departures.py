"""A station departures board that can't settle on a place.

Every level of the cube is a row of slats, each one hinged: it closes to a thin line and opens again as something else.
They turn over one row at a time, amber, black, amber, and the row runs round the frame starting in the
middle of the front. Kicks turn a row, snares riffle the long top line letter by letter from left to right, and the
voice prints white slats on the front posts. In a breakdown only a few letters are left, and the clatter gathers as the drop
comes nearer. At the drop every row spins through its whole alphabet, and they land one by one, bottom to top, on fresh
mint: change. From then on the board writes in mint, in columns, in steps and in chequers, a new page every two beats.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Change - Original Club Mix", "artist": "My Digital Enemy", "bpm": 124.0, "seconds": 312}
SWATCHES = {"black": "#000000", "amber": "#ffb400", "mint": "#12f59a", "white": "#f4fff6", "dusk": "#7a4300", "pine": "#00604a"}
ROWS = 11
INK = ("black", "amber", "mint", "white", "dusk", "pine")
BLACK, AMBER, MINT, WHITE, DUSK, PINE = range(6)


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz.T / 1.35).astype(np.float32)
    row = np.clip(((y + 1) / 2 * ROWS).astype(int), 0, ROWS - 1)
    col = np.clip(((x + 1) / 2 * ROWS).astype(int), 0, ROWS - 1)
    deep = np.clip(((z + 1) / 2 * ROWS).astype(int), 0, ROWS - 1)
    key = row * 10000 + col * 100 + deep
    names, cell = np.unique(key, return_inverse=True)
    r, k, d = names // 10000, names // 100 % 100, names % 100
    front = d >= ROWS - 2
    level = (r == 0) | (r >= ROWS - 1)
    # Across a slat, 0 to 1. Slats on the posts are hinged top to bottom, the ones on the rails side to side.
    fy, fx, fz = ((v + 1) / 2 * ROWS % 1.0 for v in (y, x, z))
    post = (np.abs(x) > 0.70) & (np.abs(z) > 0.70)
    rail_x = ~post & (np.abs(z) > 0.70)
    over = np.where(post, fy, np.where(rail_x, fx, fz))
    # How far round from the middle of the front, 0 to 1
    cx, cz = (k + 0.5) / ROWS * 2 - 1, (d + 0.5) / ROWS * 2 - 1
    far = np.abs(np.arctan2(cx, cz)) / np.pi
    n = len(names)
    return {"hero": Hero("voice", 330, 1200), "score": Score(), "at": g, "cell": cell, "n": n, "r": r, "k": k, "d": d,
            "front": front, "level": level, "far": far, "over": np.abs(over - 0.5).astype(np.float32) * 2,
            "luck": cube.rng.random((64, n)), "now": np.zeros(n, int), "next": np.zeros(n, int), "flip": np.ones(n) * 2,
            "spin": np.zeros(n), "alpha": 0.0, "count": 0, "page": 0, "row": 0, "print": np.zeros(n), "lit": np.zeros(n), "clack": 0.0,
            "tick": 0.0}


def render(f, rgb):
    st, dt = f.state, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    r, k, d, far, front, level, n = (st[v] for v in ("r", "k", "d", "far", "front", "level", "n"))
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["flip"][:], st["spin"][:], st["print"][:] = 2, 0, 0
        st["now"][:] = st["next"][:] = BLACK
    power = s.since < 20 or s.drive > 0.45 and s.opened > 0
    fresh = s.drops > 0 and power
    party = fresh and s.storm > 0.45

    def turn(which, ink, wait):
        """Turn these slats over to this ink, each after its own wait in beats."""
        ink = np.broadcast_to(ink, n)
        go = which & (ink != st["next"]) & (st["spin"] <= 0)
        done = st["flip"] >= 0.5
        st["now"] = np.where(go & done, st["next"], st["now"])
        st["next"] = np.where(go, ink, st["next"])
        st["flip"] = np.where(go, -np.broadcast_to(wait, n), st["flip"])

    luck = st["luck"][st["count"] % 64]
    if s.drop:
        # every row spins, and the bottom one lands first
        st["spin"] = 0.9 + 0.30 * r + 0.25 * far
        st["now"][:] = st["next"][:] = np.where((r + k + d) % 3 == 0, WHITE, MINT)
        st["flip"][:] = 2
        st["page"], st["count"] = 0, 0
    if ear.beat:
        st["count"] += 1
        beat = st["count"]
        if party and s.since > 4:
            if beat % 2 == 0:
                st["page"] += 1
            page, scene = st["page"], (s.scene + s.drops - 1) % 4
            if scene == 0:    # columns of a timetable, sliding along by one
                on = (r + 2 * page) % 6 < 3
                on = np.where(level, (k + d + 2 * page) % 6 < 3, on)
            elif scene == 1:  # a staircase that climbs the front
                on = (r + k + d - 2 * beat) % 7 < 3
            elif scene == 2:  # big chequers that swap
                on = ((r // 4) + (k // 4) + (d // 4) + page) % 2 == 0
            else:             # left and right disagree
                on = np.where(k > ROWS // 2, (r + beat) % 5 < 2, (r - beat) % 5 < 2)
            second = AMBER if s.drops % 2 else WHITE
            ink = np.where(on, np.where(luck < 0.16, second, MINT), BLACK)
            turn(np.ones(n, bool), ink, 0.45 * far + 0.02 * r)
        elif power and s.since > 4:
            main = MINT if s.drops else AMBER
            # one row at a time, black, amber, black, starting in the middle of the front
            st["row"] = (st["row"] + 4) % ROWS
            for j in (0, 5) if s.opened > 32 or s.drops else (0,):
                line = r == (st["row"] + j) % ROWS
                was = (st["next"][line & front] != BLACK).mean() if (line & front).any() else 0
                ink = np.where(luck < 0.85, main, WHITE) if was < 0.5 else BLACK
                turn(line, ink, 0.9 * far)
            # never quite settled: letters elsewhere change their minds
            turn(~level & (luck > 0.90), np.where(st["next"] == BLACK, main, BLACK), 0.3 * far)
    if ear.snap and s.drive > 0.4 and s.since > 4:  # the long top line riffles from left to right
        turn(front & (r == ROWS - 1), np.where(luck < 0.5, MINT if s.drops else AMBER, BLACK), k * 0.06)
    if not power:
        # a few letters left, front first. The nearer the drop, the more of them chatter.
        near = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 32 else 0.0
        st["tick"] += beats * (1 + 3 * near)
        if st["tick"] >= 1:
            st["tick"] = 0.0
            st["count"] += 1
            want = np.where(front, 0.30, 0.10) + 0.15 * near
            pick = luck < 0.20 + 0.45 * near
            other = st["luck"][(st["count"] * 7 + 3) % 64]
            turn(pick, np.where(other < want, np.where(other < 0.06, WHITE, AMBER), BLACK), 0.5 * far)
    if h.note:  # the voice prints a block of white on each front post, and moves up the board
        place = (st["row"] + int(h.pitch * 6)) % (ROWS - 3) + 1
        st["print"][front & ~level & (np.abs(r - place) <= 1)] = 1.0
    st["print"] *= np.exp(-beats / 0.55)

    # --- the hinges ------------------------------------------------------------------------------
    st["flip"] = st["flip"] + beats / 0.34 * (0.55 if not power else 1.0)
    st["spin"] = np.maximum(st["spin"] - beats, -1)
    flip = st["flip"]
    spinning = st["spin"] > 0
    st["alpha"] += beats
    ink = np.where(flip < 0.5, st["now"], st["next"])
    open_ = np.abs(np.clip(flip, 0, 1) * 2 - 1)      # closes to a thin line, then opens as the next one
    # While a row spins, its letters race by: a hard band of ink runs up through the rows
    race = (r + k + d) * 0.5 - st["alpha"] * 5.0
    ink = np.where(spinning, np.where(race % 3 < 1, AMBER, np.where(race % 3 < 1.6, WHITE, BLACK)), ink)
    open_ = np.where(spinning, 1.0, open_)
    landed = np.exp(-np.maximum(-st["spin"], 0) / 0.35) * ~spinning * (s.since < 8)

    colours = np.stack([f.colour[v] for v in INK])
    st["clack"] = 1.0 if ear.beat else st["clack"] * np.exp(-beats / 0.4)
    bright = np.where(front, 1.0, 0.62) * (0.72 + 0.38 * st["clack"] * s.drive)
    # The kick thumps the bottom line and the bass holds it open
    base = (r == 0) * s.drive * ear.rumble * np.where(front, 0.8, 0.35)
    tone = colours[ink] * bright[:, None] + colours[PINE if fresh else DUSK] * base[:, None] + colours[MINT] * (0.5 * landed)[:, None]
    white = st["print"] * h.shine * s.hero_light
    cell = st["cell"]
    shape = np.clip((0.80 * open_[cell] - st["over"]) * 9 + 0.35, 0, 1)
    rgb += (tone * (s.light * alive))[cell].astype(np.float32) * shape[:, None].astype(np.float32)
    still = np.clip((0.80 - st["over"]) * 9, 0, 1)
    rgb += f.colour["white"] * (white[cell] * still * alive)[:, None]

"""A dance battle between two ends of the cube. One square is violet's, the other is brass's.

The hero (the voice and the riff) throws moves: a chalk dot on violet's square hops, slides, splits in two
or laps the floor, one move a note, and leaves its stroke on the ground. The next bar brass does the same
moves back, twice as far, with legs kicking out along the posts. Before the drop everybody freezes: one post
is left as a leg, with a dance floor balanced on top of it, wobbling. Whoever moves first gets stomped. The
drop is a boot: one whole square of light comes down the posts, lands on the beat and splats. In
the first drop the boot belongs to the ceiling, then to the floor. In the second it can come from any side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Dare You 2 Move", "artist": "Destructo, JasonMartin", "bpm": 124.0, "seconds": 255}
SWATCHES = {"violet": "#6a12ff", "brass": "#ff9d0a", "chalk": "#fff0d8"}
KNOBS = {"moves": Knob(1.0, 0, 1.5), "boot": Knob(1.0, 0.2, 1.3)}
PADS = {"stomp": Pad("fire", "brass"), "freeze": Pad("hold", "violet")}
# How far each move goes round the square (a side is 1), and whether a twin goes the other way
MOVES = ((1.0, 0), (-1.0, 0), (1.0, 1), (0.5, 0), (-2.0, 0), (-0.5, 1), (2.0, 1), (0.5, 0))


def setup(cube):
    g = Place(cube)
    ways = []
    for h, a, b in ((g.y, g.x, g.z), (g.x, g.z, g.y), (g.z, g.y, g.x)):  # stand the battle on each axis
        round_ = np.where(np.abs(a) >= np.abs(b), np.where(a > 0, 1 + b, 5 - b), np.where(b > 0, 3 - a, 7 + a)) / 2 % 4
        ways.append((h.astype(np.float32), round_.astype(np.float32)))
    return {"hero": Hero("stab", 260, 1700), "score": Score(fade=False), "at": g, "ways": ways,
            "dot": [0.5, 2.5], "seen": [0.5, 2.5], "book": [], "page": 0, "strokes": [], "turn": 0, "bar": 0, "n": 0,
            "hit": 9.0, "last": -1, "ice": 0.0, "wob": 0.0, "way": 0, "end": 1, "stomps": 0, "shown": 0.0}


def _beat(f, s):
    """Beat of the bar, 0 to 4, the deck's if there is one."""
    t = f.track
    if t is not None and t.grid is not None and len(t.grid.times) > 8:
        i = int(np.clip(np.searchsorted(t.grid.times, t.elapsed + 0.02) - 1, 0, len(t.grid.times) - 1))
        return int(t.grid.bars[i]), int(t.grid.beats[i]) - 1 + f.audio.beat
    n = s["score"].ear.beats
    return n // 4, n % 4 + f.audio.beat


def _gap(u, at):
    return np.abs((u - at + 2) % 4 - 2)


def render(f, rgb):
    st, h, g, c, k = f.state, f.state["hero"], f.state["at"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["strokes"].clear(), st["book"].clear()
        st.update(hit=9.0, last=-1, ice=0.0, stomps=0)
    alive = min(1.0, 3 * f.energy)
    bar, beat = _beat(f, st)
    fight = s.storm > 0.6 and s.since < 900
    ice = f.pad["freeze"].held or s.togo < 8 and not fight
    st["ice"] += (float(ice) - st["ice"]) * (1 - np.exp(-beats / (0.12 if ice else 0.05)))
    if s.drop:
        st["ice"] = 0.0
    st["hit"] += beats
    st["wob"] += beats
    paint = (c["violet"], c["brass"])

    # --- the boot --------------------------------------------------------------------
    drop = f.pad["stomp"].pressed or s.drop
    two = int(beat // 2)
    if drop or fight and s.since > 1 and two != st["last"]:
        st["hit"] = 0.0
        st["stomps"] = 0 if s.drop else st["stomps"] + 1
    st["last"] = two
    n = st["stomps"]
    if s.drops >= 2:
        st["way"], st["end"] = (0, 1, 2)[n // 2 % 3], 1 if n % 2 == 0 else -1  # from any side, there and back
    else:
        st["way"], st["end"] = (0, 1)[n // 16 % 2], 1 if n // 8 % 2 == 0 else -1
    boot = fight or st["hit"] < 2
    high, u = st["ways"][st["way"] if boot else 0]
    if boot:
        e, p = st["end"], st["hit"]
        d = 1 + e * high  # 0 at the loser's end, 2 at the boot's
        lift = np.clip((p - 0.7) / 0.6, 0, 1)
        come = np.clip((p - 1.45) / 0.55, 0, 1) ** 2
        where = 2 * lift * lift * (3 - 2 * lift) * (1 - come)
        win = paint[1 if e > 0 else 0]
        lose = paint[0 if e > 0 else 1]
        flat = np.exp(-1.7 * p)
        sole = np.clip((0.15 + 0.10 * (come > 0) - np.abs(d - where)) * 18, 0, 1)
        rgb += win * (sole * (0.5 + 0.7 * max(flat, come)) * k["boot"])[:, None]
        # what's behind the boot is its leg, only while it comes down
        if come > 0:
            rgb += win * (np.clip((d - where) * 8, 0, 1) * np.clip(1 - (d - where) / 1.1, 0, 1) * 0.6 * come)[:, None]
        # and the splat: the loser's colour squirts back along the frame in uneven tongues
        spray = 1.5 * (1 - np.exp(-5 * p)) * (0.55 + 0.45 * np.sin(5.1 * u + 2.3 * n)) + 0.05
        splat = np.clip((spray - d) * 9, 0, 1) * np.clip((d - 0.17) * 12, 0, 1) * np.exp(-1.5 * p)
        rgb += lose * (splat * 1.15 * k["boot"])[:, None]
        rgb += c["chalk"] * (sole * np.exp(-6 * p) * 0.7)[:, None]

    # --- the two floors --------------------------------------------------------------------
    turn = bar % 2
    ends = (np.clip((-0.77 - high) * 30, 0, 1), np.clip((high - 0.77) * 30, 0, 1))
    calm = (1 - st["ice"]) * alive
    both = s.opened > 24 or s.drops
    if not boot and calm > 0.02:
        for i in range(2):
            if i and not both:
                continue
            mine = turn == i
            thin = np.clip((np.abs(high) - 0.95) * 60, 0, 1) if not mine else 1.0
            rgb += paint[i] * (ends[i] * thin * calm * ((0.26 + 0.42 * ear.thump) if mine else 0.11))[:, None]

    # --- the freeze: one leg, one wobbling floor ------------------------------------------------
    if st["ice"] > 0.02 and not boot:
        left = s.togo if s.togo < 9 else 6.0
        sway = (0.10 + 0.16 * np.clip((8 - left) / 8, 0, 1)) * np.sin(st["wob"] * np.pi * 1.0)
        foot = f.cube.corner_xyz[3] * np.array([1, 0, 1], np.float32)
        leg = g.gaps[:, 3] + g.gaps[:, 1] < 1.10
        tilt = turned(f.cube.xyz, 0.785, sway, 0.6 * sway * np.cos(st["wob"] * 1.3), at=(foot[0], 0.95, foot[2]))
        plate = inside(slab(tilt, 0.19)) * (1 - 0.8 * leg)
        hush = np.clip((left - 0.2) / 1.5, 0, 1)  # it goes out, the leg last
        rgb += c["violet"] * (leg * (g.y < 0.62) * st["ice"] * (0.35 + 0.65 * min(1, left)) * 0.7 * alive)[:, None]
        rgb += c["brass"] * (plate * st["ice"] * hush * 0.9 * alive)[:, None]

    # --- the moves -------------------------------------------------------------------------
    who = turn if both else 0
    if who != st["turn"]:
        st["turn"], st["page"] = who, 0
        if who == 0:
            st["book"] = []
    rest = st["strokes"][-1][0] if st["strokes"] else 9
    if h.note and st["ice"] < 0.3 and rest > 0.22:
        if who == 0:
            st["n"] += 1
            move = MOVES[(st["n"] * 3 + int(h.pitch * 4)) % len(MOVES)]
            st["book"].append(move)
        else:
            move = st["book"][st["page"] % len(st["book"])] if st["book"] else MOVES[st["page"] % 8]
            st["page"] += 1
        far = move[0] * (1 if who == 0 else 1.75)
        st["strokes"] = st["strokes"][-3:] + [[0.0, who, st["dot"][who], far, move[1]]]
        st["dot"][who] = (st["dot"][who] + far) % 4
    show = k["moves"] * (1 - st["ice"]) * alive * (0.8 if boot else 1.0)
    rgb *= 1 - 0.35 * h.shine * (not boot)
    for one in st["strokes"]:
        one[0] += beats
        age, i, start, far, twin = one
        go = min(1.0, age / 0.35)
        fade = np.exp(-1.6 * max(0, age - 0.3))
        if fade < 0.03:
            continue
        reach = 0.22 if i == 0 else 0.22 + 0.95 * np.sin(np.pi * min(1, age / 1.6 + 0.12))
        near = np.clip((reach - (1 + high if i == 0 else 1 - high)) * 14, 0, 1)  # brass kicks its legs out
        for way in (1, -1) if twin else (1,):
            run = (way * np.sign(far) * (u - start)) % 4
            trail = (run < abs(far) * go) * (0.25 + 0.75 * run / abs(far)) * near
            rgb += (paint[i] * 0.75 + c["chalk"] * 0.25) * (trail * fade * 0.95 * show)[:, None]
    for i in range(2):
        if i and not both:
            continue
        now = st["dot"][i]
        for one in st["strokes"]:
            if one[1] == i:
                now = one[2] + one[3] * min(1.0, one[0] / 0.35)
        size = (0.13, 0.20)[i] * f.size
        dot = np.clip((size - _gap(u, now)) * 25, 0, 1) * ends[i]
        rgb += c["chalk"] * (dot * show * (1.25 if who == i else 0.35))[:, None]

"""A haunted mansion's roll call. Each corner post belongs to a monster: a mummy wound in slanted bandage, a wolf that is
two amber eyes and a claw mark, a bat whose violet wings hook along the top of the frame, and a phantom with half a white mask
over a crimson cape. One is called each bar, shoots up through the floor and
answers the singers, until all four are there; then the roll starts again. Those not called yet are a thread of moonlight.
At the drop all four slide to the front of the house and become a chorus line, reflected at the back: their tiles march round
that side's frame in the same step, right, right, left, stamp. Every other scene two more lines join in at the sides.
The house plays along with the beat: other windows light up on each kick, each snare is a bolt of lightning down the front,
and a crimson carpet rolls out along the floor as far as the bass is loud.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Everybody (Backstreet's Back) - Radio Edit", "artist": "Backstreet Boys", "bpm": 108.04, "seconds": 226}
SWATCHES = {"bandage": "#ffe2b0", "eyes": "#ff9a00", "wing": "#7a18ff", "mask": "#f4f8ff", "cape": "#e00024", "moon": "#1a3cff"}
KNOBS = {"monsters": Knob(1.0, 0.2, 1.3), "shadows": Knob(0.22, 0.0, 0.5)}
PADS = {"stamp": Pad("fire", "cape")}
STEPS = (1, 1, -1, 0)  # right, right, left, stamp


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    at = Place(cube)
    posts = []
    for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        a, b = np.abs(at.x - sx), np.abs(at.z - sz)
        posts.append((np.maximum(a, b), a - b))  # how far along a rail from this post, and on which side of it
    level = np.flatnonzero(np.abs(at.y) > 0.88)  # floor and roof beams
    beam = np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)[level]
    pane = (beam + 1) * 3.5
    house = np.floor(pane) * 7 + (at.y[level] > 0) * 3 + (np.abs(at.x[level]) > np.abs(at.z[level])) * 11 + ((at.x + at.z)[level] > 0) * 17
    bolts = []
    for sx in (1, -1):  # lightning: along half of the front of the roof, then down its post, jumping from strip to strip
        down = np.where(at.y > 0.88, 1 - np.abs(at.x), 1 + (1 - at.y))
        there = np.flatnonzero((at.z > 0.88) & (at.x * sx > -0.05) & ((at.y > 0.88) | (np.abs(at.x) > 0.88)))
        piece = np.floor(down[there] * 6).astype(int)
        zig = np.where(at.y[there] > 0.88, at.y[there] - 0.94, np.abs(at.x[there]) - 0.94) * np.where(piece % 2, 1, -1) > 0
        bolts.append((there[zig], down[there[zig]].astype(np.float32)))
    rooms = [np.flatnonzero(g < 1.0) for g, _ in posts]  # no monster reaches further than this
    sides = []
    for out, along in ((at.z, at.x), (at.x, -at.z), (-at.z, -at.x), (-at.x, at.z)):
        out, along = out.astype(np.float32), along.astype(np.float32)
        lit, rails = np.flatnonzero(out > 0.88), np.flatnonzero(np.abs(along) > 0.88)
        ground = np.flatnonzero((at.y < -0.9) & (out < 0.88))
        ring = (np.arctan2(at.y, along) / (2 * np.pi) % 1.0 * 8).astype(np.float32)
        sides.append((lit, ring[lit], out[lit], 6 * out[lit], np.abs(out[lit] - 1), rails, out[rails], along[rails] > 0,
                      ground, 1 - out[ground]))
    return {"hero": Hero("voice", 280, 1500), "score": Score(), "at": at, "posts": [(g[i], b[i]) for (g, b), i in zip(posts, rooms)], "rooms": rooms, "sides": sides,
            "level": level, "house": (np.sin(house * 12.9898) * 43758.5453 % 1.0), "glass": np.abs(pane % 1.0 - 0.5) < 0.36,
            "ends": np.abs(at.z[level]) < 0.88, "ground": at.y[level] < 0, "from": np.abs(beam), "bolts": bolts, "bolt": 9.0, "flip": 0,
            "party": 0, "bass": 0.0,
            "up": np.zeros(4), "bar": 0, "beat": 0.0, "place": 0.0, "goal": 0.0, "stamp": 0.0, "count": 0, "answer": 0.0}


def figure(who, y, gap, side, up, c, flap, answer):
    """One monster on its own post. ``up`` 0 to 1 is how far it has risen through the floor."""
    out = np.zeros((len(y), 3), np.float32)
    top = -1.1 + 2.25 * up
    body = (gap < 0.24) & (y < top)
    if who == 0:
        wound = (y * 3.6 + side * 2.2) % 1.0 < 0.56
        tail = (y > 0.9) & (gap > 0.24) & (gap < 0.24 + 0.55 * answer) & (up > 0.9) & (gap * 7 % 1.0 < 0.6)
        out += c["bandage"] * ((body & wound) | tail)[:, None]
    elif who == 1:
        look = (np.abs(gap - 0.44) < 0.15 + 0.06 * answer) & (y > 0.9) & (up > 0.85)
        slash = (gap < 0.24) & (np.abs(y + 0.1 + 0.9 * side) < 0.62 * up) & ((y + 1.2 * side) * 4.5 % 1.0 < 0.36)
        out += c["eyes"] * (look * 1.0 + slash * (0.65 + 0.35 * answer))[:, None]
    elif who == 2:
        reach = (0.30 + 0.62 * flap) * up
        wing = (y > 0.88) & (gap < reach) & ((gap * 3.4) % 1.0 < 0.8)
        hook = np.abs(gap - reach) < 0.07
        body = (gap < 0.24) & (y < top) & (y > 0.62 - 0.75 * flap * up - 3 * np.abs(side))
        out += c["wing"] * (wing | body)[:, None] + c["mask"] * (0.6 * (hook & (y > 0.88)))[:, None]
    else:
        half = body & (side < 0.02) & (y > -0.15) & ~((np.abs(y - 0.42) < 0.13))
        cloak = (y < min(top, -0.25)) & (gap < 0.24 + 0.5 * answer * (y < -0.9))
        out += c["mask"] * half[:, None] + c["cape"] * (cloak * 0.9)[:, None]
    return out


def line(rgb, st, s, c, k, side, hop, power):
    """The chorus line on one side of the house: eight tiles round its frame, two of each monster."""
    lit, ring, out, stripe, thin, rails, rail_out, half, ground, far = side
    gone = s.since
    if gone < 3:  # the back ones arrive: blocks run up the four side edges, one behind the other
        head = -1.15 + 2.3 * min(1.0, gone / 1.0)
        for who, tone in enumerate(("bandage", "eyes", "wing", "cape")):
            run = np.abs(rail_out - head + 0.42 * who) < 0.15
            add(rgb, c[tone], (run & (half == (who % 2 == 0))) * max(0.0, 1.5 - gone / 2), rails)
    per = 8  # a tile is half an edge long
    spot = (ring - np.float32(0.5 * st["place"] * (1 if s.drops < 3 else -1) % per)) % per
    tile, a = spot.astype(int) % 4, (spot % 1.0) * 2 - 1
    near = np.abs(a)
    size = 0.80 + 0.12 * hop
    bold = np.float32((0.68 + 0.32 * hop) * k["monsters"] * power)
    small = near < size
    add(rgb, c["bandage"], ((tile == 0) & small & ((a * 2.6 + stripe) % 1.0 < 0.55)) * bold, lit)
    add(rgb, c["eyes"], ((tile == 1) & (np.abs(near - 0.45) < 0.20 + 0.10 * st["answer"])) * bold, lit)
    add(rgb, c["wing"], ((tile == 2) & small & (near > 0.22 * (1 - hop)) & (thin < 0.02 + 0.14 * (1 - near))) * bold, lit)
    add(rgb, c["mask"], ((tile == 3) & (a > 0.02) & (a < size) & (np.abs(a - 0.42) > 0.11)) * bold, lit)
    add(rgb, c["cape"], ((tile == 3) & (a < -0.12) & (a > -size)) * bold, lit)
    # the stamp: a red crack runs back along the floor from their feet
    crack = np.abs(far - np.float32(2.6 * (1 - st["stamp"]))) < 0.22
    add(rgb, c["cape"], crack * min(1.0, 2.2 * st["stamp"]), ground)


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["up"][:] = 0
        st.update(beat=0.0, stamp=0.0, answer=0.0)
    alive = min(1.0, 4 * f.energy)
    st["beat"] = 0.0 if ear.beat else st["beat"] + beats
    st["answer"] = 1.0 if h.note else max(st["answer"] * np.exp(-beats / 0.45), 0.5 * h.level * h.shine)
    st["stamp"] *= np.exp(-beats / 0.45)
    if s.drop:
        st.update(count=-1, stamp=1.0)
    if ear.beat:
        st["count"] += 1
        step = STEPS[st["count"] % 4]
        st["goal"] += step
        if step == 0:
            st["stamp"] = 1.0
    if f.pad["stamp"].pressed:
        st["stamp"] = 1.0
    st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / 0.09))
    hop = max(0.0, 1 - 2.2 * st["beat"])
    y = at.y

    # --- the house itself, as strong as the beat
    go = s.drive * alive
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    st["party"] += ear.kick
    st["bolt"] += beats
    if ear.snap and go > 0.3:
        st["bolt"], st["flip"] = 0.0, st["flip"] + 1
    dancing = s.storm > 0.5
    if go > 0.05:
        free = st["ends"] if dancing else True  # the chorus line has the front to itself
        lit = (st["house"] + 0.381966 * st["party"]) % 1.0
        panes = st["glass"] & free & ~st["ground"] & (not dancing or s.scene % 2 == 0 and s.since > 8)
        add(rgb, c["eyes"], (panes & (lit < 0.22)) * (0.45 + 0.35 * hop) * go, st["level"])
        add(rgb, c["moon"], (panes & (lit > 0.60)) * 0.60 * go, st["level"])
        carpet = np.clip((0.10 + 0.95 * st["bass"] - st["from"]) * 16, 0, 1) * (st["ground"] & free)
        add(rgb, c["cape"], carpet * 0.80 * go, st["level"])
        if st["bolt"] < 1.0:
            there, down = st["bolts"][st["flip"] % 2]
            strike = (down < 14 * st["bolt"]) * (1 - st["bolt"]) ** 1.5
            add(rgb, c["mask"], strike * (0.6 if dancing else 1.0) * go, there)

    if dancing:
        # --- the chorus line, on the front of the house and its reflection across the hall
        for which in (0, 2) if s.scene % 2 == 0 and s.since > 8 else (0, 2, 1, 3):
            line(rgb, st, s, c, k, st["sides"][which], hop, (0.78 if which % 2 == 0 else 0.60) + 0.22 * np.exp(-s.since / 12))
        rgb *= s.light
    else:
        bar = st["count"] // 4 % 4 if s.drive > 0.3 else int(ear.beats // 8 % 4)
        full = s.drive > 0.5 and s.opened >= 16  # everybody's in the house: they take turns to lead
        for who in range(4):
            on = full or who <= bar if s.drive > 0.3 else who == bar or s.calm > 8 and who == (bar + 2) % 4
            called = who == bar  # the newest is bright, the ones already here keep time behind it
            to = 1.0 if on and alive > 0.3 else 0.0
            st["up"][who] += (to - st["up"][who]) * (1 - np.exp(-beats / (0.16 if on else 0.5)))
            gap, side = st["posts"][who]
            room = st["rooms"][who]
            if st["up"][who] > 0.02:
                flap = 0.5 + 0.5 * np.cos(np.pi * min(1.0, st["beat"]))
                picked = figure(who, y[room] - 0.10 * hop, gap, side, st["up"][who], c, flap, st["answer"])
                rgb[room] += picked * ((0.55 + 0.45 * max(st["answer"], 0.7 * hop)) * (1.0 if called else 0.65) * k["monsters"] * alive * s.hero_light)
            if not on:  # waiting: only a thin moonlit line where each one will be
                rgb[room] += c["moon"] * ((gap < 0.05) * k["shadows"] * alive * s.light)[:, None]
    f.light("stamp", c["cape"], 0.25 + 0.75 * st["stamp"])

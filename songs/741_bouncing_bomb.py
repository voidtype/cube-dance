"""Street sounds dropping into your mind: a round black bomb comes bouncing down the block. You see it as a
hole in dusk-blue street light with a brass rim and one yellow glint. It touches down in the middle of a side
and tops out up a corner post, each bounce lower than the last, with an orange ripple along the kerb. Then it
rolls into a corner and sticks. A fuse burns towards it round three edges, and for the last bar the fuse is all there
is. On the song's own accent it goes off: a thick cream square of shockwave shoots from the floor to the roof in half a
beat and leaves the posts standing in brass, then the roof comes loose, drops down them and is caught again.
The disco horns are the hero: each stab opens two opposite corners like the bells of trumpets, brass on orange.
Then the next one: a pair going opposite ways, one coming back, and four fat ones juggled on the four posts.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "329043_The_Bomb_Armand_Van_Helden_Re_Edit", "artist": "", "bpm": 125.86, "seconds": 487}
SWATCHES = {"dusk": "#1c3fae", "brass": "#ff9d0a", "orange": "#ff5a00", "flash": "#fff1c4"}
KNOBS = {"horns": Knob(1.0, 0, 1.5), "bomb": Knob(1.0, 0.5, 1.5)}
PADS = {"bang": Pad("fire", "flash")}
ROUND = 32  # beats from one bang to the next
FLOOR = [1, 5, 4, 0]  # floor corners in the order the bomb passes them


def setup(cube):
    g = Place(cube)
    fuses = []
    for end in FLOOR:  # three edges to each floor corner, from the far top one
        at, places, how_far = end ^ 7, [], []
        for i, turn in enumerate((4, 1, 2)):
            idx, along = cube.route(at, at ^ turn)
            places.append(idx), how_far.append((along + i) / 3)
            at ^= turn
        idx, far = np.unique(np.concatenate(places), return_index=True)
        fuses.append((idx, np.concatenate(how_far)[far].astype(np.float32), g.lane[idx] < 0.45, g.grain[idx] > 0.7))
    x, y, z = cube.xyz.T.astype(np.float32).copy()
    kerb = np.flatnonzero(g.up < 0.12)
    return {"hero": Hero("stab", 300, 2000), "score": Score(fade=False), "fuses": fuses, "x": x, "y": y, "z": z,
            "pairs": [np.minimum(g.gaps[:, j], g.gaps[:, j ^ 7]).astype(np.float32) for j in range(4)], "bells": [], "n": 0,
            "post": g.post, "stand": g.post | g.corner, "up": g.up.astype(np.float32), "kerb": kerb, "kerb_at": (x[kerb], z[kerb]),
            "pos": 0.0, "clock": 0.0, "beat": 0, "sum": 0.0, "had": 1e-3, "bars": np.zeros(16), "first": 0, "dark": 0.0, "bang": 99.0, "bangs": 0, "ripples": [], "street": (g.lane < 0.25) & ~g.post}


def ring(u):
    """Where on the floor square, in metres. Whole numbers are the middles of the sides."""
    u = (u + 0.5) % 4
    side, w = int(u), u % 1 * 2 - 1
    x, z = ((w, 1), (1, -w), (-w, -1), (-1, w))[side]
    return np.array([x * 1.27, -1.27, z * 1.27], np.float32)


def bounce(at):
    """Height and progress for a bomb `at` beats into its round: two beats a bounce, lower and lower."""
    n = int(at // 2)
    p = at / 2 - n
    top = 2.25 * max(0.10, 1 - n / 11.5)
    if n >= 11:  # the last one is a roll into the corner
        return 11 + 0.5 * p, 0.0
    return n + p, top * 4 * p * (1 - p)


def accent(f, st, count, beats):
    """The song hits hardest once in four bars. Find that beat, so the bang can land on it."""
    wave = f.audio.wave
    if wave is not None and len(wave):
        st["sum"] += float(np.square(np.asarray(wave)).mean()) * beats
        st["had"] += beats
    if count == st["beat"]:
        return
    slot, bars = st["beat"] % 16, st["bars"]
    loud = float(np.sqrt(st["sum"] / st["had"]))
    if st["had"] < 0.6:  # the clock was nudged: not a whole beat
        st["beat"], st["sum"], st["had"] = count, 0.0, 1e-3
        return
    bars[slot] = loud if bars[slot] == 0 else 0.6 * bars[slot] + 0.4 * loud
    st["beat"], st["sum"], st["had"] = count, 0.0, 1e-3
    top = int(bars.argmax())
    if bars.min() > 0 and bars[top] > 1.07 * np.sort(bars)[-2] and (top - st["first"]) % 16:
        st["first"] += (top - st["first"]) % 16
        st["pos"] = 0.0  # a new count, not a bang


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, k = s.ear, f.dt / s.span, f.knob
    if f.discontinuity:
        st["bells"].clear(), st["ripples"].clear()
        st.update(bang=99.0, pos=0.0, clock=0.0, beat=0, sum=0.0, had=1e-3, first=0, dark=0.0)
        st["bars"][:] = 0
    alive = min(1.0, 3 * f.energy)
    # Eight bars to a bomb, on the deck's bars if it knows them, else on the beats heard
    song = f.track
    if song and song.bar and song.beat:
        count = (song.bar - 1) * 4 + song.beat - 1
        part = 1 - (song.next_beat_in or 0) / s.span
    else:  # its own clock, pulled onto the beats it hears
        st["clock"] = 0.0 if s.drop else st["clock"] + beats
        if ear.beat:
            st["clock"] += 0.3 * (round(st["clock"]) - st["clock"])
        count, part = int(st["clock"]), st["clock"] % 1
        if s.drop:
            st["first"], st["beat"], st["bars"][:] = 0, 0, 0
        accent(f, st, count, beats)
        count = max(0, count - st["first"])
    whole = count + min(max(part, 0.0), 0.999)
    was, pos = st["pos"], whole % ROUND
    st["pos"] = pos
    st["bang"] += beats
    if (s.drop or was > 28 and pos < 4 and st["bang"] > 12) and alive > 0.4 or f.pad["bang"].pressed:
        st["bang"] = 0.0
        st["bangs"] += 1
    bang = st["bang"]
    kind = 3 if s.drops >= 2 and s.since < 34 else (0, 1, 3, 2)[st["bangs"] % 4]
    fuse_only = pos >= 28 and bang > 2
    st["dark"] += (fuse_only - st["dark"]) * (1 - np.exp(-beats / 0.25)) if bang > 0 else -st["dark"]

    # One sheet of light for each colour, mixed at the end
    n, y, up = f.cube.n, st["y"], st["up"]
    blue, orange, brass, white = (np.zeros(n, np.float32) for _ in range(4))

    # The street: a few dim blue strips, there so that something black can pass in front of them
    blue += st["street"] * float(alive * (0.15 + 0.13 * ear.thump * s.drive))

    # The horns: two opposite corners open like bells, and the pair changes with every stab
    if h.note:
        st["n"] += 1
        st["bells"] = st["bells"][-1:] + [[0.0, (st["n"] * 3) % 4, 0.55 + 0.45 * h.pitch]]
    for one in st["bells"]:
        one[0] += beats * (0.45 if h.on and one is st["bells"][-1] else 1)
        glow = float(np.exp(-one[0] / 0.36) * k["horns"] * alive) * (0.35 if bang < 0.75 else 1.0)
        if glow < 0.14:
            continue
        reach = float(0.12 + 0.25 * one[2] * (1 - np.exp(-one[0] * 9)))
        far = st["pairs"][one[1]]
        horn = far < reach
        orange += horn * (0.35 + 0.65 / reach * far) * glow
        white += (horn & (far > reach - 0.06)) * (0.9 * glow)

    # The bang: a flat square goes up the posts and throws the ceiling
    for sheet in (blue, orange, brass, white):
        sheet *= np.float32(1 - 0.92 * st["dark"])
    if bang < 13:
        rise = min(1.0, bang / 0.5)
        level = -1.3 + 2.75 * rise
        if bang < 0.75:
            for sheet in (blue, orange, brass, white):
                sheet *= 0.15
        # what it leaves standing: the posts in brass, floor to wherever it has got to
        left = float(np.exp(-max(0.0, bang - 1.5) / 3.0)) * alive
        brass += ((y < level) & st["stand"]) * (1.15 * left)
        brass += (up < 0.07) * (1.1 * alive * float(np.exp(-bang / 1.2)))
        if bang < 0.65:
            white += (np.abs(y - min(level, 1.25)) < 0.36) * (1.5 * alive)
        else:
            t = max(0.0, bang - 1.0)
            roof = 1.28 - 2.3 * abs(float(np.sin(np.pi * t / 2))) * float(np.exp(-t / 6))  # down and caught, every two beats
            slab = np.abs(y - roof) < 0.20
            fade = alive * float(np.exp(-t / 9))
            orange += slab * (1.0 * fade)
            white += slab * (0.9 * fade * float(np.exp(-(t % 2) / 0.5)))

    # The bombs
    size = 0.42 * k["bomb"]
    bombs, stuck = [], pos >= 24
    if 1.0 < pos and bang > 1.0:
        way = -1 if kind == 2 else 1
        if kind == 3 and not stuck:  # four small ones, juggled up the posts
            for j in range(4):
                p = (pos / 2 + j / 4) % 1.0
                x, _, z = f.cube.corner_xyz[FLOOR[j]]
                bombs.append((x * 0.97, -1.2 + 2.3 * max(0.2, 1 - pos / 28) * 4 * p * (1 - p), z * 0.97, 0.46 * k["bomb"]))
        else:
            u, high = bounce(min(pos, 24 - 1e-3))
            for j in range(2 if kind == 1 and not stuck else 1):
                x, low, z = ring((u if j == 0 else -u) * way + 2 * j)
                r = size * (1 + (0.10 * ear.thump + 0.25 * ((pos - 24) / 8) ** 2 if stuck else 0))
                bombs.append((x, low + high + 0.08, z, r))
        if int(pos // 2) != int(was // 2) and not stuck and kind != 3:
            st["ripples"] = (st["ripples"] + [[0.0, b[0], b[2]] for b in bombs])[-2:]
    for one in st["ripples"]:
        one[0] += beats
        if one[0] < 1.6:
            kerb, (kx, kz) = st["kerb"], st["kerb_at"]
            out = np.maximum(np.abs(kx - np.float32(one[1])), np.abs(kz - np.float32(one[2]))) - np.float32(1.5 * one[0] + 0.1)
            orange[kerb] += (np.abs(out) < 0.10) * (1.1 * alive * (1 - one[0] / 1.6))
    hot = 0.6 * ear.thump if stuck else 0.0
    four = len(bombs) == 4
    edge = 0.11 if four else 0.07
    power = alive * (1 - 0.6 * st["dark"])
    for x, high, z, r in bombs:
        dx, dy, dz = st["x"] - np.float32(x), y - np.float32(high), st["z"] - np.float32(z)
        d = np.sqrt(dx * dx + dy * dy + dz * dz) - np.float32(r)
        away = d > edge
        for sheet in (blue, orange, brass, white):
            sheet *= away
        rim = np.abs(d) < edge
        brass += rim * (1.3 * power * (1 - hot))
        orange += rim * (1.3 * power * hot)
        if four:  # these glow right through
            orange += (d <= -edge) * (0.55 * power * (0.6 + 0.4 * ear.thump))
        glint = np.square(dx + np.float32(0.35 * r)) + np.square(dy - np.float32(0.4 * r)) + np.square(dz - np.float32(0.3 * r))
        white += (glint < (0.32 * r) ** 2) * power

    # The fuse, over the last two bars
    if stuck and bombs:
        x, z = bombs[0][0], bombs[0][2]
        home = min(range(4), key=lambda j: abs(f.cube.corner_xyz[FLOOR[j]][0] - x) + abs(f.cube.corner_xyz[FLOOR[j]][2] - z))
        idx, along, strand, frizz = st["fuses"][home]
        ahead = along - np.float32((pos - 24) / 8)
        spark = np.abs(ahead) < 0.035
        orange[idx] += ((ahead > 0) & strand) * (0.55 * alive)
        white[idx] += (spark * 1.4 + ((ahead < 0) & (ahead > -0.12) & frizz) * 0.8) * alive
    rgb += np.stack((blue, orange, brass, white), 1).astype(np.float32) @ np.stack([c[v] for v in ("dusk", "orange", "brass", "flash")])
    f.light("bang", c["flash"], 0.2 + 0.8 * pos / ROUND)

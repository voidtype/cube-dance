"""The four words are four pictures on a loop, cut hard like a film. EAT: a cream plate on the floor with
a fork post and a knife post, and every syllable bites a hole out of the rim. SLEEP: a lilac pillow in the
bottom of a dark room, breathing, as two eyelids close on the posts and Zs float off it. RAVE: a box caught
by a strobe, frozen in a new pose on each beat, acid green with pink where a second dancer cuts it.
REPEAT: tape bands in the colours of the other three spin backwards, faster and faster, until the cut.

The intro shows each picture half made. A breakdown is stuck on SLEEP, with the odd dream of the plate. In
the verses the pictures are tidy and dim, and every other time round the loop the whole room has rolled over
a quarter turn. From the second chorus the plate loses its manners
and turns into teeth that snap shut on the beat.

Before a drop the tape runs out: a shrinking scrap of it whips round the frame backwards, then a beat of
black. Each drop is its own four-beat stamp. First two sheets of light crossing, thrown to a new angle on
every beat. Then cream teeth. Then an acid block with a bite out of it, somewhere else each time. Then the
teeth again, sideways, acid against pink and white where they bite through each other. The first chorus gives
each picture four beats and the next gives it two. After that the frame splits into quarters, a different
picture in each, and all four move back one place on every beat.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, slab, turned

API = 1
SONG = {"title": "Eat Sleep Rave Repeat - Original Mix", "artist": "Fatboy Slim, Riva Starr, Beardyman",
        "bpm": 128, "seconds": 326}
SWATCHES = {"plate": "#ffe2ac", "sauce": "#ff2a08", "pillow": "#6a48ff", "dream": "#c9b8ff",
            "acid": "#9dff00", "pink": "#ff0a78", "tape": "#ff8a00"}
KNOBS = {"rewind": Knob(1.0, 0.3, 2.0), "voice": Knob(1.0, 0.2, 1.4)}
PADS = {"rave": Pad("hold", "acid"), "repeat": Pad("hold", "tape")}
EAT, SLEEP, RAVE, REPEAT = range(4)


def poses(cube, count=20):
    """The dancers' freeze-frames: only the ones where the frame shows both, and where they cross."""
    rng, found = cube.rng, []
    for _ in range(400):
        a, b = rng.random(3) * 6, rng.random(3) * 6
        at, to = (rng.random(3) - 0.5) * 1.2, (rng.random(3) - 0.5) * 1.2
        pair = lambda xyz: (inside(box(turned(xyz, *a, at), 2.4, 0.5, 1.3)), inside(box(turned(xyz, *b, to), 0.5, 2.4, 1.1)))
        i, j = pair(cube.xyz[::11])  # a quick look first, or the lights freeze while this loads
        if not (0.16 < i.mean() < 0.36 and 0.10 < j.mean() < 0.30 and 0.03 < (i * j).mean() < 0.13):
            continue
        i, j = pair(cube.xyz)
        if 0.18 < i.mean() < 0.34 and 0.12 < j.mean() < 0.28 and 0.04 < (i * j).mean() < 0.12:
            found.append((i.astype(np.float32), j.astype(np.float32)))
            if len(found) == count:
                break
    return found


def crosses(cube, count=8):
    """Two thick sheets through the middle, at angles where the frame shows both and their crossing."""
    rng, found = cube.rng, []
    for _ in range(400):
        a, b = rng.random(3) * 6, rng.random(3) * 6
        pair = lambda xyz: (inside(slab(turned(xyz, *a), 0.42)), inside(slab(turned(xyz, *b), 0.42)))
        i, j = pair(cube.xyz[::11])
        if not (0.22 < i.mean() < 0.38 and 0.22 < j.mean() < 0.38 and 0.06 < (i * j).mean() < 0.14):
            continue
        i, j = pair(cube.xyz)
        if 0.24 < i.mean() < 0.36 and 0.24 < j.mean() < 0.36 and 0.07 < (i * j).mean() < 0.13:
            found.append((i.astype(np.float32), j.astype(np.float32)))
            if len(found) == count:
                break
    return found


def bitten(cube, count=4):
    """A leaning block of light with a ball bitten out of it: what's left, the edge of the bite and its bright rim."""
    found = []
    for k in range(count):
        block = slab(turned(cube.xyz, k * np.pi / 2 + 0.5, 0.0, 0.7), 1.05)
        spot = np.array([(1.2, 0.9, 1.2), (-1.2, -0.7, 1.2), (-1.2, 0.9, -1.2), (1.2, -0.7, -1.2)][k])
        d = ball(cube.xyz - spot, 1.35)
        found.append(((inside(block) * (1 - inside(d))).astype(np.float32), skin(d, 0.22).astype(np.float32),
                      skin(d, 0.11).astype(np.float32)))
    return found


class Room:
    """The cube rolled over by some quarter turns, and where the plate, the bed and the teeth are in it."""

    def __init__(self, cube, g, roll):
        x, y, z = cube.xyz.T
        for _ in range(roll):
            x, y = y, -x
        self.xyz = np.stack((x, y, z), 1).astype(np.float32)
        self.x, self.y, self.z = (self.xyz / np.abs(self.xyz).max(axis=0)).T
        axis = np.abs(np.stack((self.x, self.y, self.z), 1)).argmin(axis=1)
        self.post = g.post if roll % 2 == 0 else (axis == 1) & ~g.corner
        # the rim of the plate, walked round, so that a bite is a gap in it
        rim = self.y < -0.72
        self.rim, self.rim_xyz = np.flatnonzero(rim), self.xyz[rim]
        # the four posts with their corners, where the Zs float up
        at = {(i, j): np.flatnonzero((np.abs(x - i) < 0.45) & (np.abs(z - j) < 0.45)) for i in (-1.27, 1.27) for j in (-1.27, 1.27)}
        self.column = {k: (v, self.xyz[v]) for k, v in at.items()}
        fork = self.post & (self.x < 0) & (self.z > 0) & (self.y > -0.5)
        knife = self.post & (self.x > 0) & (self.z > 0) & (self.y > -0.5)
        tines = np.where(self.y > 0.25, (self.y * 7 % 1) < 0.5, np.abs(self.y) < 0.22)
        self.cutlery = (fork * tines + knife * (self.y > -0.1)).astype(np.float32)
        # Teeth: blocks along the jaws, and a fang down two of the four posts
        along = np.where(axis == 0, self.x, self.z)
        rail = ~self.post
        block = (along * 2.5 + 0.25 * np.sign(self.y)) % 1 < 0.62
        self.teeth = (rail & block & (np.abs(self.y) < 0.87) | self.post & (self.x * self.z > 0)).astype(np.float32)
        self.gum = (rail & (np.abs(self.y) >= 0.87) & (self.z > 0)).astype(np.float32)


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("voice", 250, 1000), "score": Score(), "at": g, "rng": cube.rng,
            "rooms": [Room(cube, g, k) for k in range(4)], "crosses": crosses(cube), "bitten": bitten(cube),
            "clock": 0.0, "bites": [], "hot": 0.0, "zs": [], "poses": poses(cube), "pose": 0,
            "spin": 0.0, "pop": 0.0, "breath": 0.0, "was": -1, "shut": 0.0, "chorus": False,
            "choruses": 0, "during": 0.0, "stamps": 0, "hit": 99.0, "togo": 99.0, "swap": False}


def eat(s, q, c, whole, thump):
    """Plate, fork, knife."""
    rim, near = q.rim, q.rim_xyz
    food, left = np.zeros(len(rim), np.float32), np.ones(len(rim), np.float32)
    for spot, age in s["bites"]:
        d = ball(near - spot, 0.42 * min(1.0, 0.3 + 4 * age))
        left *= 1 - inside(d)
        food = np.maximum(food, skin(d, 0.13) * np.exp(-0.35 * age))
    out = (whole * (0.25 + 0.75 * thump) * q.cutlery)[:, None] * c["sauce"]
    out[rim] = (0.62 * left)[:, None] * c["plate"] + (1.3 * food)[:, None] * c["sauce"]
    return out


def chomp(s, q, tooth, gum):
    """The same meal without manners: jaws that are shut on the beat and gape between beats."""
    t = s["clock"] % 1.0
    gape = 0.06 + 0.66 * np.sin(np.pi * min(1.0, max(0.0, (t - 0.12) / 0.88))) ** 0.8
    shown = q.teeth * (np.abs(q.y) > gape)
    return shown[:, None] * tooth + (0.8 * q.gum)[:, None] * gum


def sleep(s, q, c, whole):
    """Pillow, eyelids and Zs."""
    swell = 0.5 + 0.5 * np.sin(s["breath"])
    # The sleeper rolls over: every eight beats the pillow is dragged to the next corner of the bed
    turn = s["clock"] / 8 + 0.02
    side = (int(turn) + min(1.0, turn % 1.0 * 8) + 0.5) * np.pi / 2
    x, y, z = q.x * 1.3 - 0.7 * np.cos(side), q.y * 1.3 + 1.45, q.z * 1.3 - 0.7 * np.sin(side)
    puff = np.sqrt((x / 1.35) ** 2 + (y / (0.6 + 0.55 * swell)) ** 2 + (z / 1.35) ** 2)
    out = (inside(puff - 1.0) * (0.45 + 0.35 * swell))[:, None] * c["pillow"]
    out += (0.7 * skin(puff - 1.0, 0.07))[:, None] * c["dream"]  # its seam
    lid = 0.95 * (1 - s["shut"])
    lids = np.clip(1.6 - np.abs(np.abs(q.y - 0.1) - lid) / 0.05, 0, 1) * q.post * (q.z > 0)
    out += (0.8 * whole * lids)[:, None] * c["dream"]
    for corner, age in s["zs"]:
        here, spots = q.column[corner]
        d = np.abs(spots - np.array([corner[0], -0.9 + 0.42 * age, corner[1]], np.float32)).max(axis=1)
        out[here] += (inside(d - 0.17) * min(1.0, max(0.0, 1.6 - age / 3.5)))[:, None] * c["dream"]
    return out


def rave(s, c, whole):
    """Two boxes frozen by the strobe. White hot where they cut each other."""
    i, j = s["poses"][s["pose"]]
    j = j * whole
    flash = 0.4 + 0.75 * s["pop"]
    one, two = (c["pink"], c["acid"]) if s["swap"] else (c["acid"], c["pink"])  # a syllable swaps their clothes
    out = (flash * i * (1 - j))[:, None] * one + (flash * j * (1 - i))[:, None] * two
    return out + (1.1 * flash * i * j)[:, None] * np.array([1, 1, 0.85], np.float32)


def repeat(s, g, c, whole):
    """Tape bands, bent into arrows that point the way back."""
    lane = (g.around + 0.10 * np.abs(g.y) + s["spin"]) * 6
    which, part = np.floor(lane).astype(int) % 3, lane % 1
    on = (part < 0.5) * (0.8 + 0.2 * whole)
    paint = np.stack((c["tape"], c["pillow"], c["sauce"]))[which]
    head = (part < 0.09)[:, None] * c["plate"] * 0.7
    return (0.7 * on)[:, None] * paint + head


def scrap(s, g, c, into):
    """The end of the tape, whipping round the frame backwards and getting shorter until it's gone."""
    arc = np.abs((g.around + 1.75 * into * into + 0.5) % 1.0 - 0.5)
    left = 0.27 * (1 - into) + 0.035
    lane = np.floor((g.around + s["spin"]) * 12).astype(int) % 2
    out = (0.75 * (arc < left) * (lane == 0))[:, None] * c["tape"]
    return out + (0.7 * (np.abs(arc - left) < 0.02))[:, None] * c["plate"]


def stamp(s, c, beat):
    """The first four beats of a drop, a different picture for each of four drops."""
    kind = (s["stamps"] - 1) % 4
    if kind == 0:
        i, j = s["crosses"][(beat * 3 + s["stamps"]) % len(s["crosses"])]
        out = (i * (1 - j))[:, None] * c["acid"] + (j * (1 - i))[:, None] * c["pink"]
        return out + (i * j)[:, None] * np.array([1, 1, 0.85], np.float32)
    if kind == 1:
        return 1.1 * chomp(s, s["rooms"][0], c["plate"], c["sauce"])
    if kind == 2:
        left, edge, rim = s["bitten"][beat % 4]
        return (left * (1 - edge))[:, None] * c["acid"] + (edge * (1 - rim))[:, None] * c["pink"] + rim[:, None] * c["plate"]
    # Sideways, and biting right through each other
    q = s["rooms"][1 if beat % 2 == 0 else 3]
    t = s["clock"] % 1.0
    reach = 0.42 - 0.75 * np.sin(np.pi * min(1.0, max(0.0, (t - 0.3) / 0.7)))
    jaw = np.maximum(q.teeth, q.gum)
    i, j = jaw * (q.y > -reach), jaw * (q.y < reach)
    out = (i * (1 - j))[:, None] * c["acid"] + (j * (1 - i))[:, None] * c["pink"]
    return out + (i * j)[:, None] * np.array([1, 1, 0.85], np.float32)


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["bites"].clear(), st["zs"].clear()
        st["clock"] = st["during"] = 0.0
        st["choruses"], st["chorus"] = 0, False
        st["stamps"], st["hit"], st["togo"] = 0, 99.0, 99.0
    # The loop's own clock, pulled on to the beat it hears
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (np.round(st["clock"]) - st["clock"])
    was, st["chorus"] = st["chorus"], s.storm > (0.65 if st["chorus"] else 0.8)
    chorus, calm = st["chorus"], s.calm > 6
    st["during"] = st["during"] + beats if chorus else 0.0
    # The deck may start a chorus so soon after the last one that Score lets it pass
    st["hit"] += beats
    landed = st["togo"] < 0.3 and s.togo > 90 and f.energy > 0.15 and st["hit"] > 4
    st["togo"] = s.togo
    if (s.drop or landed) and st["hit"] > 2:
        st["hit"] = 0.0
        st["stamps"] += 1
    if s.drop or landed or chorus and not was:
        st["clock"] = st["during"] = 0.0
        st["choruses"] += 1
    level = st["choruses"] + int(st["during"] // 64)
    lap = 2 if level > 1 else 4
    split = chorus and (level > 2 or level == 2 and st["during"] > 32) and st["hit"] > 4
    if not chorus:
        lap = 8 if calm or s.opened < 32 else 2 if s.scene % 4 == 3 else 4
    step = int(st["clock"] + 0.04) // lap
    into = (st["clock"] + 0.04) / lap % 1.0
    # A drop opens on RAVE, the rest of the time the loop begins at the plate
    now = (step + (RAVE if chorus else EAT)) % 4
    if calm:
        now = EAT if step % 4 == 3 else SLEEP
    whole = 1.0 if s.opened >= 32 or chorus or calm else 0.0  # the intro only has half of each picture
    # Every other time round the loop the room has rolled over. Asleep, it lies still.
    rolls = 0 if calm or s.opened < 32 else int(st["clock"] + 0.04) // (lap * 8) + max(0, st["choruses"] - 1)
    q = st["rooms"][rolls % 4]
    winding = s.togo < 8 and st["hit"] > 8
    if winding:
        now, into, whole, split = REPEAT, 1 - s.togo / 8, 1.0, False  # the tape runs out before a drop
    if f.pad["rave"].held or f.pad["repeat"].held:
        now, split, winding = (RAVE if f.pad["rave"].held else REPEAT), False, False
    if now != st["was"] and not split:
        if now == EAT:
            st["bites"].clear()
        st["was"] = now

    # What each syllable does
    if h.note:
        st["hot"], st["swap"] = 1.0, not st["swap"]
        st["spin"] += 0.03  # and the tape is scratched back a notch
        if len(st["bites"]) > 5:
            st["bites"].clear()  # a clean plate
        side, along = rng.integers(0, 4), rng.uniform(-1.1, 1.1)
        spot = [(along, 1.3), (1.3, along), (along, -1.3), (-1.3, along)][side]
        st["bites"].append((np.array([spot[0], -1.25, spot[1]], np.float32), 0.0))
        if not st["zs"] or st["zs"][-1][1] > 0.7:
            st["zs"] = st["zs"][-4:] + [((float(rng.choice([-1.27, 1.27])), float(rng.choice([-1.27, 1.27]))), 0.0)]
    st["bites"] = [(p, a + beats) for p, a in st["bites"] if a < 16]
    st["zs"] = [(p, a + beats) for p, a in st["zs"] if a < 5.6]
    st["hot"] *= np.exp(-beats / 0.5)
    if ear.beat or h.note and not chorus and s.drive < 0.5 and st["pop"] < 0.2:
        st["pose"] = (st["pose"] + int(rng.integers(1, len(st["poses"])))) % len(st["poses"])
        st["pop"] = 1.0
    st["pop"] *= np.exp(-beats / 0.45)
    st["breath"] = (st["breath"] + beats * np.pi / 4) % (2 * np.pi)
    st["shut"] = min(1.0, into * 1.25) if not calm else 0.5 + 0.5 * np.sin(st["breath"] / 1.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["spin"] = (st["spin"] + way * beats * f.knob["rewind"] * (0.05 + 0.22 * into * into)) % 1.0

    alive = min(1.0, 3 * f.energy)
    draw = {EAT: lambda: chomp(st, q, 0.8 * c["plate"], c["sauce"]) if chorus and st["choruses"] > 1 else eat(st, q, c, whole, ear.thump),
            SLEEP: lambda: sleep(st, q, c, whole), RAVE: lambda: rave(st, c, whole),
            REPEAT: lambda: repeat(st, g, c, whole)}
    if st["hit"] < 4 and not (f.pad["rave"].held or f.pad["repeat"].held):
        # A drop: full colour, thrown somewhere else on each beat, over nothing at all
        beat = int(st["clock"] + 0.04)
        rgb += stamp(st, c, beat)
        rgb *= alive * (1.0 if st["hit"] < 1.6 else 0.78) * (1 - 0.35 * ((st["clock"] + 0.04) % 1.0))
        rgb *= max(s.light, min(1.0, 8 * st["hit"]))
        np.clip(rgb, 0, 1, out=rgb)
        return
    if winding:
        rgb += scrap(st, g, c, into) if s.togo > 1 else 0
    elif split:
        place = (g.quarter + int(st["clock"] + 0.04)) % 4
        for k in range(4):
            rgb += draw[k]() * (place == k)[:, None]
    else:
        rgb += draw[now]()
        if now == REPEAT and not chorus:
            # only a strip of tape shows, and it widens as the reel speeds up
            rgb *= (np.abs(q.y) > 0.72 - 0.5 * into * whole)[:, None]
    # Verses are kept low so that a chorus is really brighter
    low = 0.62 if winding or not chorus else 0.76 if split else 0.85
    rgb *= low * alive * s.light * (0.75 + 0.35 * max(ear.thump, s.storm * st["pop"]))
    # The voice: whatever is on screen burns brighter as a word lands
    rgb *= 1 + 0.8 * f.knob["voice"] * st["hot"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)

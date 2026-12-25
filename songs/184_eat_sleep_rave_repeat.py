"""The four words are four pictures on a loop, cut hard like a film. EAT: a cream plate on the floor with
a fork post and a knife post, and every syllable bites a hole out of the rim. SLEEP: a lilac pillow in the
bottom of a dark room, breathing, as two eyelids close on the posts and Zs float off it. RAVE: a box caught
by a strobe, frozen in a new pose on each beat, acid green with pink where a second dancer cuts it.
REPEAT: tape bands in the colours of the other three spin backwards, faster and faster, until the cut.

The intro shows each picture half made. A breakdown is stuck on SLEEP, with the odd dream of the plate. The
first chorus gives each picture four beats and the next gives it two. After that the frame splits into
quarters, a different picture in each, and all four move back one place on every beat.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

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
        i = inside(box(turned(cube.xyz, *a, (rng.random(3) - 0.5) * 1.2), 2.4, 0.5, 1.3))
        j = inside(box(turned(cube.xyz, *b, (rng.random(3) - 0.5) * 1.2), 0.5, 2.4, 1.1))
        if 0.18 < i.mean() < 0.34 and 0.12 < j.mean() < 0.28 and 0.04 < (i * j).mean() < 0.12:
            found.append((i.astype(np.float32), j.astype(np.float32)))
            if len(found) == count:
                break
    return found


def setup(cube):
    g = Place(cube)
    # the rim of the plate, walked round, so that a bite is a gap in it
    rim = g.y < -0.72
    return {"hero": Hero("voice", 250, 1000), "score": Score(), "at": g, "rim": np.flatnonzero(rim), "rim_xyz": cube.xyz[rim], "rng": cube.rng,
            "clock": 0.0, "bites": [], "hot": 0.0, "zs": [], "poses": poses(cube), "pose": 0,
            "spin": 0.0, "pop": 0.0, "breath": 0.0, "was": -1, "shut": 0.0, "chorus": False,
            "choruses": 0, "during": 0.0}


def eat(s, g, c, xyz, whole, thump):
    """Plate, fork, knife."""
    rim, near = s["rim"], s["rim_xyz"]
    food, left = np.zeros(len(rim), np.float32), np.ones(len(rim), np.float32)
    for i, (spot, age) in enumerate(s["bites"]):
        d = ball(near - spot, 0.42 * min(1.0, 0.3 + 4 * age))
        left *= 1 - inside(d)
        food = np.maximum(food, skin(d, 0.13) * np.exp(-0.35 * age))
    out = np.zeros((len(xyz), 3), np.float32)
    out[rim] = (0.62 * left)[:, None] * c["plate"] + (1.3 * food)[:, None] * c["sauce"]
    fork = g.post & (g.x < 0) & (g.z > 0) & (g.y > -0.5)
    knife = g.post & (g.x > 0) & (g.z > 0) & (g.y > -0.5)
    tines = np.where(g.y > 0.25, (g.y * 7 % 1) < 0.5, np.abs(g.y) < 0.22)
    stab = 0.25 + 0.75 * thump
    out += (whole * stab * (fork * tines + knife * (g.y > -0.1)))[:, None] * c["sauce"]
    return out


def sleep(s, g, c, xyz, whole, beat):
    """Pillow, eyelids and Zs."""
    swell = 0.5 + 0.5 * np.sin(s["breath"])
    p = xyz - np.array([0, -1.45, -0.55], np.float32)
    puff = np.sqrt((p[:, 0] / 1.75) ** 2 + (p[:, 1] / (0.55 + 0.35 * swell)) ** 2 + (p[:, 2] / 1.05) ** 2)
    out = (np.clip(1.15 - puff, 0, 1) ** 0.6 * (0.45 + 0.25 * swell))[:, None] * c["pillow"]
    lid = 0.95 * (1 - s["shut"])
    lids = np.clip(1.6 - np.abs(np.abs(g.y - 0.1) - lid) / 0.05, 0, 1) * g.post * (g.z > 0)
    out += (0.8 * whole * lids)[:, None] * c["dream"]
    for corner, age in s["zs"]:
        at = np.array([corner[0], -0.9 + 0.42 * age, corner[1]], np.float32)
        q = np.abs(xyz - at).max(axis=1)
        out += (inside(q - 0.17) * np.clip(1.6 - age / 3.5, 0, 1))[:, None] * c["dream"]
    return out


def rave(s, g, c, xyz, whole):
    """Two boxes frozen by the strobe. White hot where they cut each other."""
    i, j = s["poses"][s["pose"]]
    j = j * whole
    flash = 0.4 + 0.75 * s["pop"]
    out = (flash * i * (1 - j))[:, None] * c["acid"] + (flash * j * (1 - i))[:, None] * c["pink"]
    return out + (1.1 * flash * i * j)[:, None] * np.array([1, 1, 0.85], np.float32)


def repeat(s, g, c, whole):
    """Tape bands, bent into arrows that point the way back."""
    lane = (g.around + 0.10 * np.abs(g.y) + s["spin"]) * 6
    which, part = np.floor(lane).astype(int) % 3, lane % 1
    on = (part < 0.5) * (0.8 + 0.2 * whole)
    paint = np.stack((c["tape"], c["pillow"], c["sauce"]))[which]
    head = (part < 0.09)[:, None] * c["plate"] * 0.7
    return (0.7 * on)[:, None] * paint + head


def render(f, rgb):
    st, c, g, h, xyz = f.state, f.colour, f.state["at"], f.state["hero"], f.cube.xyz
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["bites"].clear(), st["zs"].clear()
        st["clock"] = st["during"] = 0.0
        st["choruses"], st["chorus"] = 0, False
    # The loop's own clock, pulled on to the beat it hears
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (np.round(st["clock"]) - st["clock"])
    was, st["chorus"] = st["chorus"], s.storm > (0.65 if st["chorus"] else 0.8)
    chorus, calm = st["chorus"], s.calm > 6
    st["during"] = st["during"] + beats if chorus else 0.0
    if s.drop or chorus and not was:
        st["clock"] = st["during"] = 0.0
        st["choruses"] += 1
    level = st["choruses"] + int(st["during"] // 64)
    lap = 2 if level > 1 else 4
    split = chorus and (level > 2 or level == 2 and st["during"] > 32) and s.since > 4
    if not chorus:
        lap = 8 if calm or s.opened < 32 else 4
    step = int(st["clock"] + 0.04) // lap
    into = (st["clock"] + 0.04) / lap % 1.0
    # A drop opens on RAVE, the rest of the time the loop begins at the plate
    now = (step + (RAVE if chorus else EAT)) % 4
    if calm:
        now = EAT if step % 4 == 3 else SLEEP
    whole = 1.0 if s.opened >= 32 or chorus or calm else 0.0  # the intro only has half of each picture
    winding = s.togo < 8 and not chorus
    if winding:
        now, into, whole = REPEAT, 1 - s.togo / 8, 1.0  # wound right back before a drop, then half a beat of black
    if f.pad["rave"].held or f.pad["repeat"].held:
        now, split = (RAVE if f.pad["rave"].held else REPEAT), False
    if now != st["was"] and not split:
        if now == EAT:
            st["bites"].clear()
        st["was"] = now

    # What each syllable does
    if h.note:
        st["hot"] = 1.0
        if len(st["bites"]) > 5:
            st["bites"].clear()  # a clean plate
        side, along = rng.integers(0, 4), rng.uniform(-1.1, 1.1)
        spot = [(along, 1.3), (1.3, along), (along, -1.3), (-1.3, along)][side]
        st["bites"].append((np.array([spot[0], -1.25, spot[1]], np.float32), 0.0))
        if not st["zs"] or st["zs"][-1][1] > 0.7:
            st["zs"] = st["zs"][-4:] + [((rng.choice([-1.27, 1.27]), rng.choice([-1.27, 1.27])), 0.0)]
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
    draw = {EAT: lambda: eat(st, g, c, xyz, whole, ear.thump), SLEEP: lambda: sleep(st, g, c, xyz, whole, into),
            RAVE: lambda: rave(st, g, c, xyz, whole), REPEAT: lambda: repeat(st, g, c, whole)}
    if split:
        place = (g.quarter + int(st["clock"] + 0.04)) % 4
        for k in range(4):
            rgb += draw[k]() * (place == k)[:, None]
    else:
        rgb += draw[now]()
        if now == REPEAT and not chorus:
            # only a strip of tape shows, and it widens as the reel speeds up
            rgb *= (np.abs(g.y) > 0.72 - 0.7 * into * whole)[:, None]
    if winding and s.togo < 0.5:
        rgb[:] = 0
    rgb *= alive * s.light * (0.75 + 0.35 * max(ear.thump, s.storm * st["pop"]))
    # The voice: whatever is on screen burns brighter as a word lands
    rgb *= 1 + 0.8 * f.knob["voice"] * st["hot"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)

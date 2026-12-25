"""A shell game on a truss: three red cups with gold rims, four places to stand, one green ball.

The growling bass is the ball. Each growl whips it along one edge to another corner, leaving a green
thread, and a cup always claps down on the corner it has just left. The intro is only gold rims
sliding in the dark, with a green glint under one. Two cups swap by looping round a face, one along
the table and one over the top. In the breakdown a single cup hangs in the air, and lifts to show
nothing. The drop deals the game at speed, then plays it with cups that snap, then with one cup as
big as the cube, then with the table tipped on its side. On the second drop there's no secret: the
table is the ceiling, the cups are glass, and there was a ball in every one.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, inside, skin

API = 1
SONG = {"title": "No Secret", "artist": "ring noord, The Upbeats", "bpm": 172, "seconds": 192}
SWATCHES = {"ball": "#18ff2c", "cup": "#ff0a12", "rim": "#ffa51e", "felt": "#2a0648"}
KNOBS = {"ball": Knob(1.0, 0.3, 1.5), "cups": Knob(1.0, 0.2, 1.3)}
PADS = {"reveal": Pad("hold", "ball"), "shuffle": Pad("fire", "rim")}
H = 1.22
# The four places on the table, going round
SPOT = np.array([[-H, -H, -H], [H, -H, -H], [H, -H, H], [-H, -H, H]], np.float32)


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    # The same game on the floor, on its side, and on the ceiling
    views = {"floor": p, "wall": p[:, [1, 0, 2]].copy(), "roof": p * np.array([1, -1, 1], np.float32)}
    return {"hero": Hero("bass", 60, 260), "score": Score(), "views": views, "rng": cube.rng,
            "seat": [0, 1, 2], "old": [0, 1, 2], "over": [False] * 3, "go": 1.0, "beats": 0,
            "at": np.array([1, 1, 1]), "was": np.array([1, 1, -1]), "fly": 1.0,
            "thread": np.zeros(cube.n, np.float32), "clap": 9.0, "clap_at": np.array([1, 1, -1]),
            "slam": 9.0, "float": 0.0, "hit": 0.0}


def box(q, x, y, z):
    """Hard-cornered and quick: how far outside the nearest side."""
    return np.maximum(np.maximum(np.abs(q[:, 0]) - float(x), np.abs(q[:, 1]) - float(y)), np.abs(q[:, 2]) - float(z))


def add(rgb, amount, colour):
    """Most lights are off, so only touch the ones that aren't."""
    lit = np.flatnonzero(amount)
    rgb[lit] += amount[lit, None].astype(np.float32) * colour


def shuffle(st):
    """Swap two neighbours round a face, or slide one into the empty place."""
    rng = st["rng"]
    st["old"], st["over"], st["go"] = list(st["seat"]), [False] * 3, 0.0
    i = int(rng.integers(3))
    here = st["seat"][i]
    there = (here + (1 if rng.random() < 0.5 else 3)) % 4
    if there in st["seat"]:
        j = st["seat"].index(there)
        st["seat"][j], st["over"][j] = here, True
    st["seat"][i] = there


def cup_at(st, i):
    """Along the table, or up a post, across the top and down again."""
    a, b = SPOT[st["old"][i]], SPOT[st["seat"][i]]
    g = min(1.0, st["go"])
    g = g * g * (3 - 2 * g)
    if not st["over"][i]:
        return a + (b - a) * g
    q = g * 3
    out = a + (b - a) * np.clip(q - 1, 0, 1)
    out[1] = -H + 2 * H * min(1.0, q, 3 - q)
    return out


def draw_cup(rgb, p, at, c, power, rim, glass=False, size=0.66):
    q = p - at.astype(np.float32)
    body = box(q, size * 0.8, size, size * 0.8)
    if glass:
        add(rgb, skin(body, 0.15) * power, c["cup"])
    else:
        add(rgb, inside(body) * (q[:, 1] > -size + 0.31) * power, c["cup"])
    mouth = inside(box(q - np.array([0, 0.17 - size + 0.22, 0], np.float32), size * 0.95, 0.13, size * 0.95))
    rgb[mouth > 0] *= (1 - mouth[mouth > 0])[:, None]
    add(rgb, mouth * rim, c["rim"])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["thread"][:] = 0
        st.update(go=1.0, fly=1.0, clap=9.0, slam=9.0)
    for k in ("fly", "clap", "slam"):
        st[k] += beats * (3.0 if k == "fly" else 1)
    raging, awake = s.storm > 0.5, min(1.0, 4 * f.energy)
    glass = s.drops >= 2 and raging or f.pad["reveal"].active
    acts = ("table", "clap", "giant", "tipped") if s.drops < 2 else ("giant", "table", "tipped", "clap")
    act = acts[s.scene % 4] if raging else "calm" if s.drive < 0.4 and s.opened > 8 else "intro"
    p = st["views"]["wall" if act == "tipped" else "roof" if s.drops >= 2 and act == "table" else "floor"]
    st["go"] += beats / (0.85 if raging else 1.8)
    st["float"] += beats
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.4)
    if s.drop:
        st["slam"] = 0.0
    if ear.beat:
        st["beats"] += 1
        if st["beats"] % 4 == 0:
            st["slam"] = 0.0
    if f.pad["shuffle"].pressed or ear.beat and st["go"] >= 0.9 and (raging or st["beats"] % 4 == 0):
        shuffle(st)

    # A growl whips the ball along one edge. The cup lands where it was.
    if h.note and st["fly"] > 1.2:
        st["was"] = st["at"].copy()
        axis = int(rng.integers(3))
        st["at"][axis] *= -1
        st["fly"] = 0.0
        st["clap"], st["clap_at"] = -0.35, st["was"]
    st["thread"] *= np.exp(-beats / 0.55)
    st["thread"][st["thread"] < 0.004] = 0
    g = min(1.0, st["fly"])
    spot = (st["was"] + (st["at"] - st["was"]) * g).astype(np.float32) * H
    if st["fly"] < 1.4:
        mid, half = (spot + st["was"] * H) / 2, np.abs(spot - st["was"] * H) / 2 + 0.15
        np.maximum(st["thread"], inside(box(st["views"]["floor"] - mid.astype(np.float32), *half)), out=st["thread"])

    cups, rim = f.knob["cups"] * awake, (0.5 + 0.5 * st["hit"]) * awake
    peek = np.zeros(len(rgb), np.float32)
    if act in ("table", "tipped", "intro"):
        for i in range(3):
            at = cup_at(st, i)
            if act == "intro":
                # Only the rims, and a glint under one
                q = p - at.astype(np.float32)
                add(rgb, inside(box(q, 0.75, 0.13, 0.75)) * (0.25 + 0.6 * st["hit"]) * awake, c["rim"])
                if s.opened > 32:
                    add(rgb, skin(box(q - np.array([0, 0.5, 0], np.float32), 0.7, 0.45, 0.7), 0.12) * 0.8 * awake, c["cup"])
                continue
            if glass:
                peek = np.maximum(peek, inside(ball(p - at.astype(np.float32), 0.42)))
            draw_cup(rgb, p, at + np.array([0, 0.35, 0]), c, cups, rim, glass)
    elif act == "clap":
        # Three cups drop on where the ball was: the last one hits, two hold the corners beside it
        fall = np.clip(-st["clap"] / 0.35, 0, 1)
        for i, flip in enumerate(((1, 1, 1), (-1, 1, -1), (1, -1, -1))):
            at = st["clap_at"] * np.array(flip) * H
            at = at * (1 - 0.45 * fall * np.array([0, 1, 0]))
            if glass:
                peek = np.maximum(peek, inside(ball(p - at.astype(np.float32), 0.42)))
            draw_cup(rgb, p, at, c, cups * (1.0 if i == 0 else 0.8), rim, glass, 0.95 if i == 0 else 0.6)
    elif act == "giant":
        # One cup as big as the cube. It lifts for three beats and slams on the fourth.
        up = np.clip((st["slam"] - 0.5) / 3.0, 0, 1) ** 1.5
        y = -1.25 + 1.7 * up
        add(rgb, inside(np.abs(p[:, 1] - y) - 0.10) * rim, c["rim"])
        stripes = (p[:, 1] > y + 0.2) & (p[:, 1] < y + (0.55 if glass else 1.1))
        add(rgb, stripes * cups * 0.85, c["cup"])
        # What's under it: a ball that rolls across the floor, cut by the frame
        a = st["float"] * np.pi / 4
        under = ball(p - np.array([np.cos(a) * 1.1, -1.2, np.sin(a) * 1.1], np.float32), 0.75)
        peek = inside(under) * (p[:, 1] < y - 0.12)
    else:
        # The breakdown: one cup hanging in the dark, tipping up to show nothing
        a = st["float"] * np.pi / 32
        at = np.array([np.cos(a) * 1.3, 0.5 * np.sin(a * 1.7), np.sin(a) * 1.3])
        q = p - at.astype(np.float32)
        add(rgb, skin(box(q, 0.9, 0.7, 0.9), 0.16) * 0.8 * awake, c["cup"])
        add(rgb, inside(box(q + np.array([0, 0.7, 0], np.float32), 1.0, 0.12, 1.0)) * 0.8 * awake, c["rim"])
        add(rgb, skin(ball(p + at.astype(np.float32), 1.0), 0.18) * (0.45 + 0.5 * h.level) * awake, c["ball"])
    if raging:
        # A thin table edge to stand on
        add(rgb, (p[:, 1] < -1.27) * 0.25 * awake, c["felt"])
    rgb *= s.light

    # The ball, on top of everything
    power = (0.3 + 0.7 * h.level) * awake * f.knob["ball"] * s.hero_light
    if act == "intro":
        power *= 0.75
    elif act == "calm":
        power *= 0.5
    size = (0.34 + 0.3 * h.level) * f.size
    orb = inside(ball(st["views"]["floor"] - spot, size))
    green = np.maximum(np.maximum(orb, peek), 0.7 * st["thread"]) * min(1.0, power)
    hide = np.maximum(orb, 0.8 * np.maximum(st["thread"], peek)) * min(1.0, 2 * power)
    lit = hide > 0
    rgb[lit] *= (1 - hide[lit])[:, None]
    add(rgb, green, c["ball"])
    rgb += (inside(ball(st["views"]["floor"] - spot, size * 0.45)) * power * 0.6 * h.level)[:, None]
    np.clip(rgb, 0, 1, out=rgb)

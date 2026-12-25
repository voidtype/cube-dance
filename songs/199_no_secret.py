"""A shell game on a truss: three red cups with gold rims, four places to stand, one green ball.

The growling bass is the ball. Each growl whips it along one edge to another corner, leaving a green
thread, and a cup always claps down on the corner it has just left. The intro is only gold rims
sliding in the dark, with a green glint under one. Two cups swap by looping round a face, one along
the table and one over the top. In the breakdown a single cup hangs in the air, and lifts to show
nothing. The first drop slams three cups down as tall as the cube and leaves one post dark for the
ball to bounce on. They shrink beat by beat into the game: at speed, then with cups that snap, then
with one cup as big as the cube, then with the table tipped on its side. The second drop is the
opposite: the cup is flung off a corner and a huge ball is under it, twice. There's no secret now. The table
is the ceiling, the cups are glass, two of them pass through each other and show green where they
cross, and at the end three balls run for it with a cup behind each.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, inside, skin, turned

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
            "slam": 9.0, "race": 9.0, "post": np.array([1, -1]), "float": 0.0, "hit": 0.0, "axis": 0, "off": np.array([-1, 1, -1]) / np.sqrt(3),
            # Three balls and the cups behind them: where each is going, came from, and was before that
            "to": np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1]]), "from": np.array([[1, 1, -1], [1, -1, 1], [-1, -1, -1]]),
            "tail": np.array([[1, -1, -1], [1, 1, 1], [1, -1, -1]])}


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


def table(rgb, p, st, colour, post, c, power):
    """The table lit as one hard-edged square, dark at the empty place, and one solid green post."""
    empty = SPOT[({0, 1, 2, 3} - set(st["old"])).pop()]
    away = np.maximum(np.abs(p[:, 0] - empty[0]), np.abs(p[:, 2] - empty[2])) > 0.8
    rgb[(p[:, 1] < -1.0) & away] = colour * power
    rgb[post] = c["ball"] * 0.85 * power


def deal(rgb, p, st, c, since, power, rim):
    """The first drop: three cups as tall as the cube, one post left dark. They shrink on the beat."""
    top = (1.5, 1.1, 0.85, 0.6, 0.4)[int(np.clip(since - 3, 0, 4))]
    blow = np.exp(-since / 0.9)
    colour = c["cup"] + (c["rim"] - c["cup"]) * blow
    empty = SPOT[({0, 1, 2, 3} - set(st["seat"])).pop()]
    table = (p[:, 1] < -1.05) & (np.maximum(np.abs(p[:, 0] - empty[0]), np.abs(p[:, 2] - empty[2])) > 1.1)
    add(rgb, table * blow * power, c["rim"])
    for i in range(3):
        x, _, z = SPOT[st["seat"][i]]
        wide = np.maximum(np.abs(p[:, 0] - x), np.abs(p[:, 2] - z))
        add(rgb, ((wide < 0.55) & (p[:, 1] > -0.86) & (p[:, 1] < top)) * power, colour)
        mouth = (wide < 0.66) & (p[:, 1] < -0.95)
        rgb[mouth] = c["rim"] * max(rim, blow * power)


def unmask(rgb, p, st, c, since, power, rim):
    """The second drop: the cup is flung off the corner where the ball is."""
    since %= 4  # twice, the second time off whichever corner the ball has run to
    u = p @ st["off"].astype(np.float32)
    y = -1.0 + 3.4 * (since / 7) ** 1.3
    add(rgb, ((u > y + 0.14) & (u < y + 1.6)) * power, c["cup"])
    add(rgb, (np.abs(u - y) < 0.12) * max(rim, np.exp(-since) * power), c["rim"])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["thread"][:] = 0
        st.update(go=1.0, fly=1.0, clap=9.0, slam=9.0)
    for k in ("fly", "clap", "slam", "race"):
        st[k] += beats * (3.0 if k == "fly" else 1)
    raging, awake = s.storm > 0.5, min(1.0, 4 * f.energy)
    reveal = f.pad["reveal"].active
    glass = s.drops >= 2 and raging or reveal
    acts = (("table", "clap", "giant", "tipped") if s.drops < 2 else
            ("table", "cross", "giant", "clap", "cross", "tipped", "chase"))
    act = acts[s.scene % len(acts)] if raging else "calm" if s.drive < 0.4 and s.opened > 8 else "intro"
    opening = s.since < 8 and raging
    if opening:
        act = "deal" if s.drops < 2 else "unmask"
    p = st["views"]["wall" if act == "tipped" else "roof" if s.drops >= 2 and act == "table" else "floor"]
    st["go"] += beats / (0.85 if raging else 1.8)
    st["float"] += beats
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.4)
    if s.drop:
        st["slam"], st["go"], st["old"], st["thread"][:] = 0.0, 1.0, list(st["seat"]), 0
        if s.drops < 2:  # the ball waits on the one post without a cup
            x, _, z = SPOT[({0, 1, 2, 3} - set(st["seat"])).pop()]
            st["at"] = np.array([np.sign(x), 1, np.sign(z)]).astype(int)
        st["was"], st["fly"] = st["at"].copy(), 1.0
        st["off"] = -st["at"] / np.sqrt(3)
    if opening and s.since - beats < 4 <= s.since:
        st["off"] = -st["at"] / np.sqrt(3)
    if ear.beat:
        st["beats"] += 1
        if st["beats"] % 4 == 0:
            st["slam"] = 0.0
            st["post"] = st["at"][[0, 2]].copy()  # the green post follows the ball once a bar
    if f.pad["shuffle"].pressed:
        st["race"] = 0.0
    if f.pad["shuffle"].pressed or ear.beat and not opening and st["go"] >= 0.9 and (raging or st["beats"] % 4 == 0):
        shuffle(st)

    # A growl whips the ball along one edge. The cup lands where it was.
    if h.note and st["fly"] > 1.2 or act == "chase" and ear.beat and st["fly"] > 2.7:  # the chase never stands still
        st["was"] = st["at"].copy()
        axis = 1 if act == "deal" else int(st["axis"] + rng.integers(1, 3)) % 3 if act == "chase" else int(rng.integers(3))
        st["at"][axis] *= -1
        st["axis"] = axis
        if act == "chase":
            # All three run, each by its own edge, never straight back into its cup
            st["tail"], st["from"] = st["from"], st["to"].copy()
            for i in (1, 2):
                st["to"][i, (axis + i) % 3] *= -1
            st["from"][0], st["to"][0] = st["was"], st["at"]
        st["fly"] = 0.0
        st["clap"], st["clap_at"] = -0.35, st["was"]
    st["thread"] *= np.exp(-beats / 0.55)
    st["thread"][st["thread"] < 0.004] = 0
    g = min(1.0, st["fly"])
    spot = (st["was"] + (st["at"] - st["was"]) * g).astype(np.float32) * H
    pack = (st["from"] + (st["to"] - st["from"]) * g).astype(np.float32) * H
    for i in range(3 if act == "chase" else 1):
        if st["fly"] >= 1.4:
            break
        here, there = (spot, st["was"] * H) if i == 0 else (pack[i], st["from"][i] * H)
        mid, half = (here + there) / 2, np.abs(here - there) / 2 + 0.15
        np.maximum(st["thread"], inside(box(st["views"]["floor"] - mid.astype(np.float32), *half)), out=st["thread"])

    cups, rim = f.knob["cups"] * awake, (0.5 + 0.5 * st["hit"]) * awake
    peek = np.zeros(len(rgb), np.float32)
    room, cores = st["views"]["floor"], []  # cores: where the cups are, for the reveal pad
    if act == "tipped" or act == "table" and s.drops >= 2:
        # On its side the post stands on the far side from the table; under the ceiling it holds it up
        x, z = (1, st["post"][1]) if act == "tipped" else st["post"]
        post = np.maximum(np.abs(room[:, 0] - x * H), np.abs(room[:, 2] - z * H)) < 0.3
        table(rgb, p, st, c["rim"] if act == "tipped" else c["cup"], post, c, cups * 0.85)
    if act in ("table", "tipped", "intro"):
        for i in range(3):
            at = cup_at(st, i)
            cores.append(at)
            if act == "intro":
                # Only the rims, and a glint under one
                q = p - at.astype(np.float32)
                add(rgb, inside(box(q, 0.75, 0.13, 0.75)) * (0.25 + 0.6 * st["hit"]) * awake, c["rim"])
                if s.opened > 32:
                    add(rgb, skin(box(q - np.array([0, 0.5, 0], np.float32), 0.7, 0.45, 0.7), 0.12) * 0.8 * awake, c["cup"])
                continue
            if glass:
                peek = np.maximum(peek, inside(ball(p - at.astype(np.float32), 0.62)))
            big = 0.95 if s.drops >= 2 or act == "tipped" else 0.85
            draw_cup(rgb, p, at + np.array([0, big - 0.31, 0]), c, cups, rim, glass and act != "tipped", big)
    elif act == "deal":
        deal(rgb, p, st, c, s.since, cups, rim)
        cores = [SPOT[k] * np.array([1, y, 1]) for k in st["seat"] for y in (0.5, -0.5)]
    elif act == "unmask":
        unmask(rgb, p, st, c, s.since, cups, rim)
        cores = list(SPOT)
    elif act == "cross":
        # Two glass cups big enough to swallow a side pass through each other, green where they cross
        a = st["float"] * np.pi / 8
        both = []
        for way in (1, -1):
            at = np.array([way * np.cos(a) * 1.25, way * 0.55, np.sin(a) * 1.25])
            body = box(turned(p, way * a * 0.5, 0.35 * way, 0.3, at), 1.0, 0.95, 1.0)
            both.append(body)
            cores.append(at)
            add(rgb, (body < -0.1) * cups * 0.9, c["cup"])
            rgb[np.abs(body) < 0.1] = c["rim"] * rim
        peek = inside(np.maximum(*both))
    elif act == "chase":
        # The balls run for it, and a cup lands on every corner they leave
        for i in range(3):
            at = (st["tail"][i] + (st["from"][i] - st["tail"][i]) * g) * H
            at[1] *= 0.7
            cores.append(at)
            draw_cup(rgb, p, at, c, cups, rim, False, 0.6)
        for i in (1, 2):
            peek = np.maximum(peek, inside(ball(p - pack[i], 0.5)))
    elif act == "clap":
        # Three cups drop on where the ball was: the last one hits, two hold the corners beside it
        fall = np.clip(-st["clap"] / 0.35, 0, 1)
        for i, flip in enumerate(((1, 1, 1), (-1, 1, -1), (1, -1, -1))):
            at = st["clap_at"] * np.array(flip) * H
            at = at * (1 - 0.45 * fall * np.array([0, 1, 0]))
            cores.append(at)
            if glass:
                peek = np.maximum(peek, inside(ball(p - at.astype(np.float32), 0.42)))
            draw_cup(rgb, p, at, c, cups * (1.0 if i == 0 else 0.8), rim, glass, 0.95 if i == 0 else 0.6)
        if s.drops >= 2:  # glass cups are thin, so the ball's post stands solid beside them
            rgb[np.maximum(np.abs(p[:, 0] - st["post"][0] * H), np.abs(p[:, 2] - st["post"][1] * H)) < 0.3] = c["ball"] * 0.8 * cups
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
        cores = list(SPOT)
    else:
        # The breakdown: one cup hanging in the dark, tipping up to show nothing
        a = st["float"] * np.pi / 32
        at = np.array([np.cos(a) * 1.3, 0.5 * np.sin(a * 1.7), np.sin(a) * 1.3])
        cores = [at]
        q = turned(p, a, 0.0, 0.7 * np.sin(a * 2), at)
        add(rgb, skin(box(q, 0.9, 0.7, 0.9), 0.2) * 0.8 * awake, c["cup"])
        add(rgb, inside(box(q + np.array([0, 0.7, 0], np.float32), 1.0, 0.12, 1.0)) * 0.8 * awake, c["rim"])
        if s.calm > 32:  # and only later, the ball: small, and always on the far side from the cup
            add(rgb, inside(ball(p + at.astype(np.float32), 0.75)) * (0.45 + 0.5 * h.level) * awake, c["ball"])
    if raging:
        # A thin table edge to stand on
        add(rgb, (p[:, 1] < -1.27) * 0.25 * awake, c["felt"])
    if reveal:  # no secret: a big green ball in every cup, whatever the scene
        for at in cores:
            peek = np.maximum(peek, inside(ball(p - np.asarray(at, np.float32), 0.95)))
    rgb *= s.light
    if st["race"] < 4:  # the shuffle pad: two gold bars race once round the cube, on opposite sides
        turn = np.arctan2(room[:, 2], room[:, 0]) - np.pi / 4 - st["race"] * np.pi / 2
        rgb[np.abs(np.sin(turn)) < 0.3] = c["rim"]

    # The ball, on top of everything
    power = (0.3 + 0.7 * h.level) * awake * f.knob["ball"] * s.hero_light
    if act == "intro":
        power *= 0.75
    elif act == "calm":
        power *= 0.5
    if reveal:
        power = max(power, 0.9 * f.knob["ball"])
    size = (0.34 + 0.3 * h.level) * f.size
    if opening:
        power = max(power, 0.85 * awake * f.knob["ball"] * s.hero_light)
        size = max(size, 0.7 if act == "deal" else 1.6 - 0.2 * (s.since % 4))
    orb = inside(ball(st["views"]["floor"] - spot, size))
    green = np.maximum(np.maximum(orb, peek), 0.7 * st["thread"]) * min(1.0, power)
    hide = np.maximum(orb, 0.8 * np.maximum(st["thread"], peek)) * min(1.0, 2 * power)
    lit = hide > 0
    rgb[lit] *= (1 - hide[lit])[:, None]
    add(rgb, green, c["ball"])
    add(rgb, inside(ball(st["views"]["floor"] - spot, min(0.3, size * 0.45))) * power * 0.6 * h.level, np.ones(3, np.float32))
    np.clip(rgb, 0, 1, out=rgb)

"""A decorator crab that takes its costume off. A lumpy thing stuck with weed, pink sponge and broken
shell creeps sideways along the dark floor, and stops dead whenever the cold search beam swings its way.

Every couple of bars it plucks off one scrap and lets it drift up a post. The drop shakes off the lot
at once and eight long bare legs, plain coral, race from under it up the posts and over the top. The
frame is the crab: two legs to a post, each its own path from the middle of the floor to the middle of
the ceiling. They gallop, scuttle sideways a pair at a time, and snap shut like claws on the snares.
Every word turns one whole leg white-hot. The second drop leaves an empty lilac shell behind on the
floor and the legs run in a winding order instead of side against side.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "12 - Take Me As I Am (with Chris Lorenzo)", "artist": "", "bpm": 176.0, "seconds": 186}
SWATCHES = {"coral": "#ff3a14", "hot": "#ffd9b8", "weed": "#12b03a", "sponge": "#ff4fa0", "shell": "#e8dcb0",
            "beam": "#8fc4ff", "moult": "#8a5cff"}
KNOBS = {"legs": Knob(1.0, 0.4, 1.4), "speed": Knob(1.0, 0.3, 2.0)}
PADS = {"shake": Pad("fire", "coral"), "freeze": Pad("hold", "beam")}
H = 1.3  # half an edge in metres
LAP, LEG = 8 * H, 4 * H  # once round the floor, and one leg from floor to ceiling
BITS = 9
SPOT = np.linspace(-0.72, 0.72, BITS)  # where each scrap sits on its back
KIND = ("weed", "sponge", "shell")


def setup(cube):
    x, y, z = np.clip(cube.xyz.T / np.abs(cube.xyz).max(axis=0)[:, None], -1, 1) * H
    nx, nz = np.abs(cube.normals[:, 0]), np.abs(cube.normals[:, 2])
    upright = (np.abs(x) > 0.8 * H) & (np.abs(z) > 0.8 * H)
    # Which side of the cube a light belongs to. On a post its two faces make two legs.
    faces_z = np.where(upright, nz >= nx, np.abs(z) >= np.abs(x))
    same = upright & (np.abs(nx - nz) < 0.05)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    faces_z = np.where(same, run % 2 == 0, faces_z)
    t = np.where(faces_z, x, z)
    side = np.where(faces_z, np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    turn = np.where(faces_z, np.where(z > 0, x, -x), np.where(x > 0, -z, z))  # goes up with the lap
    along = np.where(y < 0, np.abs(t) + y + H, 3 * H + y - np.abs(t))
    ground = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, x + H, 5 * H - x), np.where(x > 0, 3 * H - z, 7 * H + z))
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": Place(cube),
            "x": x.astype(np.float32), "z": z.astype(np.float32), "y": y.astype(np.float32),
            "leg": side * 2 + (turn > 0), "u": along.astype(np.float32),
            "floor": np.flatnonzero(y < -H + 0.42), "lap": (ground % LAP).astype(np.float32),
            "crab": 2.1, "way": 1.0, "swing": 0.3, "count": 0.0, "worn": np.ones(BITS), "loose": [],
            "bare": False, "run": 0.0, "white": np.zeros(8), "turn": 0, "step": 0, "claw": 0.0,
            "still": 0.0, "shed": None, "ago": 99.0}


def where_is(p):
    """A place on the floor, as x and z."""
    k, r = int(p // (2 * H)) % 4, p % (2 * H) - H
    return ((r, H), (H, -r), (-r, -H), (-H, r))[k]


def leg_of(p):
    """The leg a place on the floor belongs to, and how far along it that is."""
    r = p % (2 * H) - H
    return (int(p // (2 * H)) % 4) * 2 + int(r > 0), abs(r)


def let_go(st, k, speed):
    leg, u = leg_of(st["crab"] + st["way"] * SPOT[k])
    st["loose"].append([leg, u, speed, k])
    st["worn"][k] = 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    storm, u, leg = float(s.storm), st["u"], st["leg"]
    if f.discontinuity:
        st.update(loose=[], bare=False, count=0.0, shed=None, ago=99.0)
        st["worn"][:] = 1.0
        st["white"][:] = 0.0

    # Dressed or bare
    st["ago"] += beats
    go = s.drop or f.pad["shake"].pressed or (not st["bare"] and storm > 0.78)
    if go:
        if s.drops > 1:
            st["shed"] = [0.0, st["crab"]]
        for k in range(BITS):  # everything it still has on, and the rest it grew back, thrown at once
            let_go(st, k, 1.5 + 0.25 * (k % 4))
            st["loose"][-1][0] = (k * 3) % 8
        st["bare"], st["run"], st["ago"] = True, 0.0, 0.0
    elif st["bare"] and s.since > 20 and st["ago"] > 20 and (storm < 0.35 or s.togo < 40 and storm < 0.62):
        st["bare"], st["count"] = False, 0.0
    bare = st["bare"]

    if not bare:
        # The beam swings about, and always comes back to where the crab is
        st["swing"] = (st["swing"] + beats / 16) % 1.0
        cx, cz = where_is(st["crab"] % LAP)
        off = 2.3 * np.sin(TAU * st["swing"])
        look = np.arctan2(cz, cx) + off
        caught = abs(off) < 0.75 or f.pad["freeze"].active
        st["still"] += (float(caught) - st["still"]) * (1 - np.exp(-beats / 0.12))
        pace = 0.36 * (1 + np.sin(TAU * f.audio.beat)) * (0.4 + 0.6 * min(1.0, f.energy * 2))
        st["crab"] = (st["crab"] + st["way"] * pace * beats * (1 - st["still"]) * f.knob["speed"]) % LAP
        before = st["count"]
        st["count"] += beats * (f.energy > 0.06)
        if st["count"] // 8 > before // 8:
            on = np.flatnonzero(st["worn"] > 0.5)
            if len(on) > 3 and st["count"] > 15:
                let_go(st, int(on[(int(st["count"]) // 8 * 5) % len(on)]), 0.32)
        elif st["count"] < 9:
            st["worn"] = np.minimum(1.0, st["worn"] + beats / 6)
        # beam: one hard blade of cold light from the middle of the cube
        a, b = np.cos(look), np.sin(look)
        blade = np.clip((0.17 - np.abs(st["z"] * a - st["x"] * b)) / 0.03, 0, 1) * (st["x"] * a + st["z"] * b > 0.2)
        rgb += (blade * (0.30 + 0.35 * st["still"]))[:, None] * c["beam"]
        # the crab: a coral back, scraps all over it, and feet that patter while it moves
        fl = st["floor"]
        d = (st["lap"][fl] - st["crab"] + LAP / 2) % LAP - LAP / 2
        back = np.clip((0.62 - np.abs(d)) / 0.03, 0, 1) * 0.5
        paint = back[:, None] * c["coral"]
        for k in np.flatnonzero(st["worn"] > 0.05):
            size = (0.085 + 0.03 * (k % 2)) * st["worn"][k]
            lump = np.abs(d - st["way"] * SPOT[k]) < size
            paint[lump] = c[KIND[k % 3]] * (0.95 if k % 2 else 0.7)
        feet = np.abs(np.abs(d) - 0.92 - 0.07 * np.sin(TAU * f.audio.beat)) < 0.05
        paint[feet] = c["coral"] * (1 - 0.7 * st["still"])
        eyes = np.abs(np.abs(d) - 0.10) < 0.045
        paint[eyes] = paint[eyes] * (1 - h.level) + c["hot"] * h.level
        rgb[fl] = rgb[fl] * (back[:, None] < 0.1) + paint
    else:
        first = st["ago"] < 3
        act = 0 if first else int(st["ago"] // 32) % 4
        wind = s.drops > 1 or st["ago"] > 160
        if ear.beat:
            st["step"] += 1
        if ear.snap and st["claw"] < 0.45:
            st["claw"] = 1.0
        st["claw"] *= np.exp(-beats / 0.55)
        st["run"] += beats * f.knob["speed"]
        k = leg.astype(np.float32)
        if first:  # all eight shoot out from under it
            head = LEG * (1 - np.exp(-1.3 * st["ago"])) + 0.5
            tail = LEG * max(0.0, st["ago"] - 0.8) / 3.2
            band = (u < head) & (u > max(tail, head - 2.4))
            hue = band.astype(np.float32)
        elif act == 1:  # sideways, a pair at a time, with a dark knee
            here = st["step"] % 8
            lead = (leg == here) | (leg == (here + 4) % 8)
            last = (leg == (here - 1) % 8) | (leg == (here + 3) % 8)
            knee = np.abs(u - LEG * 0.55) > 0.16
            hue = (lead * 1.0 + last * 0.35) * knee
        elif act == 2:  # claws: the jaws on two opposite posts shut on the snare, then ease open
            jaw = 0.12 + 1.05 * (1 - st["claw"])
            post = (leg + 1) // 2 % 4  # the two legs either side of a corner
            pick = post % 2 == (st["step"] // 8) % 2
            y = st["y"]
            hue = (pick & (np.abs(y) > jaw) & (np.abs(u - LEG / 2) < 1.9)) * 1.0
            hue += (~pick & (np.abs(y) < 0.10)) * 0.5
        else:  # the gallop: up and over, left legs against right, or winding round
            lag = k / 8 if wind else (leg % 2) * 0.5
            lap = 2.0 if act == 0 else 1.5
            span = LEG + 1.5
            head = (st["run"] / lap / 1.5 + lag) % 1.0 * span
            if act == 3:
                head = np.where(leg // 2 % 2 == 0, head, span - head)
            hue = np.clip((head - u) / 0.04, 0, 1) * np.clip((u - head + 1.5) / 0.04, 0, 1)
        rgb += (hue * (0.72 + 0.20 * ear.thump) * f.knob["legs"])[:, None] * c["coral"]

    # The empty shell it left behind
    if st["shed"]:
        st["shed"][0] += beats
        d = np.abs((st["lap"] - st["shed"][1] + LAP / 2) % LAP - LAP / 2)
        husk = (np.abs(d - 0.75) < 0.12) | (np.abs(d - 0.30) < 0.07)
        rgb += (husk & (st["y"] < -H + 0.42))[:, None] * c["moult"] * 0.7 * min(1.0, 3 - st["shed"][0] / 32)
        if st["shed"][0] > 90:
            st["shed"] = None

    # Scraps on their way up
    for one in st["loose"]:
        one[1] += one[2] * beats
        sway = 0.05 * np.sin(one[1] * 7)
        bit = (leg == one[0]) & (np.abs(u - one[1] - sway) < 0.15)
        rgb[bit] = c[KIND[one[3] % 3]]
    st["loose"] = [one for one in st["loose"] if one[1] < LEG]
    rgb *= s.light

    # Each word turns the next leg white-hot
    st["white"] *= np.exp(-beats / 0.8)
    if bare:
        if h.note:
            st["turn"] = (st["turn"] + 3) % 8
            st["white"][st["turn"]] = 1.0
        glow = st["white"][leg] * (np.abs(u - LEG / 2) < 1.75) * s.hero_light
        rgb *= (1 - 0.9 * glow)[:, None]
        rgb += glow[:, None] * c["hot"]
    f.light("shake", c["coral"], 0.4 + 0.6 * bare)

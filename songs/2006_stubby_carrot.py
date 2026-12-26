"""A stubby carrot that won't come up. Its feathery green tuft pokes out of the front top corner and gets
yanked on every kick, while the ground, brown clods packed into the frame, bulges and holds on. In a
breakdown the carrot glows underground and its pale root hairs creep along the floor. The drop pulls it
clean out through the roof: a short fat orange cone that fills the top corner, then tapers away to its tip
and leaves a carrot-shaped hole. After that it's loose, and hops from corner to corner, tip first,
throwing dirt. The next drop pulls up the whole row, one corner after another.
Each stab of the riff whips the leaves out along one rail or the other and lights a ring on the root."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stubby - Original Mix", "artist": "Tyler Michaud/Mat Zo", "bpm": 128, "seconds": 472}
SWATCHES = {"root": "#ff5a00", "shoulder": "#ff9a1c", "leaf": "#2fd01a", "tip": "#c9ff4a",
            "soil": "#7a3208", "hair": "#ffd9a0"}
KNOBS = {"soil": Knob(1.0, 0, 1.6), "leaves": Knob(1.0, 0, 1.5)}
PADS = {"yank": Pad("fire", "leaf"), "loose": Pad("hold", "root")}
LONG = 1.75      # tip to shoulder
GROUND = 0.62    # where the soil stops
HOME = 1.14      # the carrots stand this far out, on the posts
ROUND = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32) * HOME


def setup(cube):
    p = cube.xyz
    cell = np.floor((p + 2) / 0.17).astype(int)
    clod = np.sin(cell @ np.array([12.9898, 78.233, 37.719])) * 43758.5453 % 1.0
    return {"hero": Hero("stab", 200, 1100), "score": Score(), "at": Place(cube),
            "p": [p[:, i].astype(np.float32) for i in range(3)],
            "clod": clod.astype(np.float32), "far": [np.hypot(p[:, 0] - a, p[:, 2] - b).astype(np.float32) for a, b in ROUND],
            "tug": 0.0, "speed": 0.0, "loose": 0.0, "whip": 0.0, "side": 1, "ring": 9.0, "hops": 0.0,
            "waves": [], "sway": 0.0, "grow": 0.0, "pulled": 1}


def carrot(s, x0, z0, tip, fat=1.0):
    """How much each light is in a carrot whose tip is at that height, how far up it, and how far from its axis."""
    x, y, z = s["p"]
    up = y - tip
    d = np.hypot(x - x0, z - z0)
    h = up / LONG
    wide = 0.16 + (1.15 * np.clip(h, 0, 1) ** 1.3) * fat
    wide = wide * np.sqrt(np.clip((1.16 - h) / 0.16, 0, 1))   # a round shoulder
    body = np.clip((wide - d) / 0.03, 0, 1) * (h > 0)
    return body, h, d


def paint(rgb, s, c, body, h, power, ring):
    """Orange, with the dark creases a carrot has, and a hot ring running down it."""
    crease = 0.35 + 0.65 * ((h * 7.0) % 1.0 > 0.22)
    hot = np.clip(1 - np.abs(h - (1.1 - ring)) / 0.09, 0, 1)
    tone = c["root"] + (c["shoulder"] - c["root"]) * np.clip(h * 1.5 - 0.7, 0, 1)[:, None]
    rgb += tone * (body * crease * power)[:, None]
    rgb += c["hair"] * (body * hot * power * 0.8)[:, None]


def leaves(rgb, s, c, x0, z0, crown, power, whip, side, sway):
    x, y, z = s["p"]
    up = y - crown
    a, b = np.abs(x - x0), np.abs(z - z0)
    d = np.maximum(a, b)
    reach = np.where(a > b, 0.50 + sway + whip * (side > 0), 0.50 - sway + whip * (side < 0))
    near = (up > 0) * (d < 0.12 + reach * np.clip(up * 3.0, 0, 1))
    barb = ((d * 1.0 + 0.55 * y) * 7.5) % 1.0 < 0.52          # slanted, like a feather
    end = np.clip(1 - (reach - d) / 0.18, 0, 1)
    rgb += c["leaf"] * (near * (barb + 0.0) * power)[:, None]
    rgb += c["tip"] * (near * end * power * (0.35 + 1.6 * whip))[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["p"]
    if f.discontinuity:
        st["waves"].clear()
        st.update(loose=0.0, tug=0.0, speed=0.0, grow=0.0, ring=9.0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else 1

    out = s.since < 24 or s.storm > 0.42 and s.drops > 0 or f.pad["loose"].held
    st["loose"] = 1.0 if out else st["loose"] * np.exp(-beats / 1.0)
    loose = st["loose"] > 0.5
    if s.drop:
        st["pulled"] = s.drops
        st["hops"], st["waves"] = 0.0, [[0.0, 0]]
    # The yank: a spring the kick stretches and the ground pulls back
    if (ear.beat and s.drive > 0.4) or f.pad["yank"].pressed:
        st["speed"] += 1.5
        if not loose:
            st["waves"] = st["waves"][-2:] + [[0.0, 0]]
    st["speed"] += (-60 * st["tug"] - 9 * st["speed"]) * min(beats * 0.45, 0.05)
    st["tug"] = float(np.clip(st["tug"] + st["speed"] * beats * 0.9, -0.08, 0.45))
    st["sway"] += beats * way * 0.12
    st["ring"] += beats * 1.5
    st["whip"] *= np.exp(-beats / 0.45)
    if h.note:
        st["whip"], st["side"], st["ring"] = 0.75, -st["side"], 0.0
    st["grow"] = min(1.0, st["grow"] + beats / 48) if s.calm > 2 else st["grow"] * np.exp(-beats / 2)
    sway = 0.10 * np.sin(6.283 * st["sway"])
    night = 1 - s.drive

    # The soil: clods with gaps between, and dark where a carrot sits
    hump = np.zeros_like(y)
    for w in st["waves"]:
        w[0] += beats
        far = st["far"][w[1]]
        hump += np.clip(1 - np.abs(far - 2.4 * w[0]) / 0.22, 0, 1) * max(0.0, 1 - w[0] / 1.5)
    top = GROUND + 0.35 * hump
    earth = (y < top) * ((st["clod"] < 0.30) * (0.42 + 0.30 * st["clod"] * 3) + (hump > 0.1) * (st["clod"] < 0.6) * hump * 0.9)
    soil = earth * k["soil"] * alive * (0.55 + 0.45 * s.drive)

    carrots, tufts = [], []
    if not loose:                                   # planted, and staying that way
        tip = GROUND - LONG - 0.05 + st["tug"] + 0.12 * s.storm
        body, up, _ = carrot(st, *ROUND[0], tip)
        soil = soil * (1 - body)
        shown = np.clip((y - GROUND + 0.22) / 0.03, 0, 1)            # only the crown is out
        lit = np.clip((st["grow"] * 1.25 - up) * 12, 0, 1) * night * 0.55 * ((up * 9) % 1 < 0.6)
        carrots.append((body * np.maximum(shown, lit), up, 0.9))
        tufts.append((*ROUND[0], tip + LONG, 0.85))
        if st["grow"] > 0.02:                        # root hairs feel their way along the floor
            d = np.abs(x - HOME) + np.abs(z - HOME)
            path = (y < -1.2) * (d < 5.0 * st["grow"])
            tail = np.clip(1 - (5.0 * st["grow"] - d) / 0.9, 0.12, 1)
            rgb += c["hair"] * (path * tail * night * 0.55 * alive)[:, None]
    elif s.since < 8:                                # the drop: up and out through the roof
        t = s.since
        row = 1 if st["pulled"] % 2 else 4
        for i in range(row):
            u = t - i * (1.0 if row > 1 else 0.0)
            if row > 1 and u < 0:
                rise = 0.12
            else:
                rise = 0.62 + 0.45 * min(1, u * 5) + (0.24 * u if row == 1 else 0.38 * u) + 0.10 * ear.thump
            tip = GROUND - LONG + rise
            body, up, _ = carrot(st, *ROUND[i], tip, 1.75 if row == 1 else 1.15)
            hole, _, _ = carrot(st, *ROUND[i], GROUND - LONG)
            soil = soil * (1 - hole)
            carrots.append((body, up, 1.0))
            if tip + LONG < 1.3:
                tufts.append((*ROUND[i], tip + LONG, 0.9))
            if row > 1 and ear.beat and 0 <= u < 0.6:
                st["waves"] = st["waves"][-2:] + [[0.0, i]]
        # Dirt goes flying: clods thrown up the frame in a hard-edged front, then raining back
        high = -1.3 + 5.2 * (t / 4) * (2 - t / 2) if t < 4 else -2.0
        thrown = (np.abs(y - high) < 0.42) * (st["clod"] > 0.45) * (1 - t / 5 if t < 5 else 0.0)
        soil = np.maximum(soil * (1 + 0.8 * np.exp(-t)), thrown * 1.7 * alive)
        # and the leaves, dragged through the roof, streak out along the top to the far corners
        gone = np.abs(x - HOME) + np.abs(z - HOME)
        streak = (y > 1.2) * np.clip((t * 2.6 - gone) * 9, 0, 1) * np.clip(1 - (t * 2.6 - gone) / 2.2, 0, 1)
        rgb += c["leaf"] * (streak * ((gone * 5) % 1 < 0.6) * 1.1 * alive)[:, None]
    else:                                            # loose
        st["hops"] += beats * way * 0.5
        n, part = int(st["hops"]), st["hops"] % 1.0
        go = np.clip((part - 0.35) / 0.65, 0, 1)
        scene = (s.scene + (st["pulled"] > 1)) % 3
        hop = 1.9 * 4 * go * (1 - go)
        if ear.beat and part < 0.3:
            st["waves"] = st["waves"][-1:] + [[0.0, n % 4]]
        if scene == 0:                               # one, hopping round the corners
            a, b = ROUND[n % 4], ROUND[(n + 1) % 4]
            places = [(*(a + (b - a) * go), -1.25 + hop * 0.75)]
        elif scene == 1:                             # two, seesawing: one comes up as the other goes down
            lift = 0.5 - 0.5 * np.cos(np.pi * (n % 2 + np.clip(part * 3, 0, 1)))
            places = [(*ROUND[0], -1.3 + 1.5 * lift), (*ROUND[2], 0.2 - 1.5 * lift)]
        else:                                        # a row of four, one jumps on each beat
            who = int(st["hops"] * 2) % 4
            u = st["hops"] * 2 % 1.0
            places = [(*ROUND[i], -2.75 + (2.6 * np.sin(np.pi * u) if i == who else 0.0)) for i in range(4)]
        for x0, z0, tip in places:
            body, up, _ = carrot(st, x0, z0, tip, 0.25 if scene == 2 else 1.0)
            soil = soil * (1 - body)
            carrots.append((body, up, 0.95))
            if tip + LONG < 1.25:
                tufts.append((x0, z0, tip + LONG, 0.8))
        soil = soil * (y < -0.55)                    # the ground has dropped away
    rgb += c["soil"] * soil[:, None]
    rgb *= s.light
    for body, up, power in carrots:
        paint(rgb, st, c, body, up, power * alive * s.hero_light * (0.75 + 0.25 * ear.thump), st["ring"])
    for x0, z0, crown, power in tufts:
        leaves(rgb, st, c, x0, z0, crown, power * alive * k["leaves"] * s.hero_light, st["whip"], st["side"], sway)
    f.light("yank", c["leaf"], 0.3 + 0.7 * ear.thump)

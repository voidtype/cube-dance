"""Won't you take me to: the arctic town that had to move, church and all.

A rust-red timber church with every window lit creeps along the floor rails on tiny wheels, one jerk
a beat, with the yellow houses queueing behind it. Two dots in orange vests walk backwards in front
and lift the phone line over its spire, which stands up whenever the church passes a post. The riff
is the town's windows: every note switches one on, up in the four towers. At the drop the brakes are
off, and the whole street comes rolling down over the roof line, down a post and round the bend.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Funky Town", "artist": "Lipps Inc.", "bpm": 122.72, "seconds": 236}
SWATCHES = {"rust": "#d01c06", "house": "#ff9d0a", "window": "#ffdf8a", "vest": "#ff4a00", "wire": "#4f9dff",
            "wheel": "#e8f0ff"}
KNOBS = {"windows": Knob(1.0, 0.2, 1.5), "town": Knob(0.9, 0.2, 1.4)}
PADS = {"brakes off": Pad("fire", "vest")}


def lap(p, q):
    m = np.maximum(np.maximum(np.abs(p), np.abs(q)), 1e-3)
    a, b = p / m, q / m
    top, right, low = b >= np.abs(a), a >= np.abs(b), -b >= np.abs(a)
    return np.where(top, (a + 1) / 2, np.where(right, 1 + (1 - b) / 2, np.where(low, 2 + (1 - a) / 2, 3 + (b + 1) / 2)))


def setup(cube):
    x, y, z = cube.xyz.T
    order = np.sort(np.abs(cube.xyz), axis=1)
    heart = order[:, 1] > 1.2
    floor, roof = np.flatnonzero(y < -0.95), np.flatnonzero(y > 0.95)
    hills = []
    for corners in ((6, 7, 3, 1, 5, 4), (2, 3, 7, 5, 1, 0)):  # along the roof, down a post, along the floor
        legs = [cube.route(a, b) for a, b in zip(corners, corners[1:])]
        idx = np.concatenate([i for i, _ in legs])
        u = np.concatenate([n + along for n, (_, along) in enumerate(legs)]).astype(np.float32)
        hills.append((idx, u, heart[idx]))
    posts = []
    for foot in (1, 5, 4, 0):  # in the order the church passes them
        idx, up = cube.route(foot, foot ^ 2)
        posts.append((idx, up.astype(np.float32), heart[idx]))
    return {
        "hero": Hero("lead", 380, 1300), "score": Score(),
        "floor": floor, "street": lap(x[floor], z[floor]).astype(np.float32), "sill": y[floor] > -1.2,
        "floor_heart": heart[floor], "roof": roof, "line": lap(x[roof], z[roof]).astype(np.float32),
        "roof_heart": heart[roof], "hills": hills, "posts": posts,
        "step": 6, "at": 0.35, "roll": 0.0, "since": 99.0, "notes": [], "count": 0, "hop": 0.0, "ring": 0.0,
    }


def parade(c, rel, heart, beat, hop, houses, wide=0.21, glow=0.60):
    """The street seen from its front end: the church, then a queue of houses. Colours for each light."""
    out = np.zeros((len(rel), 3), np.float32)
    church = (rel > 0) & (rel < 0.50)
    pane = church & (np.abs((rel - 0.02) % 0.16 - 0.08) < 0.032) & (rel > 0.06)
    out[church] = c["rust"]
    out[pane] = c["window"] * (0.75 + 0.5 * hop)
    out[(rel > -0.035) & (rel < 0.03)] = c["wheel"]  # the cross on the front
    r = rel - 0.62
    n = np.floor(r / 0.32)
    q = r - n * 0.32
    house = (n >= 0) & (n < houses) & (q < wide)
    up = (n + beat) % 2 == 0  # every other house is in the air
    out[house & (heart | up | (wide > 0.25))] = c["house"] * glow
    out[house & up & (np.abs(q - wide / 2) < 0.035)] = c["window"] * (0.6 + 0.7 * hop)
    out[house & ~up & (np.abs(q - wide / 2) < 0.035)] = 0
    return out


def render(f, rgb):
    st, c, k, h = f.state, f.colour, f.knob, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    town = k["town"] * alive
    if f.discontinuity:
        st["notes"].clear()
        st["since"] = 99.0
    if ear.beat:
        st["step"] += 1
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.4)
    st["at"] += (st["step"] / 16 - st["at"]) * (1 - np.exp(-beats / 0.12))
    if s.drop or f.pad["brakes off"].pressed:
        st["since"], st["roll"] = 0.0, 1.7  # the church is already over the edge
    st["since"] = min(99.0, st["since"] + beats)
    big = 1.0 if st["since"] < 24 else float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    small = 1 - big
    beat, hop, at = st["step"], st["hop"], st["at"]

    if small > 0.02:  # --- the move, at a creep ---
        idx, w = st["floor"], st["street"]
        rel = (at + 0.25 - w + 1.0) % 4 - 1.0
        rgb[idx] += parade(c, rel, st["floor_heart"], beat, hop, 5) * (small * town)
        under = (rel > 0) & (rel < 2.1) & ~st["sill"]
        rgb[idx[under & (w * 24 % 1 < 0.28)]] = c["wheel"] * (0.55 * small * town)
        for j in range(2):  # two in orange vests, walking backwards, one foot at a time
            stride = 0.03 * ((beat + j) % 2) * hop
            vest = np.abs(rel + 0.17 + 0.13 * j + stride) < 0.032
            rgb[idx[vest]] = c["vest"] * ((0.8 + 0.4 * hop * ((beat + j) % 2)) * small * town)
        idx, w = st["roof"], st["line"]
        rel = np.abs((at - w + 2) % 4 - 2)
        wire = st["roof_heart"] & (rel < 1.15) & (rel > 0.24)
        rgb[idx[wire]] += c["wire"] * (0.42 * small * town)
        rgb[idx[np.abs(rel - 0.24) < 0.03]] = c["vest"] * (small * town)  # and two up there, holding it
        for j, (idx, up, heart) in enumerate(st["posts"]):
            close = abs((at - j + 2) % 4 - 2)
            if close < 0.34:  # the spire goes by
                tall = min(1.0, 1.5 * (1 - close / 0.34))
                spire = (up < tall) & (heart | (up < 0.55 * tall))
                rgb[idx[spire]] += c["rust"] * (0.9 * small * town)
                rgb[idx[np.abs(up - tall) < 0.03]] = c["wheel"] * (small * town)

    if big > 0.02:
        scene = s.scene % 3 if s.drops < 2 else (s.scene + 1) % 3 if s.drops > 2 else (0, 2, 1)[s.scene % 3]
        if st["since"] < 8:
            scene = 0
        if scene == 0:  # --- brakes off ---
            first = (max(1, s.drops) - 1 + s.scene // 3) % 2
            st["roll"] += beats * (0.75 if 1.9 < st["roll"] % 7.4 < 3.1 else 0.48)
            for j in range(1 if s.drops < 2 else 2):  # the next time, the street next door goes too
                idx, u, heart = st["hills"][(first + j) % 2]
                head = (st["roll"] + 3.7 * j) % 7.4
                rel = head - u
                light = parade(c, rel, heart, beat, hop, 13, 0.26, 1.0)
                gaps = (rel > 0.5) & (rel < 4.9) & heart & (light[:, 0] == 0)
                light[gaps & ((u * 25 + st["roll"] * 9) % 1 < 0.4)] = c["vest"]  # sparks off the brakes
                rgb[idx] = np.maximum(rgb[idx], light * (big * town * 1.1))
                bend = round(head - 0.2)  # the steeple leans into each corner
                if 0 < bend < 5 and abs(head - 0.2 - bend) < 0.3:
                    lean = (np.abs(u - bend) < 0.16) & (rel > 0)
                    rgb[idx[lean]] = c["rust"] * (1.2 * big * town)
        elif scene == 1:  # --- the new square: everybody hops ---
            for j, (idx, up, heart) in enumerate(st["posts"]):
                mine = (beat + j) % 2 == 0
                floor = 0.20 * hop if mine else 0.0
                spire = j == beat // 8 % 4
                tall = floor + (0.92 if spire else 0.52)
                body = (up > floor) & (up < tall) & (heart | (up < floor + 0.45))
                pane = body & (np.abs((up - floor) % 0.17 - 0.085) < 0.03)
                rgb[idx[body]] += c["rust" if spire else "house"] * (0.8 * big * town)
                rgb[idx[pane]] = c["window"] * ((0.4 + 0.8 * hop * mine) * big * town)
                if spire:
                    rgb[idx[np.abs(up - tall) < 0.03]] = c["wheel"] * (big * town)
            idx, w = st["floor"], st["street"]
            road = st["floor_heart"] & ((w * 6 - at * 6) % 1 < 0.3)
            rgb[idx[road]] += c["vest"] * (0.8 * big * town)
        else:  # --- the ring road: two streets, one on the floor and one overhead ---
            st["ring"] += beats * 0.22
            for name, w, heart, way in (("floor", st["street"], st["floor_heart"], 1), ("roof", st["line"], st["roof_heart"], -1)):
                rel = (way * (st["ring"] - w)) % 4
                rgb[st[name]] += parade(c, rel, heart, beat, hop, 5) * (big * town)

    rgb *= s.light

    # --- the riff: a window for every note, in the four towers -----------------------
    if h.note:
        st["count"] += 1
        n = st["count"]
        st["notes"] = st["notes"][-4:] + [[0.0, (0, 1, 3, 2)[n % 4], 0.14 + 0.18 * int(np.clip(h.pitch * 5, 0, 4))]]
    for i, note in enumerate(st["notes"]):
        note[0] += beats
        ringing = i == len(st["notes"]) - 1 and h.on
        glow = 1.25 if ringing else 1.25 * np.exp(-max(0.0, note[0] - 0.2) / 0.45)
        if glow < 0.03:
            continue
        idx, up, heart = st["posts"][note[1]]
        off = np.abs(up - note[2])
        pane = (off < 0.075) & (off > 0.008)  # with a glazing bar across it
        near = off < 0.11
        rgb[idx[near & ~pane]] *= 1 - min(1.0, glow)
        rgb[idx[pane]] = np.maximum(rgb[idx[pane]], c["window"] * (glow * k["windows"] * s.hero_light))
    st["notes"] = [n for n in st["notes"] if n[0] < 4]
    np.minimum(rgb, 1.0, out=rgb)

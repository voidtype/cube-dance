"""You are here. Three hairlines, one for each direction, slide about the frame in pale grey hunting
for one spot, and a tangerine pin hangs over it, coming down a notch at a time. In the breakdown a
dotted blue route draws itself the long way round the cube, six edges, to the top of the same post.
The drop drives the pin into the floor on every single beat, always in the same place, and each blow
sends a square out from it: two bars leave the pin, go round one face and meet at the far corner,
first the floor, then one wall, then the other, and all three on the big ones. The place never changes. Only the squares do.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Right Here, Right Now - CamelPhat Radio Edit", "artist": "Fatboy Slim, CAMELPHAT", "bpm": 123, "seconds": 214}
SWATCHES = {"grey": "#b9c4d2", "pin": "#ff5200", "hot": "#ffc080", "route": "#0f6cff"}
PADS = {"stamp": Pad("fire", "pin"), "route": Pad("hold", "route")}
PIN = 5  # the bottom corner that is always "here"


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    here = np.sign(np.asarray(cube.corner_xyz)[PIN]).astype(np.float32)
    off = np.abs(p - here) / 2  # 0 at the pin, 1 across the cube, along each axis
    faces = []
    for a in (1, 0, 2):  # the floor, then the two walls
        b, d = [k for k in range(3) if k != a]
        idx = np.flatnonzero(off[:, a] < 0.13)
        faces.append((idx, (off[idx, b] + off[idx, d])))
    # The walk, as one long coordinate. It ends above the pin.
    path = [PIN ^ 2 ^ v for v in (3, 1, 5, 7, 6, 4, 0)]
    walk, best = np.full(cube.n, -9, np.float32), np.full(cube.n, 9.0, np.float32)
    ends = np.asarray(cube.corner_xyz)
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        idx, along = cube.route(a, b)
        axis = (4, 2, 1).index(a ^ b)
        rest = [k for k in range(3) if k != axis]
        away = np.linalg.norm(cube.xyz[idx][:, rest] - ends[a][rest], axis=1)
        closer = away < best[idx]
        walk[idx[closer]], best[idx[closer]] = i + along[closer], away[closer]
    post = np.flatnonzero((off[:, 0] < 0.13) & (off[:, 2] < 0.13))
    onto = np.flatnonzero(walk > -1)
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "p": p, "here": here, "faces": faces,
            "far": off.sum(axis=1), "post": post, "high": off[post, 1], "walk": walk[onto], "onto": onto,
            "aim": np.array([-0.5, 0.4, 0.2]), "goal": np.array([0.3, -0.2, -0.6]), "count": 0, "since": 9.0,
            "face": 0, "drawn": 0.0, "flow": 0.0, "pin": 1.0, "sing": 0.0, "squares": []}


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, storm = s.ear, f.dt / s.span, s.storm
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(squares=[], drawn=0.0, count=0, since=9.0)
    st["since"] += beats
    st["sing"] += (h.level * h.shine - st["sing"]) * (1 - np.exp(-f.dt / 0.07))
    sing = st["sing"]
    drop = storm > 0.35 and s.since < 900
    calm = s.calm > 6 and not drop
    scene, again = s.scene % 4, s.drops >= 2
    grey, pin, hot = c["grey"], c["pin"], c["hot"]
    p, here = st["p"], st["here"]

    if s.drop:
        st["squares"], st["count"], st["face"] = [], 0, 0
    if ear.beat:
        st["count"] += 1
        every = 1 if drop and scene == 2 else 2 if drop else 4
        if st["count"] % every == 0:  # the hairlines try somewhere else, and now and then they're right
            right = st["count"] % (every * 4) == 0
            st["goal"] = here * 0.64 if right else rng.uniform(-0.64, 0.64, 3)
    stamp = f.pad["stamp"].pressed or s.drop or ear.beat and drop
    if stamp:
        st["since"] = 0.0
        # One square a blow. The first blow of a drop, and of every other bar, sends out all three.
        big = s.drop or st["count"] % 8 == 0
        st["squares"] = st["squares"][-3:] + [[0.0, k] for k in (range(3) if big else (st["face"] % 3,))]
        st["face"] += 1

    # --- the hairlines: where each one crosses the frame, a thin hard mark ---
    st["aim"] += (st["goal"] - st["aim"]) * (1 - np.exp(-beats / (0.18 if drop else 0.55))) * abs(way)
    if not calm and (not drop or scene in (2, 3)):
        close = np.exp(-2.5 * np.abs(st["aim"] - here * 0.64).max())
        for k in range(3):
            line = np.abs(p[:, k] - st["aim"][k]) < 0.05 * f.size
            rgb += (line * alive * (0.45 + 0.35 * ear.thump + 0.3 * close))[:, None] * grey

    # --- the dotted route, the long way round ---
    walking = calm or f.pad["route"].held
    st["drawn"] = min(6.0, st["drawn"] + beats * 6 / 28) if walking else max(0.0, st["drawn"] - beats * 1.5)
    st["flow"] += way * beats * 0.25
    if st["drawn"] > 0.02:
        w = st["walk"]
        dots = ((w * 6 - st["flow"] * 2) % 1.0 < 0.5) & (w < st["drawn"])
        tip = np.clip(1 - np.abs(w - st["drawn"]) / 0.12, 0, 1) * (st["drawn"] < 5.9)
        wave = 0.35 + 0.65 * np.square(np.cos(np.pi * (w - st["flow"]) / 3.5))
        rgb[st["onto"]] += (dots * wave * (0.55 + 0.5 * sing) * alive)[:, None] * c["route"] + tip[:, None] * grey

    # --- the squares the blows send out ---
    for one in st["squares"]:
        one[0] += beats
        age = one[0]
        if age > 4:
            continue
        idx, d = st["faces"][one[1]]
        # Out in jolts of an eighth of a side, not a glide
        front = np.floor(min(2.05, 2.05 * (1 - (1 - min(1, age / 0.85)) ** 2)) * 8) / 8 + 0.02
        bar = (d < front) & (d > front - 0.55)
        left = (d < front) * 0.55 * np.exp(-max(0.0, age - 0.5) / 0.9)
        tone = pin if again and scene % 2 == 0 else grey
        rgb[idx] += (bar * (age < 1.0) * 0.95 + left)[:, None] * tone
    if drop and scene in (1, 3):  # the shock goes through everything, a hard thin shell from the same spot
        age = f.audio.beat
        front = np.floor(3.2 * age * 6) / 6
        shell = (np.abs(st["far"] - front) < 0.09) * (1 - age) * 0.9
        rgb += shell[:, None] * (c["route"] if again else grey)
    rgb *= s.light

    # --- the pin, last and hottest, always on the same post ---
    post, high = st["post"], st["high"]
    if drop or st["since"] < 1:
        b = f.audio.beat
        lift = 0.62 * np.sin(np.pi * min(1, max(0, b - 0.12) / 0.62) / 2) ** 2 if b < 0.74 else 0.62 * (1 - ((b - 0.74) / 0.26) ** 2)
        st["pin"] = lift
        long = 0.34 + 0.2 * sing
        blow = np.exp(-st["since"] / 0.3)
        body = (high > lift - 0.02) & (high < lift + long)
        rgb[post] *= 0.0
        rgb[post] += (body * (0.8 + 0.3 * sing))[:, None] * pin + ((high < lift + 0.1) & body)[:, None] * hot
        spot = np.clip((0.12 + 0.20 * blow - st["far"]) * 40, 0, 1)
        rgb += (spot * (0.35 + 0.65 * blow))[:, None] * pin
    else:
        # Down a notch every other beat, then back up to try again. In the breakdown it waits up there.
        notch = (st["count"] // 2 % 8) / 8
        goal = 0.86 if calm else 0.86 - 0.7 * notch
        st["pin"] += (goal - st["pin"]) * (1 - np.exp(-beats / 0.1))
        gap = np.abs(high - st["pin"])
        size = 0.05 + 0.16 * sing
        rgb[post] *= np.clip(gap / size - 1, 0, 1)[:, None]
        glow = (gap < size) * (0.5 + 0.6 * max(sing, 0.6 * ear.thump)) * alive
        rgb[post] += glow[:, None] * pin * s.hero_light + ((gap < size * 0.35) * sing * alive * s.hero_light)[:, None] * hot
        mark = np.clip((0.09 - st["far"]) * 40, 0, 1) * (0.3 + 0.3 * ear.thump) * alive  # the X on the floor
        rgb += (mark * s.hero_light)[:, None] * pin
    np.clip(rgb, 0, 1.2, out=rgb)

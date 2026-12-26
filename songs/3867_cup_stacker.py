"""The fastest cup stacker in the world, alone in her bedroom. Nine pastel plastic cups wait nested in a
sleeve on one front post. Every note of the sweet tune flicks one out to its place: four mint along the
floor, four peach up the posts, one big baby blue one on top. When all nine stand they flash, a new best time,
and are flicked down into a sleeve on the other post. Before a drop they're put away until one is left.
At the drop the cups land mouth down and there is something under each one: the growl lifts their rims on
jagged red teeth and the snare claps them shut. Then the whole front is one mouth, biting up and down; then
the posts are ugly towers of cups snapping out of step, which is where the second drop starts; then the mouth
bites sideways. Whenever the sweet tune
comes back over it they are only cups again, trembling slightly.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Scary Monsters and Nice Sprites", "artist": "Skrillex", "bpm": 140.0, "seconds": 243}
SWATCHES = {"mint": "#5cffb0", "peach": "#ff9a62", "baby": "#6fb4ff", "rim": "#fff4ea", "tooth": "#ff1206"}

# Places round the front, 0 to 4: up the left post, along the head, down the right, back along the floor
SLOT = np.array([3.80, 3.20, 3.60, 3.40, 0.33, 2.67, 0.67, 2.33, 1.50])
WIDE = np.array([0.17] * 4 + [0.22] * 4 + [0.46])
KIND = ("mint",) * 4 + ("peach",) * 4 + ("baby",)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    face = np.flatnonzero(np.abs(z) > 0.95)
    fx, fy = x[face], y[face]
    side = np.argmin(np.stack((np.abs(fx + 1.15), np.abs(fy - 1.15), np.abs(fx - 1.15), np.abs(fy + 1.15))), axis=0)
    lap = np.choose(side, (fy + 1.3, fx + 1.3, 1.3 - fy, 1.3 - fx)) / 2.6
    lap = (side + np.clip(lap, 0, 0.999)).astype(np.float32)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    odd = run % 2 == 1
    off = np.stack([(lap - a + 2) % 4 - 2 for a in SLOT])          # how far each light is from each place
    unit = np.abs(off).argmin(axis=0)
    u = off[unit, np.arange(len(face))] / WIDE[unit]
    u = np.where(side == 2, -u, u)                                 # rims are at the lower end on both posts
    order = np.argsort(lap, kind="stable")
    shade = np.where(z[face][order] > 0, 1.0, 0.55).astype(np.float32)[:, None]
    fang = (np.where(np.abs(y) > 0.95, x, y) * 7.7 + 0.5 * odd) % 1 < 0.62
    paint = np.array([[int(SWATCHES[k][a:a + 2], 16) / 255 for a in (1, 3, 5)] for k in KIND], np.float32)[unit]
    post = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    level = np.flatnonzero((np.abs(y) > 0.95) & (np.abs(z) > 0.95))
    tower = ((x[post] > 0) * 1 + (z[post] < 0) * 2).astype(int)
    return {"growl": Hero("bass", 45, 420), "sweet": Hero("lead", 300, 1400), "score": Score(),
            "face": face, "unit": unit, "u": u.astype(np.float32),
            "odd": odd, "fang": fang, "face_fang": fang[face], "face_odd": np.where(odd[face], 0.09, -0.09),
            "order": face[order], "sorted": lap[order], "shade": shade, "paint": paint * (np.abs(u) < 0.56)[:, None],
            "post": post, "py": y[post], "tower": tower,
            "level": level, "lx": x[level], "front": np.where(z > 0.95, 1.0, 0.45).astype(np.float32),
            "is_up": np.zeros(9, bool), "from": np.full(9, 0.5), "age": np.full(9, 99.0), "ghost": np.zeros(9),
            "count": 0, "building": True, "hand": 0, "gap": 9.0, "best": 99.0, "clap": 99.0, "jolt": np.zeros(4),
            "only": 1.0, "cups": True, "bite": 0.0}


def sleeve(i, hand):
    """Where a cup sits when they're nested, on the left or the right post."""
    return 0.16 + 0.085 * i if hand == 0 else 2.84 - 0.085 * i


def flick(st):
    """One cup up into the pyramid, or one down into the sleeve."""
    st["gap"] = 0.0
    if st["building"]:
        i = st["count"]
        st["count"] += 1
        if st["count"] == 9:
            st["building"], st["best"] = False, 0.0
            st["hand"] ^= 1
        st["from"][i], st["is_up"][i], st["ghost"][i] = sleeve(i, st["hand"] ^ (st["count"] == 9)), True, 1.0
    else:
        st["count"] -= 1
        i = st["count"]
        st["from"][i], st["is_up"][i] = SLOT[i], False
        st["building"] = st["count"] == 0
    st["age"][i] = 0.0


def cups(f, st, rgb, shake, level, bright):
    """The lights are sorted by how far round they are, so each cup is one slice of them."""
    c, order = f.colour, st["order"]
    out = np.zeros((len(order), 3), np.float32)
    done = np.exp(-st["best"] / 0.7)

    def parts(a, b):
        for turn in (-4, 0, 4):                         # it may lie across the place where 4 is 0 again
            if b + turn > 0 and a + turn < 4:
                k, n = np.searchsorted(st["sorted"], (a + turn, b + turn))
                yield out[k:n]

    for i in range(9):                                  # what's left in the eye where each one stood
        if st["ghost"][i] > 0.05:
            for part in parts(SLOT[i] - WIDE[i] / 2, SLOT[i] + WIDE[i] / 2):
                np.maximum(part, c[KIND[i]] * (0.24 * st["ghost"][i]), out=part)
    for i in range(9):
        go = min(1.0, st["age"][i] / 0.4)
        go = go * go * (3 - 2 * go)
        up = st["is_up"][i]
        goal = SLOT[i] if up else sleeve(i, st["hand"])
        away = (goal - st["from"][i] + 2) % 4 - 2
        at = (st["from"][i] + away * go + shake * 0.012 * np.sin(f.t * 43 + i * 2.1)) % 4
        size = go if up else 1 - go
        half = 0.5 * (0.05 + (WIDE[i] - 0.05) * size) + 0.10 * np.sin(np.pi * go) * (go < 1)   # a smear in flight
        fresh = np.exp(-st["age"][i] / 0.5)
        body = c[KIND[i]] * (0.42 + 0.30 * level + 0.5 * fresh) + c["rim"] * (0.7 * done * up)
        for part in parts(at - half, at + half):
            np.maximum(part, body, out=part)
        for a in (at - half, at + half - 0.022):
            for part in parts(a, a + 0.022):
                part += c["rim"] * (0.35 + 0.6 * fresh)
    rgb[order] += out * st["shade"] * np.float32(bright)


def render(f, rgb):
    st, c = f.state, f.colour
    growl, sweet = st["growl"], st["sweet"]
    s = st["score"].follow(f, growl)
    ear, beats = s.ear, f.dt / s.span
    sweet.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["is_up"][:], st["age"][:], st["ghost"][:] = False, 99.0, 0.0
        st.update(count=0, building=True, only=1.0, cups=True, best=99.0, clap=99.0)
    alive = min(1.0, 5 * f.energy)
    st["age"] += beats
    st["gap"] += beats
    st["best"] += beats
    st["clap"] += beats
    st["ghost"] *= np.exp(-beats / 14)

    heavy = ear.drive > 0.5 and s.drive > 0.4
    wild = heavy and s.storm > 0.6
    # Is the sweet tune on top, with nothing growling under it?
    tune = 1.0 if not wild else 1.0 if sweet.held > 0.55 and s.since > 32 else 0.0
    st["only"] += (tune - st["only"]) * (1 - np.exp(-beats / (0.15 if not wild or s.since < 1 else 2.0)))
    if s.drop:
        st["only"] = 0.0
    st["cups"] = st["only"] > (0.4 if st["cups"] else 0.65)
    away = s.togo < 8 and not wild

    if st["cups"]:
        step = sweet.note or heavy and ear.beat
        if away:                                        # put away, one after another, until one is left
            if st["count"] > 1 and st["gap"] > 0.45 and f.energy > 0.05:
                st["building"] = False
                flick(st)
        elif step and st["gap"] > 0.22 and alive > 0.2:
            flick(st)
        shake = 1.0 if wild else 0.8 * ear.lift + 0.15
        cups(f, st, rgb, shake, sweet.level, alive * (0.6 if away else 1.0))
        if wild:                                        # the drums still kick the floor under them
            level = st["level"]
            rgb[level] += c["tooth"] * (0.5 * ear.thump * (st["fang"] & (st["odd"]))[level] * st["front"][level] * alive)[:, None]
        rgb *= max(s.light, 0.9 * s.hero_light) if away else s.light
        return

    # --- something under each one
    goal = max(growl.level, 0.75 * ear.thump)
    st["bite"] += (goal - st["bite"]) * (1 - np.exp(-f.dt / 0.045))
    if ear.snap and st["clap"] > 0.9:
        st["clap"] = 0.0
    if ear.beat:
        st["jolt"] = f.cube.rng.uniform(-0.16, 0.16, 4)
    clap = np.exp(-st["clap"] / 0.3)
    shut = np.clip(1.2 - st["clap"] / 0.4, 0, 1)        # a clap holds them closed a moment
    lift = st["bite"] * (1 - shut)
    act = (s.scene + 2 * max(0, s.drops - 1)) % 4      # the second drop starts with the towers
    fang, odd, front = st["fang"], st["odd"], st["front"]
    landed = np.exp(-s.since / 0.6)

    if act == 0:                                        # nine cups, nine mouths
        face, u, unit = st["face"], st["u"], st["unit"]
        inn = np.abs(u) < 0.56
        open_ = np.clip(lift * (1.15 - 0.35 * ((unit + ear.beats) % 3 == 0)), 0, 1)
        line = -0.56 + 0.86 * open_ + st["face_odd"] * (open_ > 0.12)
        cup = inn & (u > line)
        tone = 0.55 + 0.5 * clap + 0.6 * landed
        out = st["paint"] * (cup * np.float32(tone))[:, None]
        out += c["rim"] * ((cup & (u < line + 0.10)) * (0.4 + 0.6 * clap))[:, None]
        out += c["tooth"] * ((inn & (u <= line) & st["face_fang"]) * 1.15)[:, None]
        rgb[face] += out * (front[face] * alive)[:, None]
    elif act in (1, 3):                                 # one mouth, up and down or side to side
        jaw, at, rest = (st["post"], st["py"], st["level"]) if act == 1 else (st["level"], st["lx"], st["post"])
        edge = 1.22 * (1 - max(lift, shut)) + np.where(odd[jaw], 0.13, -0.03)
        over = np.abs(at) - edge
        red = over > 0
        tip = red & (over < 0.16)
        rgb[jaw] += (c["tooth"] * (red * (0.75 + 0.35 * st["bite"]))[:, None]
                     + c["rim"] * (tip * 0.8 + (np.abs(at) < 0.28) * clap)[:, None]) * (front[jaw] * alive)[:, None]
        gum = fang[rest] & odd[rest]                    # its lips are what's left of the cups
        rgb[rest] += (c["mint"] if act == 1 else c["peach"]) * (gum * (0.30 + 0.6 * ear.thump) * front[rest] * alive)[:, None]
    else:                                               # ugly towers, snapping out of step
        post, tower = st["post"], st["tower"]
        y = st["py"] + st["jolt"][tower] + 1.35
        high = np.clip((y / 0.9).astype(int), 0, 2)
        u = y / 0.9 - high
        mine = (high + tower + ear.beats) % 2 == 0      # every other mouth, and they swap on the beat
        open_ = np.where(mine, lift, 0.25 * lift)
        line = 0.08 + 0.78 * open_ + np.where(odd[post], 0.08, -0.05) * (open_ > 0.1)
        cup = (u > line) & (u < 0.93)
        for k, name in enumerate(("mint", "peach", "baby")):
            rgb[post] += c[name] * ((cup & (high == k)) * (0.6 + 0.5 * clap + 0.6 * landed) * front[post] * alive)[:, None]
        rgb[post] += c["tooth"] * ((u > 0.04) & (u <= line) & fang[post])[:, None] * (1.15 * front[post] * alive)[:, None]
        level = st["level"]
        half = np.sign(st["lx"]) == (1 if ear.beats % 2 else -1)
        rgb[level] += c["tooth"] * ((half & fang[level]) * max(ear.thump, clap) * front[level] * alive)[:, None]
    rgb *= s.light

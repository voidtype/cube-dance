"""An antlion's pit. The top square is the rim of a hole in yellow sand, the posts are its sliding walls, and
along the floor wait a pair of crimson jaws. Small black ants walk the rim, one step for each note of the bass
line. Now and then one slips at a post, scrabbles back up, and goes down in a spill of sand. Snap: one less.

Drop: sand is flicked up all four posts at once and the whole queue comes down with it, three snaps and a rest,
like the bass. Then they fall one post after another, in crossed pairs, or with the rim itself sinking a step a
snap. In the second drop there's another pair of jaws in the roof and the ants fall both ways from the middle.
In a breakdown the sand goes violet with dusk, one last yellow ant walks round, and the jaws breathe.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Another One Bites The Dust - A Skillz Remix", "artist": "Queen vs The Miami Project", "bpm": 120.0,
        "seconds": 331}
SWATCHES = {"sand": "#ffd02e", "glare": "#fff2b0", "jaw": "#d0082c", "dusk": "#4a18c8"}


def setup(cube):
    x, y, z = np.clip(cube.xyz01, 0, 1).T
    lo, hi = 0.14, 0.86
    # Round the square: 0-1 the front, 1-2 the right, 2-3 the back, 3-4 the left. Posts stand at whole numbers.
    u = np.select([z > hi, x > hi, z < lo], [x, 2 - z, 3 - x], 3 + z).astype(np.float32)
    side = np.minimum(x, 1 - x) < lo
    deep = np.minimum(z, 1 - z) < lo
    which = np.select([(x < 0.5) & (z > 0.5), (x > 0.5) & (z > 0.5), (x > 0.5) & (z < 0.5)], [0, 1, 2], 3)
    middle = np.minimum(x, 1 - x)
    return {"hero": Hero("bass", 45, 240), "score": Score(), "x": x, "y": y, "z": z, "u": u, "which": which,
            "post": side & deep, "rim": y > hi, "floor": y < lo, "in": middle, "bite": deep,
            "teeth": (middle * 13) % 1.0 < 0.62, "lane": Place(cube).lane, "rng": cube.rng,
            "ants": [], "falls": [], "shut": 0.0, "snap": 9.0, "run": 0.0, "kick_up": 9.0, "count": 0, "sink": 0.0,
            "stroll": 0.5, "walk": 0.5, "lip": y > 0.985, "meals": 0}


def apart(a, b):
    return np.abs((a - b + 2) % 4 - 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["ants"], st["falls"], st["kick_up"] = [], [], 9.0
    alive = min(1.0, 4 * f.energy)
    y, u, which, post = st["y"], st["u"], st["which"], st["post"]
    storm = s.storm > 0.6 and s.drive > 0.35
    dusk = float(np.clip((s.calm - 2) / 4, 0, 1))
    act = (s.scene + (3 if s.drops % 2 == 0 else 0)) % 4 if storm else -1
    both = storm and s.drops > 1 and act != 3  # jaws in the roof as well
    st["snap"] += beats
    st["kick_up"] += beats

    # --- who falls, and when
    if s.drop:
        st["count"], st["falls"], st["kick_up"], st["sink"], st["ants"] = 0, [], 0.0, 0.0, []
        st["snap"] = 0.0
    elif ear.beat:
        st["count"] += 1
    n = st["count"]
    if storm:
        if ear.beat or s.drop:
            place = n % 4  # three snaps and a rest
            if place < 3 and not s.drop:
                st["snap"] = 0.0
                st["meals"] += 1
                st["sink"] = place + 1.0
            if place == 3:
                st["sink"] = 0.0
            if place != 2:  # the next beat has a snap, so somebody has to be on the way down
                k = n // 4
                who = {0: (0, 1, 2, 3), 1: ((n + k) % 4,), 2: ((n % 2), n % 2 + 2), 3: ()}[act]
                if s.since < 8:
                    who = (0, 1, 2, 3)
                st["falls"] += [[0.0, p, 1.0] for p in who]
    else:
        st["sink"] = 0.0
        if ear.beat and s.drive > 0.4:
            if not st["ants"] and n % 4 == 0:
                st["ants"] = [[st["stroll"] + v] * 2 for v in (-0.6, -0.36, -0.12, 0.12, 0.36, 0.6)]
            elif st["ants"] and not st["falls"] and n % 4 == 1:
                gaps = [abs(a[0] - round(a[0])) for a in st["ants"]]
                a = st["ants"].pop(int(np.argmin(gaps)))
                st["falls"].append([0.0, int(round(a[0])) % 4, 3.0])
    if h.note:
        st["stroll"] = (st["stroll"] + 0.17)
        for a in st["ants"]:
            a[1] += 0.17
    st["walk"] += (st["stroll"] - st["walk"]) * (1 - np.exp(-beats / 0.09))
    for a in st["ants"]:
        a[0] += (a[1] - a[0]) * (1 - np.exp(-beats / 0.09))

    # --- the sand
    level = h.level
    st["run"] += beats * (0.5 + 0.8 * ear.rumble)
    grains = ((y * 3 + st["run"] + st["lane"]) % 1.0) < 0.16
    slope = post & grains & ~(st["rim"] | st["floor"])
    rgb += c["sand"] * (slope * 0.30 * alive * s.drive * (0.3 if storm else 1.0))[:, None]

    if act == 3:  # the rim itself comes down, a step for each snap
        depth = st["sink"] * 0.27
        ring = np.abs(y - (1 - depth - 0.05)) < 0.075
        rgb += c["sand"] * (ring * (0.55 + 0.45 * level) * alive)[:, None]
        rim = st["rim"] & ~ring
        rgb += c["sand"] * (rim * 0.08 * alive)[:, None]
    elif both:
        ring = np.abs(y - 0.5) < 0.05
        rgb += c["sand"] * (ring * (0.35 + 0.6 * level) * alive)[:, None]
    else:
        # Only the stretch the queue is on catches the light, and it moves along with them
        glow = (0.16 + 0.70 * level) * (1 - dusk) * alive
        rgb += c["sand"] * (st["rim"] * (glow * (apart(u, st["walk"] % 4) < 0.70)))[:, None]
        rgb += c["dusk"] * (st["lip"] * (0.55 * dusk * alive * (0.6 + 0.4 * level)))[:, None]
    if st["ants"] and dusk < 0.9 and not storm:
        for a in st["ants"]:
            gap = apart(u, a[0] % 4)
            rgb[st["rim"] & (gap < 0.075)] = 0
            rgb[st["rim"] & (gap >= 0.075) & (gap < 0.10)] += c["glare"] * (0.35 * level * alive * (1 - dusk))
    if dusk > 0.05:
        one = st["rim"] & (apart(u, st["walk"] % 4) < 0.09)
        rgb[one] = c["sand"] * (dusk * alive * (0.45 + 0.55 * level))

    # --- sand flicked up all four posts on the drop
    up = st["kick_up"]
    if up < 2.2:
        top = min(1.0, up * 2.2)
        tail = float(np.clip((up - 0.7) * 0.9, 0, 1))
        burst = post & (y < top) & (y > tail)
        rgb += c["sand"] * (burst * 0.95)[:, None]
        rgb += c["glare"] * ((post & (np.abs(y - top) < 0.07)) * float(up < 0.6))[:, None]

    # --- the ones that slip
    keep = []
    for fall in st["falls"]:
        fall[0] += beats
        t, p, long = fall
        if t >= long:
            if long > 1:
                st["snap"] = 0.0
                st["meals"] += 1
            continue
        keep.append(fall)
        if long > 1:  # slip, scrabble back, slide
            d = 0.38 * min(1.0, t / 0.5) if t < 1 else 0.38 - 0.16 * (t - 1) + 0.03 * np.sin(t * 40) if t < 2 else 0.22 + 0.78 * (t - 2) ** 2
        else:
            d = t ** 1.8
        mine = post & (which == p)
        for way in ((1, -1) if both else (0,)):
            at = 0.5 + way * 0.5 * d if way else 1 - d
            off = (y - at) * (-way if way else 1)  # behind it is where it came from
            spill = mine & (off > -0.06) & (off < 0.10 + 0.32 * min(1.0, 2 * d))
            rgb[spill] = c["sand"] * (alive * s.light * 0.95)
            edge = mine & (off > -0.10) & (off <= -0.06)
            rgb[edge] = c["glare"] * (alive * s.light)
            rgb[mine & (np.abs(off) < 0.055)] = 0
    st["falls"] = keep
    rgb *= s.light

    # --- the jaws: open a little with the bass, shut in an instant
    t = st["snap"]
    shut = 1.0 if t < 0.16 else float(np.exp(-(t - 0.16) / 0.13))
    breathe = 0.5 + 0.5 * np.sin(f.t / s.span * np.pi / 4)
    rest = 0.17 + 0.05 * level + 0.10 * dusk * breathe
    length = rest + (0.51 - rest) * shut
    hot = float(np.exp(-t / 0.22))
    power = (0.22 + 0.45 * level + 0.33 * hot) * max(0.3 * float(f.energy > 0.03), alive) * s.hero_light
    for part in ((st["floor"], st["rim"]) if both else (st["floor"],)):
        jaw = part & st["bite"] & (st["in"] < length) & (st["teeth"] | (st["in"] < 0.14))
        rgb[jaw] = c["jaw"] * power
        tip = jaw & (st["in"] > length - 0.07)
        rgb[tip] = (c["jaw"] * (1 - hot) + c["glare"] * hot) * max(power, hot * s.hero_light * min(1.0, alive))
    np.clip(rgb, 0, 1, out=rgb)

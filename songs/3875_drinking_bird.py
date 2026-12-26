"""The glass drinking bird on a bar in Ibiza, as big as the cube. It pivots in the middle: a turquoise top hat and
a yellow beak on one end, a coral bulb on the other, so when the hat rolls along the roof the bulb rolls along
the floor the opposite way. Pink liquid creeps from the bulb up towards the head, and with every phrase the bird
tips a bit lower. It never quite reaches the glass.

Drop: the beak goes in. It ducks once for every na, a ring runs out over the water each time, then it swings up
dripping and does it again as if it had just thought of it. Later a second bird drinks from the other side, and
later still it forgets to stop and goes right over the top. In a breakdown it nods off, almost upright.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It Goes Like) Nanana (Original Mix", "artist": "Peggy Gou", "bpm": 130, "seconds": 367}
SWATCHES = {"hat": "#00d8c4", "beak": "#ffc21a", "bulb": "#ff4a30", "pink": "#ff3fa0", "water": "#1478ff",
            "foam": "#d8fff6"}
PI = np.pi
SIP = 1.98                                # how far over it has to go to get its beak wet


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    floor = np.flatnonzero(y < -1.02)
    return {"hero": Hero("voice", 350, 1000), "score": Score(), "at": at,
            "round": np.arctan2(x, y).astype(np.float32),      # 0 on the roof, a quarter turn at the glass
            "face": z > 0.9,
            "floor": floor, "spread": [np.hypot(x[floor] - side * 1.3, z[floor]) for side in (1, -1)],
            "glass": [np.flatnonzero((x * side > 0.9) & (np.abs(z) > 0.85) & (y < -0.45)) for side in (1, -1)],
            "glass_posts": np.flatnonzero((x > 0.9) & (np.abs(z) > 0.85)),
            "lean": 0.2, "speed": 0.0, "side": 1, "duck": 0.0, "nod": 0.0, "full": 0.1, "rings": [], "drips": [],
            "clock": 0.0, "over": 0.0, "wet": 0.0, "bump": 0.0}


def wrap(a):
    return (a + PI) % (2 * PI) - PI


def bird(f, rgb, lean, liquid, power, glow, mirror=1):
    """One bird. All of it is measured in angle round the pivot, so its ends slide along the frame."""
    st, c = f.state, f.colour
    lean, liquid, power, glow = float(lean), float(liquid), float(power), float(glow)
    d = wrap(mirror * st["round"] - lean)
    hat = np.abs(d + 0.02) < 0.27
    band = np.abs(d - 0.21) < 0.035
    beak = (d > 0.29) & (d < 0.29 + 0.15)
    rgb[hat] += c["hat"] * power
    rgb[band] = c["foam"] * power
    rgb[beak] += c["beak"] * (power * 1.1)
    low = np.abs(wrap(d - PI))
    size = 0.29 + 0.12 * st["bump"]
    rgb[low < size] += c["bulb"] * float((0.55 + 0.45 * st["bump"]) * glow)
    climb = d + PI                        # 0 in the bulb, up the back of the bird to its hat
    top = float(size) + liquid * (PI - 0.42 - size)
    tube = (climb > size + 0.03) & (climb < top) & (climb > top - 0.75) & st["face"]
    rgb[tube] += c["pink"] * (0.3 * glow)
    rgb[tube & (climb > top - 0.12)] += c["pink"] * (0.7 * glow)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"], st["drips"], st["duck"], st["over"], st["clock"] = [], [], 0.0, 0.0, 0.0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    wild = bool(s.drops) and s.storm > 0.5
    asleep = s.drive < 0.4 and not wild
    scene = s.scene % 4 if wild else -1
    if s.drops >= 2 and wild:
        scene = (2, 0, 3, 1)[scene]       # the next time round there are two of them from the start
    if s.drop:
        st["clock"], st["over"] = 0.0, 0.0
        st["lean"], st["speed"] = max(st["lean"], 1.2), 1.5
    st["clock"] += beats
    lap = st["clock"] % 16
    if ear.beat:
        st["side"] = -st["side"]
    st["bump"] = 1.0 if ear.beat and s.drive > 0.4 else st["bump"] * np.exp(-beats / 0.4)

    # --- what it is up to
    drinking = wild and (scene in (0, 2) and lap < 9 or scene == 1 and lap % 8 < 3.5)
    if drinking:
        goal, stiff = 1.42, 7.0
    elif wild:
        goal, stiff = 0.12 + 0.42 * st["side"], 5.0
    elif asleep:
        st["nod"] += beats / 8
        goal, stiff = 0.15 + min(1.0, s.calm / 40) * 0.75 + 0.10 * np.sin(2 * PI * st["nod"]), 2.0
    else:
        goal, stiff = min(1.25, 0.28 + 0.24 * (s.opened // 16)) + 0.17 * st["side"], 5.0
    if h.note:
        if drinking:
            st["duck"] = 1.0
            st["rings"] = st["rings"][-4:] + [[0.0, 0]]
            if scene == 2:
                st["rings"] = st["rings"][-4:] + [[0.0, 1]]
            st["wet"] = 1.0
        else:
            st["duck"] = 0.28
    if s.drop:
        st["duck"], st["wet"] = 1.0, 1.0
        st["rings"] = [[0.0, 0]]
    st["duck"] *= np.exp(-beats / 0.55)
    # a weight on a pivot: it swings there and a little past it
    n = max(1, int(np.ceil(beats / 0.05)))
    for _ in range(n):
        q = min(beats, 0.5) / n
        st["speed"] += ((goal - st["lean"]) * stiff**2 / 6 - st["speed"] * stiff * 0.34) * q
        st["lean"] += st["speed"] * q
    if scene == 3:                        # right over the top, a quarter turn each beat and a breath between
        st["over"] += beats
        t = st["over"] % 8
        spin = 2 * PI * (np.clip(t / 4, 0, 1) ** 2 * (3 - 2 * np.clip(t / 4, 0, 1)))
    else:
        st["over"], spin = 0.0, 0.0
    lean = st["lean"] + spin + st["duck"] * (max(0.0, SIP - st["lean"]) if drinking else 0.6)

    # --- the pink liquid: a phrase fills it, a drink empties it
    want = 0.12 if drinking else min(1.0, 0.3 + lap / 16) if wild else min(0.95, 0.12 + s.calm / 40) if asleep \
        else min(0.9, 0.12 + 0.055 * (s.opened % 16) if s.drops else 0.1 + s.opened / 72)
    st["full"] += (want - st["full"]) * (1 - np.exp(-beats / 1.5))

    # --- the glass and its water
    sides = (0, 1) if scene == 2 else (0,)
    st["wet"] *= np.exp(-beats / 3)
    for k in sides:
        idx = st["glass"][k]
        surface = -0.62 + 0.05 * np.sin(2 * PI * st["clock"] / 4 + 3 * g.z[idx])
        y = f.cube.xyz[idx, 1]
        rgb[idx] += c["water"] * (((y < surface) * (0.10 + 0.5 * st["wet"])
                                   + (np.abs(y - surface) < 0.045) * 0.7) * alive * s.light)[:, None]
    for ring in st["rings"]:
        ring[0] += beats
        age = ring[0]
        gap = np.abs(st["spread"][ring[1]] - 1.25 * age - 0.05)
        wave = np.clip(1.6 - gap / 0.10, 0, 1) * np.clip(1.3 - age / 2.4, 0, 1)
        rgb[st["floor"]] += (c["water"] * 0.5 + c["foam"] * 0.5) * (wave * 0.95)[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 3]
    if wild and st["wet"] > 0.05:         # and the splash: right up the posts at the drop, a hop for each sip
        t = s.since if s.since < 3 else 9.0
        high = max(-0.62 + 3.4 * t * (1.5 - t) if t < 1.5 else -9.0, -0.62 + 0.55 * st["duck"])
        for k in sides:
            idx = st["glass"][k] if t >= 1.5 else st["glass_posts"]
            y = f.cube.xyz[idx, 1]
            up = (y < high) & (y > -0.62)
            rgb[idx] += (c["water"] * 0.55 + c["foam"] * 0.45) * (up * (0.5 + 0.7 * (y > high - 0.12)))[:, None]

    # --- drips off the beak on the way back up
    if wild and not drinking and st["wet"] > 0.12 and ear.beat:
        st["drips"] = st["drips"][-3:] + [[0.0, float(np.sign(st["lean"]) or 1)]]
    for drip in st["drips"]:
        drip[0] += beats
        fall = 1.25 - 1.3 * drip[0] ** 2
        spot = (np.abs(f.cube.xyz[:, 1] - fall) < 0.09) & (g.x > 0.6) & f.cube.posts
        rgb[spot] += c["foam"] * 0.9
    st["drips"] = [d for d in st["drips"] if d[0] < 1.4]

    rgb *= s.light
    # --- the bird itself, brightest thing on the bar
    power = (0.55 + 0.6 * h.level) * (1.3 if wild else 0.75) * alive * s.hero_light
    glow = (0.35 if asleep else 1.15 if wild else 0.5) * alive * s.light
    bird(f, rgb, lean, st["full"], power, glow)
    if scene == 2:                        # its friend goes down as this one comes up
        other = 1.42 - 0.9 * st["duck"] if drinking else -st["lean"]
        bird(f, rgb, other + (0.45 if drinking and st["duck"] < 0.3 else 0), st["full"], power, glow, -1)

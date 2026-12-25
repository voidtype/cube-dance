"""The view from orbit. The cube is a tilted globe with the real map wrapped round it, and mostly it's night.

A lone satellite crosses the dark in the intro, and each rave stab or shout is a ping: a white
footprint that snaps open on the ground under it. With the beat the planet turns, a lurch on every
kick. Continents pass through a hard slice of daylight and drop into the night as amber cities that
take turns on the beat. A breakdown stops the world and hangs auroras off both poles.
The drop is a sunrise from orbit: the sun breaks at one corner, a thin line of burning air races
round the globe to the far one, and the continents behind it whirl. Then it's a satellite swarm, an
eclipse and a magnetic storm. After the second breakdown the moon comes first, with fire round its rim.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Planet Earth", "artist": "Danny Byrd", "bpm": 175, "seconds": 221}
SWATCHES = {"ocean": "#0830ff", "land": "#12d848", "city": "#ff9a20", "dawn": "#ff3c08",
            "aurora": "#10ffa0", "violet": "#a01cff", "ping": "#e8fbff"}
KNOBS = {"turn": Knob(1.0, 0, 3), "pings": Knob(1.0, 0, 1.4)}
PADS = {"sunrise": Pad("fire", "dawn"), "aurora": Pad("hold", "aurora")}

# The world in ten degree squares: first and last column of each stretch of land, north to south
LAND = [[(12, 14)], [(6, 9), (12, 15), (27, 28)], [(1, 11), (13, 13), (16, 16), (19, 35)],
        [(2, 2), (5, 11), (17, 31), (34, 34)], [(6, 11), (18, 31)], [(6, 10), (17, 18), (21, 29), (31, 31)],
        [(7, 8), (17, 23), (25, 29)], [(8, 9), (17, 22), (25, 25), (28, 28), (30, 30)],
        [(10, 12), (17, 22), (28, 29)], [(10, 14), (19, 21), (28, 28), (30, 30), (32, 32)],
        [(10, 13), (19, 22), (31, 32)], [(11, 13), (19, 21), (29, 33)], [(11, 12), (20, 20), (32, 33)],
        [(11, 11), (35, 35)], [(11, 11)], [(20, 32)], [(0, 35)], [(0, 35)]]
# day, cities, aurora, swarm, eclipse
LOOKS = np.array([[1, .25, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1.], [0, .3, 1, .4, 0]])


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def paint(rgb, colour, amount):
    """Add a colour where there's any. Most lights are off, so most are skipped."""
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), np.asarray(colour, np.float32))


def setup(cube):
    rng = cube.rng
    coarse = np.zeros((18, 36), np.float32)
    for row, parts in enumerate(LAND):
        for a, b in parts:
            coarse[row, a:b + 1] = 1
    # Two degrees a square, with rounded coasts
    lat, lon = (np.arange(90) + .5) / 5 - .5, (np.arange(180) + .5) / 5 - .5
    r, q = np.floor(lat).astype(int), np.floor(lon).astype(int)
    fr, fq = (lat - r)[:, None], (lon - q)[None]
    at = lambda i, j: coarse[np.clip(i, 0, 17)[:, None], (j % 36)[None]]
    soft = (at(r, q) * (1 - fq) + at(r, q + 1) * fq) * (1 - fr) + (at(r + 1, q) * (1 - fq) + at(r + 1, q + 1) * fq) * fr
    land = (soft > .5).astype(np.float32)
    coast = ((soft > .22) & (soft <= .5)).astype(np.float32)
    # Cities: blobs on land away from the ice, each with its own beat of the bar
    city, turn = np.zeros((90, 180), np.float32), np.zeros((90, 180), int)
    spots = np.argwhere(land[:72] > 0)
    rows, cols = np.mgrid[:90, :180]
    for row, col in spots[rng.choice(len(spots), 120, replace=False)]:
        gap = np.hypot(rows - row, (cols - col + 90) % 180 - 90)
        blob = gap < rng.uniform(2.0, 4.2)
        city[blob], turn[blob] = 1, rng.integers(4)
    out = cube.xyz / np.linalg.norm(cube.xyz, axis=1)[:, None]
    tilt = np.radians(23.4)
    north = np.array([np.sin(tilt), np.cos(tilt), 0])
    east = np.array([np.cos(tilt), -np.sin(tilt), 0])
    la = np.arcsin(np.clip(out @ north, -1, 1))
    return {"hero": Hero("stab", 380, 1500), "score": Score(), "out": out.astype(np.float32),
            "a": np.arctan2(cube.xyz[:, 2], cube.xyz[:, 0]).astype(np.float32), "y": (cube.xyz[:, 1] / np.abs(cube.xyz[:, 1]).max()).astype(np.float32),
            "row": np.clip((90 - np.degrees(la)) / 2, 0, 89).astype(int),
            "lon": np.degrees(np.arctan2(out @ np.array([0, 0, 1.]), out @ east)) / 2,
            "land": land, "coast": coast, "city": city, "turn": turn, "xyz": cube.xyz.astype(np.float32),
            "far": np.square(cube.xyz).sum(1).astype(np.float32),
            "spin": 60.0, "whirl": 0.0, "sun": 0.6, "orbit": 0.0, "sky": 0.0, "moon": 0.0,
            "look": np.array([0, 0, 0, 0, 0.]), "pings": [], "again": False, "act": 0, "rise": 99.0, "hits": np.zeros(4)}


def render(f, rgb):
    m, c = f.state, f.colour
    h, s, out = m["hero"], m["score"].follow(f, m["hero"]), m["out"]
    if f.discontinuity:
        m["pings"].clear()
        m.update(again=False, rise=99.0, whirl=0.0)
    beats = 0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    ear, alive = s.ear, min(1.0, 3 * f.energy)
    m["again"] = m["again"] or s.drops > 0 and s.since > 20 and s.storm < .62
    if s.calm > 6:
        m["act"] = ear.beats  # the scenes start again when the beat comes back
    if s.drop or f.pad["sunrise"].pressed:
        m["rise"], m["whirl"] = 0.0, 1.0
        m["pings"].clear()
    m["rise"] += beats
    rise = m["rise"]

    # What the window shows. Auroras need a still night.
    if s.drive < .5 and rise > 4 or f.pad["aurora"].held:
        goal = np.array([0, .0, 1, 0, 0.]) if s.opened > 12 else np.zeros(5)
    elif s.storm > .7 and not m["again"]:
        goal = LOOKS[s.scene % 4]
    elif m["again"]:
        goal = LOOKS[(2, 0, 3, 1)[(ear.beats - m["act"]) // 32 % 4]]
    else:  # the first verses: cities, then a sliver of day, then both
        goal = np.array([[0, .9, 0, 0, 0], [.8, .0, 0, 0, 0], [.35, .9, 0, .5, 0]])[s.opened // 32 % 3]
    m["look"] += (goal - m["look"]) * (1 - np.exp(-beats / (.15 if rise < 1 else 1.0)))
    day_on, city_on, aurora, swarm, moon_on = (m["look"] * alive).tolist()

    # The globe turns by the kick and hardly at all without one
    m["whirl"] *= np.exp(-beats / 3)
    m["spin"] = (m["spin"] - way * beats * f.knob["turn"] * (.5 + s.drive * (1.0 + 5 * ear.thump) + 38 * m["whirl"])) % 180
    m["sun"] += way * beats * (.012 + .05 * s.drive)
    m["orbit"] += way * beats * (.022 + .03 * s.drive)
    m["sky"] += way * beats * (.10 + .25 * s.drive + .15 * ear.air)
    col = (m["lon"] + m["spin"]).astype(int) % 180
    land, coast, city = m["land"][m["row"], col], m["coast"][m["row"], col], m["city"][m["row"], col]
    sun = unit((np.cos(m["sun"]), .35, np.sin(m["sun"])))
    height = out @ sun
    full = s.storm > .7
    day = height > (.05 if full else .35)
    burst = rise < 5
    if burst:  # the sun has only come up as far as the line of dawn
        first = unit((1, 1, 1))
        angle = np.arccos(np.clip(out @ first, -1, 1)) / np.pi
        front = 1.08 * min(1.0, rise / 3.0) ** .8
        behind = angle < front
        day = day | behind if rise < 3.5 else day

    # Daylight: green land with a blue shore, open sea left dark
    if day_on > .02:
        lit, kick = day * day_on, .6 + .7 * ear.thump * s.drive
        paint(rgb, c["land"], land * lit * kick)
        paint(rgb, c["ocean"], coast * lit * 1.1)
    # The edge of the night, one thin burning line
    if day_on > .02 and not burst:
        edge = np.clip(1.5 - np.abs(height - (.05 if full else .35)) / .05, 0, 1)
        paint(rgb, c["dawn"], edge * day_on * 1.1)
    # Cities at night, a quarter of them on each beat
    m["hits"] *= np.exp(-beats / 1.1)
    if ear.beat:
        m["hits"][ear.beats % 4] = 1
    if city_on > .02:
        grid = (.05 + 1.3 * m["hits"])[m["turn"][m["row"], col]]
        paint(rgb, c["city"], city * grid * city_on * (height < .35 if day_on > .1 else 1))

    # Auroras: curtains with a rippling hem, up from both poles
    if aurora > .02:
        a, y, sky = m["a"], m["y"], float(m["sky"])
        for up, tone, tip, k in ((y, c["aurora"], c["violet"], 1.0), (-y, c["violet"], c["dawn"], .75)):
            hem = .52 + .17 * np.sin(2 * a + k * sky) + .11 * np.sin(5 * a - 1.7 * sky) - .15 * s.drive * ear.thump
            over = up - hem
            fold = np.sin(9 * a + 2.2 * np.sin(2 * a - sky) + 1.3 * k * sky) + .6 * np.sin(17 * a - 2.1 * sky)
            ray = np.clip(fold * 2 + .1, 0, 1)
            tall = np.clip(over / .45, 0, 1)
            low = np.clip(1.5 - np.abs(over - .03) / .035, 0, 1)
            shape = (over > 0) * ray * (.50 + .3 * ear.voice) + low * .8
            shape = shape * aurora * k * (.45 + .55 * s.drive)
            paint(rgb, tone, shape * (1 - tall))
            paint(rgb, tip, shape * tall)

    # An eclipse: the sea shines, and the moon cuts a hole in it with fire round the rim
    if moon_on > .02:
        m["moon"] += way * beats / 16
        p = m["moon"] * TAU
        centre = np.array([1.25 * np.cos(p), .75 * np.sin(2 * p), 1.25 * np.sin(p)], np.float32)
        gap = np.sqrt(np.square(m["xyz"] - centre).sum(1)) - .80
        halo = (gap > 0) * np.clip(1 - gap / .95, 0, 1)
        ring = np.clip(1.5 - np.abs(gap - .07) / .10, 0, 1)
        rgb *= 1 - moon_on * (gap < 0)[:, None]
        paint(rgb, c["ocean"], halo * moon_on * (.6 + .7 * ear.thump))
        paint(rgb, c["dawn"] * .9 + c["city"] * .25, ring * moon_on * 1.3)

    # Satellites on their orbits, each a point sliding along the frame with a short wake
    def pass_over(turns, lean, swing):
        u, v = np.array([np.cos(swing), 0, np.sin(swing)]), np.array([-np.sin(swing) * lean, 1, np.cos(swing) * lean])
        return unit(u * np.cos(turns * TAU) + unit(v) * np.sin(turns * TAU))

    wakes = np.zeros(len(out), np.float32)
    many = 1 + int(round(4 * swarm))
    for i in range(many):
        speed = (1, -1.3, 1.6, -.9, 1.2, -1.7)[i]
        for back in range(2):
            over = pass_over(m["orbit"] * speed + i * .37 - back * .012 * np.sign(speed) * way, .3 + .3 * i, .4 + 1.1 * i)
            here = m["xyz"][int((out @ over).argmax())]
            if i == 0 and back == 0:
                under = here
            near = m["far"] - 2 * (m["xyz"] @ here) < (.15 - .04 * back) ** 2 - here @ here
            np.maximum(wakes, near * np.float32(alive * (.9 if i == 0 else .8 * swarm) * (1, .3)[back]), out=wakes)
    paint(rgb, c["ping"], wakes)

    rgb *= s.light * (1 - .3 * h.shine * f.knob["pings"])
    if burst:  # after the ducking: the drop is the sun's
        gone = np.clip((5 - rise) / 2, 0, 1)
        line = np.clip(1.5 - np.abs(angle - front) / .022, 0, 1) * (rise < 3.2)
        air = np.clip(1 - (front - angle) / .13, 0, 1) * behind * (rise < 3.2)
        rgb += c["ocean"] * (air * .9)[:, None] + (c["city"] * .5 + c["dawn"]) * line[:, None] * 1.4
        disc = angle < .085 + .03 * ear.thump
        rgb += (c["ping"] * .5 + c["city"] * .7) * (disc * gone * 1.3)[:, None]

    # The pings: a white footprint under the satellite that opens into a ring on the ground
    if h.note and alive > .1 and (not m["pings"] or m["pings"][-1][0] > .35):
        spot = under
        if s.drive > .5 and len(m["pings"]) and np.linalg.norm(m["pings"][-1][1] - under) < .6:
            spot = -under if ear.beats % 2 else under * np.array([-1, 1, 1], np.float32)
        m["pings"] = m["pings"][-2:] + [[0.0, spot.copy()]]
    for ping in m["pings"]:
        ping[0] += beats
        age = ping[0]
        if age > 2.2:
            continue
        away = np.sqrt(np.maximum(m["far"] - 2 * (m["xyz"] @ ping[1]) + ping[1] @ ping[1], 0))
        size = .3 + .8 * (1 - np.exp(-age / .8))
        ring = np.clip(1.5 - np.abs(away - size) / .09, 0, 1) * np.clip(1 - age / 2.2, 0, 1)
        core = (away < .32) * np.exp(-age / .35)
        paint(rgb, c["ping"], (ring + core) * alive * f.knob["pings"] * s.hero_light * 1.1)
    f.light("sunrise", c["dawn"], .2 + .8 * ear.lift)

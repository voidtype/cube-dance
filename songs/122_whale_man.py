"""A whale man runs a disco in a sunken submarine, and the bass is his voice.

Four ideas. SONAR: the intro is a black sea where each hit sends one thin green shell out of a corner,
and a fainter echo comes back from the far side. BUBBLES: air gathers along the floor, climbs the posts
and spreads out under the ceiling. THE TAIL: every growl is a stroke of a huge V-shaped fluke, white
with hot pink water behind it. It's a solid thing on one side of the cube, so only the bars it cuts light up,
and each stroke swims him an eighth of a turn round the dark room. THE DISCO: mirror-ball tiles crawl
round the hull, brass portholes blink on the snare. The whole room rolls like a boat.

Before a drop the tail rises out of the dark and hangs there; on the drop it slaps down and the splash
flies back up as loose drops. Scenes swap how he sings: the tail, then his jaws gaping open on each growl, then calls that
boom from corner to corner. On the second drop he breaches upwards instead, and from then on has a mate
swimming crosswise to him.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Whale Man", "artist": "Esseks/kLL sMTH", "bpm": 170, "seconds": 269}
SWATCHES = {"abyss": "#0030a0", "sonar": "#1cff6a", "pink": "#ff1289", "brass": "#ff9a1f", "foam": "#e2fff4",
            "lagoon": "#00a6b8"}
KNOBS = {"whale": Knob(1.0, 0, 1.5), "disco": Knob(1.0, 0, 1.6), "bubbles": Knob(1.0, 0, 1.6), "roll": Knob(1.0, 0, 2)}
PADS = {"slap": Pad("fire", "foam"), "ping": Pad("fire", "sonar")}


def setup(cube):
    g = Place(cube)
    for name in ("x", "y", "z", "up", "around", "lane", "arm", "gaps"):
        setattr(g, name, np.asarray(getattr(g, name), np.float32))
    # The way a bubble goes: in along the floor, up a post, out under the ceiling
    in_from_post = np.where(np.abs(g.y) > 0.8, 1 - np.minimum(np.abs(g.x), np.abs(g.z)), 0) * 0.5
    way = g.up + np.where(g.y > 0, in_from_post, -in_from_post)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": g, "way": way,
            "tiles": cube.rng.random((7, 18)).astype(np.float32), "row": np.minimum(6, (g.up * 7).astype(int)),
            "seed": cube.rng.random((3, 4)).astype(np.float32)[:, g.quarter], "ring": np.exp(-np.square((g.arm - 0.24) / 0.09)),
            "face": 0.0, "aim": 0.0, "hits": 0, "began": 0, "rose": 9.0, "pings": [], "calls": [], "turn": 0, "wait": 0.0, "gape": 0.0,
            "tail": -0.6, "speed": 0.0, "to": 0.7, "sea": 0.0, "slap": 99.0, "port": np.zeros(8), "dark": 1.0}


def fluke(g, u, v, height, bend):
    """A whale's tail seen from behind: thick in the middle, thin at the tips, a notch at the stem."""
    a = np.abs(u)
    line = height + bend * (a * np.sqrt(a) - 0.25) + 0.10 * v
    thick = 0.30 - 0.14 * a
    return g.y - line, thick


def shine(rgb, colour, much):
    rgb += np.multiply.outer(np.asarray(much, np.float32), colour)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pings"].clear(), st["calls"].clear()
        st.update(slap=99.0, hits=0, began=0, rose=9.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    st["sea"] += way * b * (0.6 + 0.6 * s.storm)
    sea, storm = float(st["sea"]), float(s.storm)
    # The bass leaves holes in the middle of a chorus. Only a drop the tail rose for earns a slap.
    st["rose"] += b
    big = s.drop and (st["rose"] < 3 or f.track is None or not st["hits"])
    if big:
        st["hits"] += 1
        st["began"] = ear.beats
    second = st["hits"] >= 2
    scene = (ear.beats - st["began"]) // 32 % 4
    sing = (0, 1, 2, 0)[scene] if st["hits"] % 2 else (1, 0, 2, 1)[scene]
    if big or f.pad["slap"].pressed:
        st["slap"] = 0.0
    st["slap"] += b
    slap = float(st["slap"])
    roll = float(k["roll"] * 0.16 * np.sin(sea * 0.196))
    level = g.up + roll * g.x  # heights in a room that rocks

    # --- the sea: only a floor of deep blue, with slow swells of lagoon light in it
    swell = np.sin(3.1 * g.x + 0.39 * sea) * np.sin(2.7 * g.z - 0.31 * sea) * 0.5 + 0.5
    shine(rgb, c["abyss"], np.clip(swell * 9 - 7.2, 0, 1) * (level < 0.3) * 0.45 * alive)

    # --- sonar: a thin green shell, and its echo
    st["wait"] -= b
    if f.pad["ping"].pressed or (ear.kick or ear.snap or h.note) and st["wait"] < 0 and storm < 0.6:
        st["turn"] += 1
        st["wait"] = 3.5
        corner = (0, 6, 3, 5)[st["turn"] % 4]
        st["pings"] = st["pings"][-3:] + [[0.0, corner]]
    quiet = 1 - 0.85 * storm
    for one in st["pings"]:
        one[0] += b
        for corner, late, much in ((one[1], 0.0, 1.0), (7 - one[1], 3.2, 0.40)):
            age = one[0] - late
            if 0 < age < 5:
                gap = float(age * 0.45) - g.gaps[:, corner]
                shell = np.exp(-np.square(gap / 0.045)) + 0.22 * np.exp(-np.maximum(gap, 0) / 0.08) * (gap > 0)
                shine(rgb, c["sonar"], shell * much * quiet * alive * np.exp(-age / 3))

    # --- bubbles
    many = k["bubbles"] * alive * (0.35 + 0.4 * ear.air) * (1 - 0.55 * storm) * (s.opened >= 4)
    if many > 0.01:
        air, rim = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
        for i in range(2 if storm < 0.6 else 1):
            spot = st["seed"][i]
            place = (sea * (0.075 + 0.03 * i) + spot) % 1 * 2.3 - 0.65
            size = 0.030 + 0.016 * i + 0.012 * np.sin(1.6 * sea + 6 * spot)
            gap = np.abs(st["way"] - place) / size
            air += np.clip(1.6 - gap, 0, 1)
            rim += np.clip(1 - 2.2 * np.abs(gap - 0.8), 0, 1)
        shine(rgb, c["lagoon"], air * many * 1.5)
        shine(rgb, c["foam"], rim * many * 0.5)

    # --- the disco: mirror-ball tiles crawl round, the snare opens the portholes
    if storm > 0.02:
        here = g.around * 18 + sea * 0.28 * (1 if scene % 2 else -1)
        col = np.floor(here).astype(int) % 18
        chosen = st["tiles"][st["row"], col]
        beat = int(ear.beats // 4)
        lit = np.clip(1 - np.abs((chosen + beat * 0.137) % 1 - 0.5) * 15, 0, 1) ** 0.5
        lit *= np.abs(here % 1 - 0.5) < 0.38
        much = lit * storm * k["disco"] * (0.45 + 0.45 * ear.thump) * alive
        warm = (st["row"] + col) % 2 == 0
        rgb += np.where(warm[:, None], c["pink"], c["lagoon"]) * much[:, None]
    st["port"] *= np.exp(-b / 0.9)
    if ear.snap and st["port"].max() < 0.35:
        n = ear.beats % 2
        st["port"][[0, 3, 5, 6] if n else [1, 2, 4, 7]] = 1.0
    shine(rgb, c["brass"], st["ring"] * st["port"][g.near] * (0.15 + 0.85 * storm) * alive * k["disco"])

    # --- the tail comes up out of the dark, and everything else holds its breath
    rising = float(np.clip((8 - s.togo) / 5, 0, 1)) if s.togo < 8 and slap > 8 else 0.0
    if rising > 0.5:
        st["rose"] = 0.0
    want = 1 - 0.97 * min(1.0, 1.35 * rising)
    st["dark"] += (want - st["dark"]) * (1 - np.exp(-f.dt / 0.05))
    rgb *= st["dark"] * s.light * (1 - 0.6 * h.shine * storm)

    # --- the slap: the tail comes down in a beat, and the splash goes up after it
    if slap < 6:
        up = -1 if second and st["hits"] % 2 == 0 else 1  # a breach goes the other way
        y = g.y * up
        front = 1.02 - 2.3 * float(min(1.0, slap / 0.9) ** 1.6) + 0.35 * np.abs(g.x) ** 1.4
        rgb *= np.where(y > front, 0.25, 0.05)[:, None] if slap < 1 else min(1.0, 0.25 + 0.25 * (slap - 1))
        if slap < 1:
            sheet = np.clip(2 - np.abs(y - front) / 0.16, 0, 1) 
            shine(rgb, c["pink"], np.clip(1.6 - (y - front) / 0.4, 0, 1) * (y > front + 0.3) * 0.8)
            rgb += c["foam"] * np.minimum(1, sheet)[:, None]
        else:
            t = slap - 1
            jet = -1 + (0.75 + 1.5 * g.lane) * (1.35 * t - 0.34 * t * t)  # each strip throws its own drop
            drop = np.clip(2 - np.abs(jet - y) / 0.09, 0, 1) * (y > -0.93)
            shine(rgb, c["foam"], drop * min(1.0, (5 - t) / 2))
            shine(rgb, c["pink"], (y < -0.93) * np.exp(-t / 1.5))  # the floor, still ringing

    # --- the hero: each growl
    if h.note:
        st["aim"] += way * 0.785
        st["to"] = -np.sign(st["to"]) * (0.62 + 0.45 * h.pitch)
        if sing == 2:
            st["turn"] += 1
            st["calls"] = st["calls"][-2:] + [[0.0, (0, 7, 5, 2, 4, 3, 1, 6)[st["turn"] % 8]]]
    st["face"] += (st["aim"] - st["face"]) * (1 - float(np.exp(-b * 1.6)))
    goal, stiff = st["to"], 1.5
    if rising:
        goal, stiff = -1.1 + 1.95 * rising, 3.0
    was = st["tail"]
    st["tail"] += (goal - was) * (1 - np.exp(-b * stiff))
    if f.dt > 0:
        st["speed"] += ((st["tail"] - was) / max(b, 1e-3) - st["speed"]) * (1 - np.exp(-b * 4))
    st["gape"] += ((0.10 + 0.75 * h.level * (0.5 + 0.5 * h.pitch)) * h.on - st["gape"]) * (1 - np.exp(-b * 5))
    loud = float(h.level * (0.25 + 0.75 * h.shine))
    power = k["whale"] * alive * s.hero_light * (0.0 if slap < 1.5 else 1.0)
    glow = power * loud * float(np.clip(1.4 * storm - 0.1 if st["hits"] else 3 * storm - 1.4, 0, 1))
    if rising:
        glow = power * (0.25 + 0.75 * rising)
    if glow > 0.01:
        face = st["face"]
        co, si = float(np.cos(face)), float(np.sin(face))
        u, v = g.x * co + g.z * si, g.z * co - g.x * si
        if sing == 0 or rising:
            for who in range(2 if second and not rising else 1):
                d, thick = fluke(g, v if who else u, u if who else v, float(st["tail"]) * (-1 if who else 1),
                                 0.60 - float(np.clip(st["speed"], -1, 1)) * 0.55 * (-1 if who else 1))
                here = 1.0 if rising else np.clip((u if who else v) * 8 - 1.6, 0, 1)
                body = np.clip((thick - np.abs(d)) * 12, 0, 1) * here
                behind = -d * np.sign(st["speed"] or 1) * (-1 if who else 1)
                wake = np.clip(2.2 - behind / 0.3, 0, 1) * (behind > 0) * (1 - body) * here
                rgb *= (1 - 0.8 * body * glow)[:, None]
                shine(rgb, c["brass"] if who else c["foam"], body * glow * 1.1)
                shine(rgb, c["pink"], wake * glow * (0.15 if rising else 0.65))
        elif sing == 1:
            gape = float(st["gape"]) * (1.15 - 0.45 * u * u)  # lips meet at the hinge
            here = np.clip(v * 8 - 1.6, 0, 1)
            inside = np.clip((gape - np.abs(g.y)) * 8, 0, 1) * here
            lip = np.exp(-np.square((np.abs(g.y) - gape) / 0.10)) * here
            baleen = 0.10 + 0.90 * (np.sin(26 * g.y + 2 * sea) > 0)
            rgb *= (1 - 0.85 * inside * glow)[:, None]
            shine(rgb, c["pink"], inside * baleen * glow * 0.9)
            shine(rgb, c["foam"], lip * glow * 1.2)
    for one in st["calls"]:
        one[0] += b
        if one[0] < 4 and slap > 1.5:
            gap = float(one[0] * 0.62) - g.gaps[:, one[1]]
            ribs = (np.sin(24 * gap) > 0)
            boom = np.clip(1.5 - gap / 0.3, 0, 1) * (gap > 0) * ribs
            fade = float(np.exp(-one[0] / 1.6) * power * storm)
            shine(rgb, c["pink"], boom * fade)
            shine(rgb, c["foam"], np.exp(-np.square(gap / 0.09)) * fade * 1.2)
    np.clip(rgb, 0, 1, out=rgb)
    f.light("slap", c["foam"], 0.3 + 0.7 * rising)

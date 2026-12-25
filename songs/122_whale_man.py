"""A whale man runs a disco in a sunken submarine, and the bass is his voice.

Four ideas. SONAR: the intro is a black sea where each hit sends one thin green shell out of a corner,
and a fainter echo comes back from the far side. BUBBLES: air gathers along the floor, climbs the posts
and spreads out under the ceiling. THE TAIL: every growl is a stroke of a huge V-shaped fluke, white
with hot pink water behind it. It's a solid thing on one side of the cube, so only the bars it cuts light up,
and each stroke swims him an eighth of a turn round the dark room. THE DISCO: mirror-ball tiles crawl
round the hull, brass portholes blink on the snare. The whole room rolls like a boat.

Before a drop the tail rises out of the dark, hangs there and is gone for a beat. The first drop slaps it down
from the ceiling; on the second he breaches from the floor, tilted; on the third he charges in from one side and
his mate, in brass, from the next, pink where they cross. The splash flies back the way each one came.
When the beat goes away the disco shuts: one brass searchlight walks round the hull and his tail is a black shape
in it. Scenes swap how he sings: the tail, his jaws gaping, calls that boom from corner to corner, and in the later
choruses two whales as great round bodies that lunge at each other on every growl. Through every chorus his body
stands in two opposite posts, solid white, and each growl drives it up or down the bar.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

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
    g.xyz = cube.xyz.astype(np.float32)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": g, "way": way,
            "tiles": cube.rng.random((7, 18)).astype(np.float32), "row": np.minimum(6, (g.up * 7).astype(int)),
            "seed": cube.rng.random((3, 4)).astype(np.float32)[:, g.quarter], "ring": np.exp(-np.square((g.arm - 0.24) / 0.09)),
            "face": 0.0, "aim": 0.0, "hits": 0, "began": 0, "rose": 9.0, "pings": [], "calls": [], "turn": 0, "wait": 0.0, "gape": 0.0,
            "tail": -0.6, "speed": 0.0, "to": 0.7, "sea": 0.0, "slap": 99.0, "port": np.zeros(8), "dark": 1.0, "lunge": 0.0, "lamp": 0.0, "hush": 0.0,
            "stand": (np.abs(g.x) > 0.78) & (np.abs(g.z) > 0.78)}


def fluke(g, u, v, height, bend):
    """A whale's tail seen from behind: thick in the middle, thin at the tips, a notch at the stem."""
    a = np.abs(u)
    line = height + bend * (a * np.sqrt(a) - 0.25) + 0.10 * v
    thick = 0.30 - 0.14 * a
    return g.y - line, thick


def shine(rgb, colour, much):
    here = np.flatnonzero(much)  # most of the cube is dark, so only touch what's lit
    if len(here):
        rgb[here] += np.multiply.outer(np.asarray(much, np.float32)[here], colour)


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
    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else True
    singing = bool(st["hits"] or song) and chorus and s.calm < 16  # a beat that only thins doesn't stop him
    if singing:
        storm = max(storm, 0.85 * alive)
    # The bass leaves holes in the middle of a chorus. Only a drop the tail rose for earns a slap.
    st["rose"] += b
    big = s.drop and (st["rose"] < 3 or f.track is None or not st["hits"])
    if big:
        st["hits"] += 1
        st["began"] = ear.beats
    second = st["hits"] >= 2
    scene = (ear.beats - st["began"]) // 32 % 4
    act = (st["hits"] - 1) % 3 if st["hits"] else 0  # which of the three drops this chorus came from
    late = (ear.beats - st["began"]) // 128 % 2
    sing = ((0, 1, 2, 0), (1, 0, 3, 2), (3, 0, 1, 3))[act][scene if not late else 3 - scene]
    if big or f.pad["slap"].pressed:
        st["slap"] = 0.0
    st["slap"] += b
    slap = float(st["slap"])
    roll = float(k["roll"] * 0.16 * np.sin(sea * 0.196))
    gone = float(np.clip((0.72 - storm) * 6, 0, 1)) if st["hits"] and not singing else 0.0  # the beat has gone
    st["hush"] += (gone - st["hush"]) * (1 - float(np.exp(-b / 1.0)))
    hush = st["hush"] if st["hush"] > 0.02 else 0.0
    party = storm if st["hits"] else float(np.clip(3 * storm - 1.6, 0, 1))  # the disco is shut until the first drop
    level = g.up + roll * g.x  # heights in a room that rocks

    # --- the sea: only a floor of deep blue, with slow swells of lagoon light in it
    swell = np.sin(3.1 * g.x + 0.39 * sea) * np.sin(2.7 * g.z - 0.31 * sea) * 0.5 + 0.5
    shine(rgb, c["abyss"], np.clip(swell * 9 - 7.2, 0, 1) * (level < 0.3) * 0.45 * alive * (1 - 0.8 * storm))

    # --- sonar: a thin green shell, and its echo
    st["wait"] -= b
    if f.pad["ping"].pressed or (ear.kick or ear.snap or h.note) and st["wait"] < 0 and storm < 0.6:
        st["turn"] += 1
        st["wait"] = 3.5
        corner = (0, 6, 3, 5)[st["turn"] % 4]
        st["pings"] = st["pings"][-3:] + [[0.0, corner, 0.9 if f.pad["ping"].pressed else 0.0]]  # a ping from the pad shows in a chorus too
    quiet = (1 - storm) ** 0.5
    asked = np.zeros(g.n, np.float32)  # pings from the pad go on top of everything, blackouts too
    for one in st["pings"]:
        one[0] += b
        for corner, late, much in ((one[1], 0.0, 1.0), (7 - one[1], 3.2, 0.40)):
            age = one[0] - late
            if 0 < age < 5:
                gap = float(age * 0.45) - g.gaps[:, corner]
                shell = np.clip(2 - np.abs(gap) / 0.032, 0, 1) + 0.35 * (np.abs(gap - 0.15) < 0.018)
                if one[2]:
                    asked += shell * much * float(np.exp(-age / 3))
                else:
                    shine(rgb, c["sonar"], shell * much * quiet * alive * np.exp(-age / 3))

    # --- bubbles
    many = k["bubbles"] * alive * (0.35 + 0.4 * ear.air) * (1 - 0.8 * storm) * (1 - hush) * (s.opened >= 40)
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
    if party * (1 - hush) > 0.02:
        here = g.around * 18 + sea * 0.28 * (1 if scene % 2 else -1)
        col = np.floor(here).astype(int) % 18
        chosen = st["tiles"][st["row"], col]
        beat = int(ear.beats // 4)
        lit = np.clip(1 - np.abs((chosen + beat * 0.137) % 1 - 0.5) * 15, 0, 1) ** 0.5
        lit *= np.abs(here % 1 - 0.5) < 0.38
        much = lit * party * k["disco"] * (0.40 + 0.45 * ear.thump) * alive * (1 - hush) * (1.0 if scene == 2 else 0.45)
        warm = (st["row"] + col) % 2 == 0
        shine(rgb, c["pink"], much * warm)
        shine(rgb, c["lagoon"], much * ~warm)
    st["port"] *= np.exp(-b / 0.9)
    if ear.snap and st["port"].max() < 0.35:
        n = ear.beats % 2
        st["port"][[0, 3, 5, 6] if n else [1, 2, 4, 7]] = 1.0
    shine(rgb, c["brass"], st["ring"] * st["port"][g.near] * party * (1 - hush) * alive * k["disco"])

    # --- silent running: one searchlight on the hull, and something huge and black goes through it
    st["lamp"] = (st["lamp"] + way * b / 24) % 1
    if hush > 0.01:
        off = np.abs((g.around - st["lamp"] + 0.5) % 1 - 0.5)
        shape, thick = fluke(g, (off / 0.11) * 0.9, 0.0, 0.55 * np.sin(sea * 0.5), 0.7)
        beam = np.clip((0.105 - off) * 60, 0, 1) * (np.abs(shape) > thick * 0.8)
        shine(rgb, c["brass"], beam * hush * alive * 0.75)

    # --- the tail comes up out of the dark, and everything else holds its breath
    rising = float(np.clip((8 - s.togo) / 5, 0, 1)) if s.togo < 8 and slap > 8 else 0.0
    if rising > 0.5:
        st["rose"] = 0.0
    want = 1 - 0.97 * min(1.0, 1.35 * rising)
    st["dark"] += (want - st["dark"]) * (1 - np.exp(-f.dt / 0.05))
    rgb *= st["dark"] * s.light * (1 - 0.6 * h.shine * storm)

    # --- the slap: the tail comes down in a beat, and the splash goes up after it
    if slap < 6:
        rgb *= 0.04 if slap < 1.6 else min(1.0, 0.1 + 0.2 * (slap - 1.6))
        if act == 0:  # the slap
            comers = ((g.y, 0.0, "foam", "pink", 0.35 * np.abs(g.x) ** 1.4),)
        elif act == 1:  # the breach
            comers = ((0.34 * g.x - 0.86 * g.y, 0.0, "foam", "lagoon", 0.40 * np.abs(g.z) ** 1.4 - 0.1),)
        else:  # the charge, and the mate half a beat after him
            comers = ((g.x, 0.0, "foam", "pink", 0.30 * np.abs(g.y) ** 1.4),
                      (-g.z, 0.5, "brass", "abyss", 0.30 * np.abs(g.y) ** 1.4))
        seen = []
        for y, wait, skin_colour, water, curve in comers:
            t = slap - wait
            if t < 0:
                continue
            if t < 1.15:
                front = 0.88 - 2.2 * float(min(1.0, t) ** 1.8) + curve
                sheet = np.clip((0.30 - np.abs(y - front)) * 14, 0, 1)
                wake = (y > front + 0.42) * (y < front + 1.02) * 0.75
                seen.append(sheet)
                shine(rgb, c[water], wake)
                shine(rgb, c[skin_colour], sheet)
            else:
                t -= 1.15
                jet = -1 + (0.75 + 1.5 * g.lane) * (1.35 * t - 0.34 * t * t)  # each strip throws its own drop
                drop = np.clip((0.22 - np.abs(jet - y)) * 16, 0, 1) * (y > -0.93)
                shine(rgb, c[water], (y < jet - 0.24) * (y > jet - 0.95) * 0.6 * min(1.0, (5 - t) / 2))  # the water under it
                shine(rgb, c[skin_colour], drop * min(1.0, (5 - t) / 2))
                shine(rgb, c["pink"], (y < -0.86) * float(np.exp(-t / 1.2)))  # still ringing where he landed
        if len(seen) == 2:  # where the two bodies cross
            both = (seen[0] * seen[1])[:, None]
            rgb *= 1 - both
            rgb += both * c["pink"]

    # --- the hero: each growl
    if h.note:
        st["aim"] += way * 0.785
        st["to"] = -np.sign(st["to"]) * (0.62 + 0.45 * h.pitch)
        if sing == 2:
            st["turn"] += 1
            st["calls"] = st["calls"][-2:] + [[0.0, (0, 7, 5, 2, 4, 3, 1, 6)[st["turn"] % 8]]]
    st["face"] += (st["aim"] - st["face"]) * (1 - float(np.exp(-b * 1.6)))
    goal, stiff = st["to"], 1.5
    st["lunge"] += (h.level * h.on - st["lunge"]) * (1 - float(np.exp(-b * 6)))
    if rising:
        goal, stiff = -1.1 + 1.95 * rising, 3.0
    was = st["tail"]
    st["tail"] += (goal - was) * (1 - np.exp(-b * stiff))
    if f.dt > 0:
        st["speed"] += ((st["tail"] - was) / max(b, 1e-3) - st["speed"]) * (1 - np.exp(-b * 4))
    st["gape"] += ((0.10 + 0.75 * h.level * (0.5 + 0.5 * h.pitch)) * h.on - st["gape"]) * (1 - np.exp(-b * 5))
    loud = float(h.level * (0.25 + 0.75 * h.shine))
    power = k["whale"] * alive * s.hero_light * (0.0 if slap < 2 else 1.0)
    glow = power * (0.50 + 0.50 * loud) * (1 - hush) * float(np.clip(1.4 * storm - 0.1 if st["hits"] else 3 * storm - 1.4, 0, 1))
    if rising:
        glow = power * (0.25 + 0.75 * rising) * (s.togo > 0.9)  # gone for the last beat
    if glow > 0.01:
        face = st["face"]
        co, si = float(np.cos(face)), float(np.sin(face))
        u, v = g.x * co + g.z * si, g.z * co - g.x * si
        if sing == 0 or rising:
            for who in range(2 if second and not rising else 1):
                d, thick = fluke(g, v if who else u, u if who else v, float(st["tail"]) * (-1 if who else 1),
                                 0.60 - float(np.clip(st["speed"], -1, 1)) * 0.55 * (-1 if who else 1))
                here = 1.0 if rising else np.clip((u if who else v) * 20 - 3, 0, 1)
                body = np.clip((thick - np.abs(d)) * 25, 0, 1) * here
                behind = -d * np.sign(st["speed"] or 1) * (-1 if who else 1)
                wake = np.clip((0.62 - behind) * 20, 0, 1) * (behind > 0) * (1 - body) * here
                rgb *= (1 - 0.8 * body * glow)[:, None]
                shine(rgb, c["brass"] if who else c["foam"], body * glow * 1.1)
                shine(rgb, c["pink"], wake * glow * (0.15 if rising else 0.65))
        elif sing == 1:
            gape = float(st["gape"]) * (1.15 - 0.45 * u * u)  # lips meet at the hinge
            here = np.clip(v * 20 - 3, 0, 1)
            mouth = np.clip((gape - np.abs(g.y)) * 20, 0, 1) * here
            lip = np.clip((0.14 - np.abs(np.abs(g.y) - gape)) * 20, 0, 1) * here
            baleen = 0.10 + 0.90 * (np.sin(26 * g.y + 2 * sea) > 0)
            rgb *= (1 - 0.85 * mouth * glow)[:, None]
            shine(rgb, c["pink"], mouth * baleen * glow * 0.9)
            shine(rgb, c["foam"], lip * glow * 1.2)
        elif sing == 2:  # the corner he calls from swells with his voice
            at = (0, 7, 5, 2, 4, 3, 1, 6)[st["turn"] % 8]
            mouth = 0.16 + 0.34 * st["lunge"] - g.gaps[:, at]
            throat = np.clip(mouth * 40, 0, 1)
            rgb *= (1 - 0.85 * throat * glow)[:, None]
            shine(rgb, c["foam"], throat * (mouth < 0.09) * glow * 1.2)
            shine(rgb, c["pink"], throat * (mouth >= 0.09) * glow)
        elif sing == 3:  # two great bodies: the bars show their skins, and all of what they share
            apart = 1.75 - 0.85 * st["lunge"]
            lean = 0.45 * float(np.sin(sea * 0.2))
            to = np.array([co, lean, si], np.float32)
            his = np.sqrt(np.square(g.xyz - to * apart).sum(axis=1)) - 1.55
            hers = np.sqrt(np.square(g.xyz + to * apart * 0.9).sum(axis=1)) - 1.40
            shared = inside(np.maximum(his, hers))
            rgb *= (1 - 0.8 * np.maximum(inside(his), inside(hers)) * glow)[:, None]
            shine(rgb, c["foam"], skin(his + 0.08, 0.16) * (1 - shared) * glow * 1.1)
            shine(rgb, c["brass"], skin(hers + 0.08, 0.16) * (1 - shared) * glow)
            shine(rgb, c["pink"], shared * glow * 1.1)
    # --- his body: two opposite posts, solid, so there's a whale from every side
    if singing and not rising and power * (1 - hush) > 0.01:
        much = power * (1 - hush) * (0.6 + 0.4 * loud) * float(np.clip((slap - 2) / 2, 0, 1))
        pair = int(st["aim"] // 1.571) % 2
        for n in (pair, pair + 2):
            mate = n > 1
            up = -g.y if mate else g.y  # one stands on the floor, the other hangs from the ceiling
            top = float(np.clip(0.15 + 0.75 * st["tail"], -0.45, 0.85))
            here = st["stand"] & (g.quarter == n)
            if sing == 1:  # the jaws: both posts open in the middle
                body, water = np.abs(g.y) > 0.12 + st["gape"], np.abs(g.y) < st["gape"] - 0.05
            else:
                body, water = up < top, (up > top + 0.12) & (up < top + 0.5)
            rgb[here] *= 1 - 0.9 * much / max(1.0, much)
            shine(rgb, c["brass"] if mate and sing == 3 else c["foam"], (here & body) * much)
            shine(rgb, c["pink"], (here & water) * much * 0.9)
    for one in st["calls"]:
        one[0] += b
        if one[0] < 4 and slap > 1.5:
            gap = float(one[0] * 0.62) - g.gaps[:, one[1]]
            ribs = (np.sin(24 * gap) > 0)
            boom = np.clip(1.5 - gap / 0.3, 0, 1) * (gap > 0) * ribs
            fade = float(np.exp(-one[0] / 1.6) * power * storm)
            shine(rgb, c["pink"], boom * fade)
            shine(rgb, c["foam"], np.clip((0.085 - np.abs(gap)) * 25, 0, 1) * fade * 1.2)
    shine(rgb, c["sonar"], asked)
    np.clip(rgb, 0, 1, out=rgb)
    f.light("slap", c["foam"], 0.3 + 0.7 * rising)

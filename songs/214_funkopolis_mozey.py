"""The last train to Funkopolis, and the party is on board. The frame is a subway map in the dark.

Tags: each funky stab is a hit of spray paint, a white dot in a fat coloured ring that lands on a
post and drips. Third rail: one floor edge that spits blue-white sparks with the snares and hats.
Straphangers: in a breakdown the posts become warm straps, hanging from the roof and swaying as
the carriage leans. The train: painted carriages with hard ends and black windows.

The intro is an empty tunnel, one lamp sliding by over the third rail. Before a drop two headlights
swell at the far end. On the drop the express bursts through and out past you, its painted flanks
filling the posts, with a doorframe flaring as each end goes through. Then the train takes the loop line,
bending round eight edges, and each station it calls at lights its corner. The second drop is rush
hour: two trains pass, a cold one along the roof and a hot one along the floor, and later the line
goes straight up the posts. The third is the junction: two solid carriages cross at right angles, magenta low and cyan high, and
wherever one passes through the other the frame turns acid. It ends with one of them climbing.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Funkopolis (Mozey Remix)", "artist": "London Elektricity", "bpm": 176, "seconds": 271}
SWATCHES = {"magenta": "#ff0a78", "acid": "#e6ff00", "cyan": "#00b4ff", "orange": "#ff5200",
            "lamp": "#ff9a30", "spark": "#b8dcff", "violet": "#6a10ff"}
KNOBS = {"speed": Knob(1.0, 0.3, 2.0), "paint": Knob(1.0, 0.0, 1.4)}
PADS = {"express": Pad("fire", "magenta"), "sparks": Pad("hold", "spark")}
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)  # a line through all eight stations and home again
PAINT = ("magenta", "acid", "cyan", "orange", "violet")
# The service after each drop, a new one every eight bars. Later drops stay on the last timetable.
SERVICE = (("express", "loop", "platform", "junction"), ("rush", "loop", "lift", "junction"),
           ("junction", "loop", "lift", "rush", "climb", "loop"))


def setup(cube):
    xyz, spots = np.asarray(cube.xyz, np.float32), np.asarray(cube.corner_xyz)
    best, line = np.full(cube.n, 9.0), np.zeros(cube.n, np.float32)
    for i, a in enumerate(LOOP):
        start, way = spots[a], spots[LOOP[(i + 1) % 8]] - spots[a]
        along = np.clip((xyz - start) @ way / (way @ way), 0, 1)
        gap = np.linalg.norm(xyz - start - along[:, None] * way, axis=1)
        nearer = gap < best
        best[nearer], line[nearer] = gap[nearer], (i + along)[nearer]
    p = xyz / 1.3
    far = np.abs(p) > 0.8  # which sides of the cube each light is on
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "at": Place(cube), "p": p,
            "line": line, "on_line": best < 0.36,
            "station": np.linalg.norm(xyz[:, None] - spots[None], axis=2).argmin(axis=1),
            "at_station": np.linalg.norm(xyz[:, None] - spots[None], axis=2).min(axis=1) < 0.42,
            "stop": np.argsort(LOOP).astype(np.float32),  # where on the line each station is
            # the four edges along each axis, and the two square frames across it
            "long": [far[:, (i + 1) % 3] & far[:, (i + 2) % 3] for i in range(3)],
            "rail": far[:, 1] & (p[:, 1] < 0) & far[:, 2] & (p[:, 2] > 0),
            "roofline": far[:, 1] & (p[:, 1] > 0) & far[:, 2] & (p[:, 2] < 0),
            "blocks": cube.rng.random((64, 6)), "rng": cube.rng,
            "go": 0.0, "lamp": 0.0, "sway": 0.0, "tags": [], "count": 0, "sparks": [], "arrive": 999.0, "called": 999.0}


def carriages(q, st, inks, length=1.7, gap=0.45, rush=None):
    """Paint for a train, given how far along it each light is: hard cars, black windows."""
    whole = length + gap
    car = np.floor(q / whole).astype(int)
    d = q - car * whole
    body = d < length
    pane = d / length * 4
    window = np.abs(pane % 1 - 0.5) < 0.13
    part = np.clip((d / length * 6).astype(int), 0, 5)
    ink = car + (st["blocks"][car % 64, part] > 0.62)
    # In the rush hour there's a cold train along the roof and a hot one along the floor
    ink = ink % len(inks) if rush is None else np.where(rush, 2 + 2 * (ink % 2), 3 - 3 * (ink % 2))
    end = body & ((d < 0.16) | (d > length - 0.16))
    return inks[ink] * (body & ~window)[:, None], end, car


def junction(p, go, st, c, climbing, dusk, length=1.3):
    """Two solid carriages crossing. The frame shows where it cuts each one, and acid where it cuts both."""
    first, second = go * 1.1 + 0.25, go * 0.8 + 0.35
    if climbing:  # one goes up the front of the cube, the other passes behind it
        a, b, low, high = p[:, 1], p[:, 0], p[:, 2] > -0.4, p[:, 2] < 0.4
    else:
        a, b, low, high = p[:, 0], p[:, 2], p[:, 1] < 0.4, p[:, 1] > -0.4
    pitch = 2.8
    one = low & ((first - a) % pitch < length)
    two = high & ((second + b) % pitch < length)
    both = one & two
    inks = (c["orange"], c["violet"], c["cyan"]) if dusk else (c["magenta"], c["cyan"], c["acid"])
    out = np.zeros((len(p), 3), np.float32)
    out[one], out[two], out[both] = inks
    # Windows only on the skins that slide along an edge, so the posts stay solid blocks of paint.
    pane = np.abs(((first - a) % pitch) / length * 4 % 1 - 0.5) < 0.13
    out[one & ~two & pane & st["long"][1 if climbing else 0]] = 0
    # A post with no carriage at it holds a signal: one solid block of lamp light, so no corner goes dead.
    if not climbing:
        lane = st["long"][1]
        waiting = ((first - np.sign(a)) % pitch >= length) & ((second + np.sign(b)) % pitch >= length)
        out[lane & waiting & (np.abs(p[:, 1]) < 0.5)] = c["lamp"]
    return out


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, p = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["tags"], st["sparks"] = [], []
        st["arrive"] = st["called"] = 999.0
    inks = np.array([c[n] for n in PAINT], np.float32)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm * alive
    if s.drops == 0 and st["arrive"] > 99 and f.track:  # the deck knows the train isn't due yet
        storm = 0.0
    calm = float(np.clip(s.calm / 4, 0, 1)) * alive
    riding = (1 - calm) * alive
    if s.drop or f.pad["express"].pressed:
        st["arrive"], st["go"] = 0.0, 0.9  # already halfway through on the beat
    if f.pad["express"].pressed:
        st["called"] = 0.0
    storm = max(storm, float(np.clip(3 - st["called"] / 2, 0, 1)))  # a train you call runs in any section
    st["called"] += beats
    st["arrive"] += beats
    st["go"] += beats * k["speed"] * (0.45 + 0.9 * ear.thump) * (-1 if f.reverse else 1) * (not f.freeze)
    st["lamp"] = (st["lamp"] + beats / 4) % 1.0
    st["sway"] = (st["sway"] + beats / 8) % 1.0
    go = st["go"]

    # --- the train -------------------------------------------------------------------------
    if storm > 0.05:
        service = SERVICE[min(max(s.drops, 1), 3) - 1]
        scene = 0 if st["arrive"] < 16 else s.scene
        kind = "express" if st["called"] < 6 else service[scene % len(service)]
        if kind == "loop":
            busy = s.drops >= 2
            head = go * 0.8
            paint, end, _ = carriages((head - st["line"]) % 8 * 1.075, st, inks, 1.7, 0.45)
            running = (head - st["line"]) % (8 if busy else 4) < (7 if busy else 3)
            rgb += paint * (st["on_line"] & running)[:, None] * storm
            # The station a train has just pulled into lights up, then shuts as it leaves.
            late = (head - st["stop"]) % (8 if busy else 4)
            called = st["at_station"] & (late < 0.7)[st["station"]]
            rgb[called] = c["lamp"] * storm
        elif kind in ("junction", "climb"):
            rgb += junction(p, go, st, c, kind == "climb", scene > 0 and s.drops < 3,
                            # the third drop arrives with longer carriages, which then pull in
                            1.3 + 0.6 * float(np.clip(4 - st["arrive"], 0, 1)) * (s.drops >= 3)) * storm
        else:
            axis = 1 if kind == "lift" else 2 if kind == "express" else 0
            way = np.where(p[:, 1] > 0, 1.0, -1.0) if kind == "rush" else np.where(p[:, 0] > 0, 1.0, -1.0) if kind == "lift" else 1.0
            q = go * 1.5 - way * p[:, axis] - 1
            paint, end, _ = carriages(q, st, inks, rush=p[:, 1] > 0 if kind == "rush" else None)
            came = q > 0  # nothing ahead of the first carriage
            side = st["long"][axis]
            rgb += paint * (side & came)[:, None] * storm
            d = q - np.floor(q / 2.15) * 2.15
            car = np.floor(q / 2.15).astype(int)
            if kind == "lift":  # two of the landings it passes light up whole as the car goes by
                landing = ~g.post & came & (d < 1.7) & (p[:, 0] * p[:, 2] > -0.1)
                rgb += landing[:, None] * inks[(car + 3) % len(PAINT)] * storm
            else:  # its painted flanks fill the posts it is passing, with a black window band
                flank = g.post & came & (np.abs(p[:, 1] - 0.3) > 0.2)
                if kind == "platform":  # one side of the platform is shut
                    flank = flank & (p[:, 2] > 0)
                ink = (car * 2 + (p[:, 1] < 0.1)) % len(PAINT)
                if kind == "rush":
                    ink = np.where(p[:, 1] > 0, 2 + 2 * (car % 2), 3 - 3 * (car % 2))
                rgb += (flank & (d < 1.7))[:, None] * inks[ink] * storm
                # the doorframe a carriage end is passing through
                door = end & came & ~st["long"][axis] & (np.abs(p[:, axis]) > 0.8)
                rgb += (door * (0.9 * storm))[:, None] * c["lamp"]
                if kind == "rush" and st["arrive"] < 3:  # the white nose of the train, bursting out through the last frame
                    rgb[came & (q < 0.3)] = c["spark"]
                    if st["arrive"] < 2.5:  # and each holds its own end: one side up high, the other down low
                        rgb[way * p[:, 0] > 0.8] = c["spark"]

        # The express's white nose: it fills the far frame on the beat, then the near one as it bursts out.
        if kind == "express" and st["arrive"] < 2.5:
            rgb *= 0.65  # the train behind steps back for it
            rgb[p[:, 2] < -0.8 if st["arrive"] < 0.5 else p[:, 2] > 0.8] = c["spark"]

    # --- the tunnel: a lamp going by, and the third rail -----------------------------------
    quiet = riding * (1 - storm)
    if quiet > 0.02:
        for j in range(1 + min(2, s.opened // 32)):
            gap = np.abs(p[:, 0] - (1.4 - 2.8 * ((st["lamp"] + j / 3) % 1.0)))
            where = st["roofline"] if j % 2 == 0 else st["long"][0] & (p[:, 1] > 0) & (p[:, 2] > 0)
            rgb += (where * (gap < 0.2) * quiet * 0.9)[:, None] * c["lamp"]
        if s.opened >= 32:  # an empty carriage rolls through
            paint, _, car = carriages(go * 0.7 + p[:, 2] + 9, st, inks)
            rgb += paint * (st["long"][2] & (p[:, 1] < 0) & (car % 2 == 0))[:, None] * 0.6 * quiet
    if ear.snap or f.pad["sparks"].held and ear.beat:
        st["sparks"] = st["sparks"][-2:] + [[st["rng"].uniform(-0.8, 0.8), 0.0]]
    glow = st["rail"] * (0.10 + 0.12 * ear.air) * alive
    for spark in st["sparks"]:
        spark[1] += beats
        gap = np.abs(p[:, 0] - spark[0])
        fly = np.abs(gap - 0.9 * spark[1])  # it splits and runs both ways
        glow = glow + st["rail"] * (fly < 0.12) * np.exp(-1.1 * spark[1])
        glow = glow + (np.abs(p[:, 2] - 1) < 0.15) * (p[:, 1] < -0.55) * (gap < 0.2) * (g.grain > 0.5) * np.exp(-3 * spark[1])
    st["sparks"] = [v for v in st["sparks"] if v[1] < 2.5]
    rgb += np.minimum(glow, 1)[:, None].astype(np.float32) * c["spark"]

    # --- straphangers: the carriage leans, and the straps swing with it ----------------------
    if calm > 0.02:
        lean = np.sin(2 * np.pi * st["sway"])
        across = p[:, 0] * lean + p[:, 2] * np.cos(2 * np.pi * st["sway"]) * 0.5
        hang = 0.15 - 0.55 * across
        strap = g.post & (p[:, 1] > hang)
        grip = g.post & (np.abs(p[:, 1] - hang) < 0.13)
        rgb += (strap * 0.15 * calm)[:, None] * c["lamp"] + (grip * calm)[:, None] * c["magenta"]
        floor = np.abs(p[:, 1] + 0.95) < 0.2
        dancer = floor & (np.abs(across - 0.55 * lean) < 0.10)
        rgb += (dancer * 0.6 * calm)[:, None] * c["violet"]

    landed = float(np.clip(st["arrive"] / 2 - 1, 0, 1))  # the arrival itself doesn't step back for the tags
    rgb *= s.light * (1 - (0.15 + 0.25 * landed) * h.shine * k["paint"])

    # --- headlights down the tunnel, the last thing alight before the drop --------------------
    if s.togo < 16 and s.calm > 8:
        near = 1 - s.togo / 16
        for x in (-1, 1):
            gap = np.sqrt((p[:, 0] - x) ** 2 + (p[:, 1] + 0.95) ** 2 + (p[:, 2] + 1) ** 2)
            rgb += ((gap < 0.12 + 0.6 * near**2) * (0.3 + 0.7 * near) * s.hero_light)[:, None] * c["spark"]

    # --- tags: the hero ------------------------------------------------------------------------
    if h.note:
        n = st["count"] = st["count"] + 1
        x, z = ((1, 1), (-1, -1), (1, -1), (-1, 1))[n % 4]
        keep = 2 if storm > 0.3 or calm > 0.5 else 1  # a lone tagger until the train comes
        st["tags"] = st["tags"][-keep:][keep == 1:] + [[x, 0.75 - 1.1 * ((n * 0.382) % 1.0) + 0.3 * h.pitch, z, 0.0, n % len(PAINT)]]
    for tag in st["tags"]:
        x, y, z, age, ink = tag
        tag[3] = age + beats
        flat = np.maximum(np.abs(p[:, 0] - x), np.abs(p[:, 2] - z))
        gap = np.sqrt((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2 + (p[:, 2] - z) ** 2)
        size = 0.42 * min(1.0, 0.5 + 2 * age)
        fade = np.exp(-(0.55 + 0.6 * storm) * age) * k["paint"] * s.hero_light * alive
        drip = (flat < 0.24) & (p[:, 1] < y) & (p[:, 1] > y - size - 0.35 * age) & (g.lane > 0.45)
        rgb *= (1 - 0.9 * (gap < size + 0.12) * min(1.0, fade))[:, None]  # painted over what's there
        rgb += ((gap < size) & (gap > size * 0.45) | drip & (gap >= size))[:, None] * fade * inks[ink]
        rgb += ((gap < size * 0.4) * fade)[:, None]
    st["tags"] = [v for v in st["tags"] if v[3] < 6]
    np.clip(rgb, 0, 1, out=rgb)

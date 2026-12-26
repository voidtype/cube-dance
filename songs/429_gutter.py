"""Rats in a storm drain. Sodium street light falls through a grate and lies in bars on the wet floor edges.
Pairs of quick grey dots sit dead still with their eyes shining, turn, and bolt when the bass speaks; a drip runs
down a post. The drop sends a flood through at ankle height: a hard orange crest crosses the floor, the bass
throws jets up the posts and the whole pack streams up out of the water. Later they run the roof as one pack, the
drain swallows the water in a whirlpool, and a torch hunts them. The second flood pours in from the street above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, cone, inside, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Gutter", "artist": "Zero T/L-Side", "bpm": 174.0, "seconds": 267}
SWATCHES = {"sodium": "#ff6a00", "glare": "#ffb347", "rat": "#8fa3b0", "eyes": "#ff2a00", "murk": "#0a5a4c"}
KNOBS = {"rats": Knob(1.0, 0.2, 1.5)}
PADS = {"flood": Pad("fire", "glare"), "scatter": Pad("fire", "rat")}
PAIRS = 4


def setup(cube):
    at = Place(cube)
    # How far round the square each light of the floor and roof is, 0 to 4 sides
    x, z = np.clip(cube.xyz[:, 0] / 1.3, -1, 1), np.clip(cube.xyz[:, 2] / 1.3, -1, 1)
    lap = np.where(np.abs(x) > np.abs(z), np.where(x < 0, (z + 1) / 2, 2 + (1 - z) / 2),
                   np.where(z > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)).astype(np.float32)
    rng = cube.rng
    return {"hero": Hero("bass"), "score": Score(), "at": at, "lap": lap, "y": cube.xyz[:, 1].astype(np.float32),
            "floor": (cube.xyz[:, 1] < -0.9) & ~at.post, "roof": (cube.xyz[:, 1] > 0.9) & ~at.post,
            "place": rng.random(PAIRS) * 4, "way": np.where(rng.random(PAIRS) < 0.5, -1.0, 1.0), "go": np.zeros(PAIRS),
            "wait": rng.random(PAIRS) * 6, "high": np.zeros(PAIRS), "rng": rng, "bolt": 0,
            "drips": [], "flood": 99.0, "level": 0.0, "slosh": 0.0, "down": np.flatnonzero(cube.xyz[:, 1] < -0.98), "top": np.flatnonzero(cube.xyz[:, 1] > 0.98), "jets": np.zeros(4), "jet": 0, "run": 0.0, "spin": 0.0,
            "storm": 0.0, "on": False, "torch": 0.0, "lamp": 0.0}


def _dots(lap, places, size):
    """Hard dots on a square of four sides."""
    out = np.zeros(len(lap), np.float32)
    for p in places:
        gap = np.abs((lap - p + 2) % 4 - 2)
        out = np.maximum(out, np.clip(1.5 - 1.5 * gap / size, 0, 1))
    return out


def render(f, rgb):
    q, c = f.state, f.colour
    h, at, y, lap = q["hero"], q["at"], q["y"], q["lap"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["drips"].clear()
        q.update(flood=99.0, storm=0.0, on=False, level=0.0)
        q["jets"][:] = 0
    alive = min(1.0, 0.3 + 2.5 * f.energy)
    heard = ear.drive if s.drops else 0.0
    q["storm"] = 1.0 if s.drop else q["storm"] + (heard - q["storm"]) * (1 - np.exp(-beats / (2 if heard > q["storm"] else 6)))
    q["on"] = s.drop or bool(s.drops) and (q["storm"] > 0.25 if q["on"] else q["storm"] > 0.8 and s.drive > 0.8 and s.togo > 32)
    wild = q["on"]
    above = s.drops % 2 == 0 and s.drops > 0  # every second flood comes down from the street
    scene = ((0, 3, 2, 1) if above else (0, 1, 2, 3))[s.scene % 4] if wild else -1
    floor, roof, post = q["floor"], q["roof"], at.post

    if s.drop or f.pad["flood"].pressed:
        q["flood"], q["jet"] = 0.0, 0
        q["go"][:] = q["jets"][:] = 1.0
    q["flood"] += beats
    flood = q["flood"]
    bass = h.note
    if bass:
        q["bolt"] += 1
        q["slosh"] = 1.0
        q["jets"][(q["jet"] * (1 if above else 3)) % 4] = 1.0
        if scene in (0, 3):
            q["jets"][(q["jet"] * (1 if above else 3) + 2) % 4] = 1.0
        q["jet"] += 1
    q["slosh"] *= np.exp(-beats / 0.9)
    q["jets"] *= np.exp(-beats / (0.75 if wild else 0.5))

    # --- the street light: bars through a grate, sliding by as a car passes
    q["lamp"] += beats / 16
    quiet = 0.0 if wild else 1.0
    if quiet:
        bars = ((lap * 4.5) % 1.0 < 0.42) & floor
        gap = np.abs((lap - 4 * (q["lamp"] % 1.0) + 2) % 4 - 2)
        beam = np.clip((0.95 - gap) * 5, 0, 1)
        rgb += c["sodium"] * (bars * (0.07 + 0.55 * beam) * alive)[:, None]
        # the wet strip under it, one low line
        wet = floor & (y < -1.26)
        rgb += c["murk"] * (wet * (0.35 + 0.3 * np.sin(TAU * (lap * 3 + 2 * q["lamp"]))) * alive * 0.8)[:, None]

    # --- a drip off the street for every other beat
    if ear.beat and not wild and ear.beats % 4 == 0:
        q["drips"] = q["drips"][-2:] + [[0.0, ear.beats // 4 * 3 % 4]]
    for d in q["drips"]:
        d[0] += beats
        fall = 1.3 - 2.6 * min(1.0, (d[0] / 1.5)) ** 2
        if d[0] < 1.6:
            k = post & (at.quarter == d[1]) & (np.abs(y - fall - 0.08) < 0.09)
            rgb[k] += c["glare"] * 0.9
        else:  # and its ring on the wet floor
            corner = {0: 2.0, 1: 1.0, 2: 0.0, 3: 3.0}[d[1]]
            gap = np.abs((lap - corner + 2) % 4 - 2)
            rgb += c["glare"] * (floor * (np.abs(gap - (d[0] - 1.6) * 0.5) < 0.05) * max(0, 1 - (d[0] - 1.6) / 2) * 0.8)[:, None]
    q["drips"] = [d for d in q["drips"] if d[0] < 3.6]

    # --- the water
    goal = 0.0 if not wild else {0: 0.34, 1: 0.26, 2: 0.10, 3: 0.16}[scene] + (0.22 if above and scene == 0 else 0)
    q["level"] += (goal - q["level"]) * (1 - np.exp(-beats / 3))
    crest_at = flood * 1.7 + 0.35  # the wave crosses the floor in two beats
    along = (1.35 - f.cube.xyz[:, 2] * 0.8 - f.cube.xyz[:, 0] * 0.55) / 0.9
    if wild or q["level"] > 0.02:
        q["spin"] += beats * (0.55 if scene == 1 else 0.18)
        wave = 0.10 * np.sin(TAU * (lap / 2 - 1.6 * q["spin"])) * (0.5 + q["slosh"]) + 0.05 * np.sin(TAU * (lap * 1.25 + 2.3 * q["spin"]))
        top = -1.33 + q["level"] + wave
        came = along < crest_at if flood < 6 and not above else flood > 1.7
        under = (y < top) & came
        line = (np.abs(y - top) < 0.06) & came & (q["level"] > 0.05)
        chop = (lap * 6 + 3 * q["spin"] + (y * 14).astype(int) * 0.31) % 1.0 < 0.38  # street light broken on the water
        rgb += c["murk"] * (under * 0.40)[:, None]
        rgb += c["sodium"] * (under * chop * (0.45 + 0.5 * q["slosh"]))[:, None]
        rgb += c["glare"] * (line * 0.75)[:, None]
    if scene == 1:  # the drain opens: everything goes round and down
        turn = (at.around * 2 - q["spin"] * 1.4 + (y + 1.3) * 0.5) % 1.0
        arm = np.clip(1 - turn * 3.4, 0, 1) * np.clip(1.1 - (y + 1.3) / 1.7, 0, 1)
        rgb += c["sodium"] * (arm * post * 0.9 + arm * floor * 1.0)[:, None]
    if above and flood < 34 and wild:  # water falling in from the street
        fall = np.clip((flood * 1.6 - (1.35 - y)) * 6, 0, 1)
        strip = ((y * 2.2 + flood * 1.9 + at.lane * 3) % 1.0 < 0.34) & (at.lane < 0.6)
        rgb += c["murk"] * (post * fall * 0.45)[:, None]
        rgb += c["sodium"] * (post * fall * strip * 0.8 * (1 if scene == 0 else 0))[:, None]

    # --- the torch: only what's in its beam is seen
    q["torch"] += beats / 16
    beam = 1.0
    if scene == 3:
        p = turned(f.cube.xyz, yaw=TAU * q["torch"], pitch=np.pi - 0.75, at=(0, 1.9, 0))
        beam = inside(cone(p, 0.30), 0.03)
        rgb *= (0.45 + 0.55 * beam)[:, None]
        rgb += c["glare"] * (beam * (0.28 + 0.4 * ear.crack))[:, None]
    rgb *= (1 - 0.35 * h.shine * quiet) * s.light

    # --- jets: the bass kicks the water up the posts, or in the dry it just hits the foot of one
    reach = (q["jets"] ** 0.7 * (1.7 if wild else 0.35) * (0.7 + 0.5 * h.level))[at.quarter]
    jet = post & (y < -1.33 + q["level"] + reach) & (reach > 0.08)
    edge = np.clip(1 - (-1.33 + q["level"] + reach - y) / 0.35, 0.22, 1)
    rgb += c["glare"] * (jet * edge * (1.0 if wild else 0.8) * s.hero_light)[:, None]

    # --- the rats
    size, fur = 0.075 * f.size, c["rat"] * f.knob["rats"]
    q["wait"] -= beats
    n = q["bolt"] % PAIRS
    if bass or f.pad["scatter"].pressed or (ear.snap and not wild):
        for i in ((n, (n + 2) % PAIRS) if not f.pad["scatter"].pressed else range(PAIRS)):
            if q["wait"][i] < 0:
                q["way"][i] = -q["way"][i] if q["rng"].random() < 0.45 else q["way"][i]
                q["go"][i], q["wait"][i] = 1.0, 2.0
                q["high"][i] = q["rng"].random() < 0.2
    q["go"] *= np.exp(-beats / 0.45)
    q["go"][q["go"] < 0.06] = 0
    q["place"] = (q["place"] + q["way"] * q["go"] * beats * 2.6) % 4
    q["run"] += beats
    if scene in (-1, 3):
        seen = PAIRS if wild else min(PAIRS, 1 + s.opened // 24)  # one pair at first
        for side, up in ((q["down"], 0), (q["top"], 1)):
            for i in range(seen):
                if (scene == 3 and q["high"][i] > 0) != up:
                    continue
                p, w, go = q["place"][i], q["way"][i], q["go"][i]
                gap = (lap[side] - p + 2) % 4 - 2
                body = np.maximum(np.clip(1.5 - 1.5 * np.abs(gap) / size, 0, 1), np.clip(1.5 - 1.5 * np.abs(gap + w * 0.30) / size, 0, 1))
                tail = (gap * w < 0) & (gap * w > -0.3 - 0.9 * go) & (np.abs(y[side]) > 1.26)
                near = np.clip(1.5 - 1.5 * np.abs(gap - w * 0.09) / 0.035, 0, 1) if go < 0.1 else 0
                shine = c["eyes"] * near[:, None] if go < 0.1 else 0
                rgb[side] += (fur * (body * (0.75 + 0.7 * go) + tail * 0.35 * (go > 0.05))[:, None] + shine) * s.hero_light
    if scene == 0 or scene == 1:  # up and out, on every post, in stops and starts
        t = q["run"]
        t = np.floor(t) + np.clip((t % 1) * 1.8, 0, 1)
        k = (y * 0.9 - t * 0.62 + np.floor(at.lane * 5) * 0.37) % 1.0
        many = at.lane < (0.62 if scene == 0 else 0.35)
        climb = post & many & (k < 0.13) & (y > -1.3 + q["level"])
        rgb += fur * (climb * np.clip(flood * 0.8, 0, 1) * 1.1 * s.hero_light)[:, None]
    if scene == 2:  # the whole pack on the roof, one river of dots that doubles back on itself
        t = q["run"] / 2
        back = np.abs((q["run"] / 8) % 2 - 1) * 5.0
        gait = 0.05 * np.sin(np.pi * t)
        pack = _dots(lap, [(back + 0.21 * j + gait * (j % 2)) % 4 for j in range(9)], size)
        lone = _dots(lap, [(-back * 1.3 + 0.2 * j) % 4 for j in range(2)], size)
        rgb += fur * (roof * pack * (0.85 + 0.4 * ear.thump) * s.hero_light)[:, None]
        rgb += c["eyes"] * (roof * lone * s.hero_light)[:, None]
    # --- the crest of the flood goes over everything
    if flood < 4 and above:  # a sheet of it comes down from the street
        gap = y - (1.45 - flood * 1.5)
        rgb += c["glare"] * (np.clip(1.4 - np.abs(gap) * 5.0, 0, 1) * 1.2)[:, None]
        rgb += c["sodium"] * (np.clip(1.1 - gap / 1.1, 0, 1) * (gap > 0) * (at.lane < 0.7) * min(1.0, 4 - flood))[:, None]
    elif flood < 4:
        front = np.clip(1.4 - np.abs(along - crest_at) * 4.0, 0, 1) * (y < -0.35)
        rgb += c["glare"] * (front * 1.2)[:, None]
        rgb += c["sodium"] * (np.clip(1.2 - np.abs(along - crest_at + 0.5) * 2.4, 0, 1) * (y < -0.1) * 0.8)[:, None]

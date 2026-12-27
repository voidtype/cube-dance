"""The starter coughs in a steel pipe across the front sill. The bass opens
a stack of reed valves above its mouth, and the sharp hits spit hot swarf
back over the roof. Ignition drives a white square pressure front out from
the mouth on each kick. A second, inverted engine fires across it on the return.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pulsation", "artist": "InsideInfo/Mefjus", "bpm": 174, "seconds": 287}
SWATCHES = {"steel": "#628597", "oxide": "#ed0718", "flame": "#ff4900",
            "hot": "#ffad4d", "shock": "#fff9e1"}


def setup(cube):
    a = Place(cube)
    x, y, z = cube.xyz01.T.astype(np.float32)
    engines = []
    for u, v in ((x, y), (1 - x, 1 - y)):
        # Sill, exhaust reed bank, and distance from its mouth to each
        # point on the frame. A slight bevel keeps the far planes from
        # catching all at the same instant.
        pipe = np.flatnonzero((v < .106) & (z > .89))
        reed = np.flatnonzero((u > .89) & (z > .89) & a.post)
        dx, dy, dz = 1 - u, v, 1 - z
        r = np.maximum(np.maximum(dx, dy), dz) * .59 + .41 * (dx + dy + dz)
        # Cinders go up the other post, turn the elbow and run along the roof.
        rail = np.flatnonzero(((u < .11) | (v > .89)) & (z > .89))
        engines.append((pipe, u[pipe], cube.diagonals[pipe], reed, v[reed],
                        r, rail, (u + v)[rail], a.grain[rail]))
    ducts = np.flatnonzero((y < .103) & (z < .89) & ((x < .112) | (x > .888)))
    return dict(ducts=ducts, depth=1 - z[ducts], side=x[ducts] > .5,
                score=Score(), hero=Hero("bass", 68, 216), engines=engines,
                gain=(.35 + .65 * z).astype(np.float32), pressure=[],
                cough=9., hiss=9., open=0., heat=0., strokes=0, spark=9., start=0)


def glow(rgb, ids, color, value):
    for i in range(3):
        rgb[ids, i] += value * color[i]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("bass", 68, 216), pressure=[], cough=9., hiss=9.,
                 heat=0., open=0., spark=9., strokes=0, start=0)
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if s.drop:
        w.update(start=e.beats, pressure=[], strokes=0)
    n = e.beats - w["start"]
    pair, scene = n // 8 % 4, n // 32 % 4
    blast = max(0., min(1., (11 - s.since) / 3))
    live = min(1., f.energy * 3.2)
    full = max(blast, s.drive, .68 * e.drive)
    # Keep the first set of starter strokes mechanically separate from ignition.
    running = full * (.45 if not s.drops and s.opened < 24 else .68 if not s.drops else 1.)
    if s.calm > 5 and not blast:
        running *= .32
    # Sustained mid-bass can take the place of the sub between drum fills.
    if s.drops and s.storm > .23:
        running = max(running, min(.76, .48 * e.rumble + .52 * h.level + .23 * e.thump))
    twin = s.drops >= 2 and scene != 2 or scene == 3 and s.storm > .65
    w["cough"] += dt
    w["spark"] = 0 if h.note else w["spark"] + dt
    w["hiss"] = 0 if e.snap else w["hiss"] + dt
    if s.drop or e.kick or (e.beat and running > .6 and w["cough"] > .68 and e.rumble > .36):
        w["cough"] = 0
        w["strokes"] += 1
        if running > .22:
            invert = int(twin and w["strokes"] % 2 == 0)
            w["pressure"].append([invert, 0., running])
            if s.drop and twin:
                w["pressure"].append([1, 0., running])
    target = min(1., .73 * h.level + .35 * h.pitch + .54 * np.exp(-w["spark"] * 4))
    w["open"] += (target - w["open"]) * (1 - np.exp(-dt * 12))
    valve = w["open"]
    w["heat"] += (running * (.66 + .34 * e.rumble) - w["heat"]) * (1 - np.exp(-dt / 3.6))
    heat = max(w["heat"], blast)
    # Travelling square sections. A cherry echo leaves a black gap behind
    # the chalk-white edge. Reverse the pressure reflection every other phrase.
    wave = np.zeros_like(w["gain"])
    echo = np.zeros_like(wave)
    for pulse in w["pressure"]:
        i, age, energy = pulse
        distance = w["engines"][i][5]
        r = .12 + age * (1.22 if scene == 1 else 1.03)
        if scene == 2 and pair % 2:
            r = 1.67 - r
        d = r - distance
        power = energy * max(0., 1 - .39 * age)
        edge = np.clip((.102 + .023 * blast - abs(d)) * 46, 0, 1)
        np.maximum(wave, edge * power, out=wave)
        back = np.clip((.097 - abs(d - .258)) * 32, 0, 1)
        np.maximum(echo, back * power, out=echo)
        pulse[1] += dt
    w["pressure"] = [p for p in w["pressure"] if p[1] < 1.85]
    # On ignition, a stationary collar of fire opens on both sides of the mouth.
    if s.since < 1.7:
        mouth = w["engines"][0][5]
        collar = np.clip((.63 - mouth) * 15, 0, 1) * (mouth > .25)
        rgb += c["flame"] * (collar * min(1., 1.7 - s.since) * .87)[:, None]
    rgb += (echo * w["gain"] * (.63 + .32 * valve))[:, None] * c["oxide"]
    rgb += (wave * w["gain"] * (.8 + .12 * blast))[:, None] * c["shock"]
    hold = .26 + .74 * min(1., max(0., s.togo / 8))
    # Paired exhaust ducts leave the bottom corners. The pipe stays cherry
    # between strokes and the kick drives a bright plug down each duct.
    depth = w["depth"]
    reach = .28 + .39 * heat + .22 * valve
    ribs = (depth * 5 + np.where(w["side"], .0, .48)) % 1
    sleeve = (depth < reach) * (ribs < .69) * min(1., s.opened / 8 + heat)
    glow(rgb, w["ducts"], c["oxide"], sleeve * (.29 + .29 * heat))
    if w["cough"] < 1.15:
        plug = depth - 1.24 * w["cough"] + np.where(w["side"], .12, -.08)
        glow(rgb, w["ducts"], c["flame"], np.clip((.23 - abs(plug)) * 16, 0, 1) * running * .71)
    rgb *= hold * s.light
    for i, (pipe, u, lace, reeds, y, _, rail, bend, grit) in enumerate(w["engines"]):
        if i and (not twin or running < .32):
            continue
        k = w["cough"] + .28 * i
        # The steel flashes through gaps in the combustion chamber.
        fire = .12 + 1.93 * k
        hot = np.clip((.35 - abs(u - fire)) * 13, 0, 1)
        metal = (.29 + .14 * np.cos(36 * u)) * (1 - heat) * (1 - hot)
        bright = (.16 + .72 * heat) * np.clip(1.35 - u + .29 * valve, .15, 1)
        body = s.light * hold * (.85 if i else 1.)
        glow(rgb, pipe, c["steel"], metal * body)
        glow(rgb, pipe, c["oxide"], bright * body * (1 - .6 * hot))
        glow(rgb, pipe, c["flame"], hot * body * (.65 + .38 * running))
        glow(rgb, pipe, c["hot"], ((abs(u - fire) < .109) | (lace & (valve > .55))) * body * (.22 + .61 * heat))
        # A reed hinges at one end. The bank changes its spacing on the answer.
        teeth = 6 if pair < 2 else 4
        cell = (y * teeth + .11 * i) % 1
        if pair % 2:
            cell = 1 - cell
        aperture = .1 + .62 * valve + .13 * blast
        open_to = .29 + .65 * max(running, heat) + .13 * valve
        flap = np.clip((aperture - cell) * 15, 0, 1) * (y < open_to)
        tip = (abs(cell - aperture) < .084) & (y < open_to)
        hero = (.54 + .45 * valve + .22 * blast) * s.hero_light * (.38 + .62 * hold)
        glow(rgb, reeds, c["flame"], flap * hero)
        glow(rgb, reeds, c["shock"], tip * hero * (.26 + .58 * np.exp(-w["spark"] * 3)))
        # The snap vents a handful of white-hot fragments along the upper elbow.
        if w["hiss"] < 1.24 and running > .12:
            d = bend - (1.88 - w["hiss"] * 1.68)
            plume = np.clip(1 - abs(d) / .48, 0, 1)
            glow(rgb, rail, c["hot"], plume * (.33 + .96 * (grit > .54)) * body * running)
    rgb *= live * (.87 + .23 * blast)

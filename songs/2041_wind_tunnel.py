"""Four tolls, then a wind tunnel seen from the side. Each bell stroke is a bronze ring falling through the
frame, shaking as it goes. Then a dark smooth teardrop floats in the middle, nose to the left, seen only as the
hole it leaves and a steel glint where the frame cuts its skin, and white smoke streams left to right across the
front, parting round it. Each kick is a bow wave off the nose, each snare the air splitting up and down the posts.
The guitar solo tilts the nose and whips gold curls round the front: over the top as the tune climbs, under as it
falls. When solo and riff come together it goes supersonic: gold shock cones slam back on the beat and the hull
itself burns blue. The bell brings it all to a stop again."""
from math import exp, sin

import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Aerodynamic", "artist": "Daft Punk", "bpm": 123.18, "seconds": 211}
SWATCHES = {"bronze": "#ff7a1c", "smoke": "#dcecff", "steel": "#2f7cff", "gold": "#ffc21a", "hot": "#fff3c8"}
R = 1.46  # the body, metres. It has to be this big for the frame to feel it


def setup(cube):
    at = Place(cube)
    room = cube.xyz.astype(np.float32)
    p = np.stack((room[:, 2], room[:, 1], -room[:, 0]), 1)   # the wind blows along z here: left to right for the crowd
    half = float(np.abs(p).max())
    # Over the top (or under) the front, 0 at the middle of the left post, 1 at the middle of the right one
    over = (np.abs(np.arctan2(room[:, 1], -room[:, 0])) / np.pi).astype(np.float32)
    return {"bell": Hero("stab", 200, 1500), "hero": Hero("lead", 450, 2000), "score": Score(fade=False), "p": p, "half": half,
            "y": p[:, 1], "gone": (half - p[:, 2]) / (2 * half), "over": over, "depth": half - room[:, 2], "post": np.flatnonzero(at.post),
            "splits": [], "last": 0.5, "rad": np.hypot(p[:, 0], p[:, 1]), "loud": 0.0, "tolls": [], "curls": [], "cones": [],
            "flow": 0.0, "wind": 0.0, "solo": 0.0, "tilt": 0.0, "bank": 0.0, "quiet": 9.0, "n": 0, "clock": 0.0, "seen": 0.0,
            "fast": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, span = q.ear, q.span
    beats, thump = float(dt / span), float(ear.thump)
    s["bell"].hear(f.audio, ear, dt, span)
    if f.discontinuity:
        s["tolls"].clear(), s["curls"].clear(), s["cones"].clear(), s["splits"].clear()
        s["solo"] = s["wind"] = s["fast"] = 0.0
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - exp(-beats / (up if to > s[name] else down or up)))

    # how much wind: the band at full weight blows, with or without drums. Lone bells don't
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) / max(h.loudest, .15) if wave is not None and len(wave) else .8 * ear.drive
    ease("loud", loud, .8, 1.6)
    ease("wind", float(np.clip((s["loud"] - .36) * 5, 0, 1)) * alive, 1.0, 2.0)
    # The solo is loud with no drums under it. After that, wherever the lead is still singing
    alone = float(ear.drive < .5) * float(s["loud"] > .5)
    sings = float(np.clip((h.held - .15) * 4, 0, 1)) * (1.0 if q.drops else .3)
    ease("solo", max(alone, sings) * s["wind"], 2.0, 4.0)
    fast = float(q.drops > 0 and (q.storm > .5 or q.since < 96)) * s["wind"]
    if q.since < 1:
        s["wind"], fast = max(s["wind"], .9), 1.0
    ease("fast", fast, .3, 2.0)
    wind, solo, boost = s["wind"], s["solo"], s["fast"]
    s["clock"] += beats
    # the last bar before the big one: the fan is throttled right down
    hush = 1 - .72 * float(np.clip((4.5 - q.togo) / 1.5, 0, 1)) * (q.since > 8)

    # --- the bell: a ring falls a cube's height in two and a half beats
    s["quiet"] += beats
    still = 1 - min(1.0, wind * 2.5)
    if s["quiet"] > 1.6 and still > .5 and s["loud"] < .42 and alive > .1 and (s["bell"].note or ear.kick):
        s["quiet"] = 0.0
        s["tolls"] = s["tolls"][-3:] + [[0.0]]
    y = s["y"]
    for one in s["tolls"] if still > .01 else []:
        one[0] += beats
        t = one[0]
        at = s["half"] * (1.02 - .82 * t)
        shake = .05 * exp(-t * .7) * sin(2 * np.pi * 5 * t)
        gap = np.abs(y - at - shake)
        ring = np.clip((.21 - gap) * 14, 0, 1)
        hum = (y > at) * np.clip(np.cos((y - at) * 13) - .35, 0, 1) * np.exp(-(y - at) * 1.0)   # its overtones hang above it
        fade = exp(-t * .28) * still ** .5
        rgb += c["bronze"] * ((ring * 1.25 + .4 * hum) * fade)[:, None] + c["hot"] * (ring * exp(-t * 2.2) * still)[:, None]
    s["tolls"] = [t for t in s["tolls"] if t[0] < 3.2]

    # --- the body, and the flow round it
    s["seen"] += ((.9 if wind > .1 or q.opened < 8 and s["quiet"] < 9 else .5) * alive - s["seen"]) * (1 - exp(-beats / 4))
    ease("tilt", solo * (.55 * sin(s["clock"] * np.pi / 8) + .5 * (float(h.pitch) - .4)), .8)
    ease("bank", boost, 3.0)
    roll = s["bank"] * .7 * sin(s["clock"] * np.pi / 16)
    p = turned(s["p"], yaw=.55 * solo * sin(s["clock"] * np.pi / 12), pitch=s["tilt"], roll=roll, at=(0, .25 * s["bank"], .15))
    # a teardrop: round at the front, drawn out to a tail at the back
    z = p[:, 2]
    long = np.where(z > 0, z * 1.15, z * .82)
    xx, yy = p[:, 0] * p[:, 0], p[:, 1] * p[:, 1]
    away = np.sqrt(xx + yy * 1.12 + long * long)
    skin = away - R - .28
    outside = np.clip(skin * 14, 0, 1)
    glint = np.clip(1 - np.abs(skin) / .085, 0, 1)
    rgb += c["steel"] * (glint * s["seen"] * (1 - .55 * solo * (1 - boost)) * (.55 + .45 * thump * wind) * min(1.0, .35 + wind + still * .3))[:, None]
    hull = np.clip(-skin * 9, 0, 1) * boost * wind
    rgb += c["steel"] * (hull * (.95 * max(0.0, thump - .35)) * hush)[:, None]
    if wind > .02:
        s["flow"] += beats * (.30 + .22 * boost)
        near = R / np.maximum(away, .1)
        squeeze = np.minimum(near * near * near, .97)
        axis = np.sqrt((xx + yy) * (1 - squeeze))     # which streamline this light is on
        broken = solo * (1 - .7 * boost)
        wobble = broken * .16 * np.sin(5 * np.pi * s["gone"] - s["clock"] * 5 % (2 * np.pi)) * s["gone"] if broken > .03 else 0.0
        lines = (axis + wobble) * 5.2 + .3
        lines = np.abs(lines - np.floor(lines) - .5)
        line = np.clip((lines - .22 - .05 * solo) * 16, 0, 1)
        # puffs run down each line, quicker where the air is pinched
        run = (s["gone"] * 1.15 + .30 * squeeze - s["flow"] + .22 * np.floor(axis * 5.2 + .3)) * 2
        run -= np.floor(run)
        puff = np.clip((run - .55) * 6, 0, 1) * np.clip((1 - run) * 30, 0, 1)
        dim = 1 - .4 * solo * (1 - .5 * boost)
        rgb += c["smoke"] * (line * outside * puff * wind * dim * hush * (.80 + .35 * thump))[:, None]

    # --- a bow wave for every kick. Supersonic: thick cones on every beat, the first of four in gold
    if boost > .4 and ear.beat or boost <= .4 and ear.kick and wind > .4:
        s["n"] += 1
        s["cones"] = s["cones"][-2:] + [[0.0, boost > .4 and s["n"] % 4 == 1, 1.4 if boost > .4 else .8]]
    if q.drop:
        s["n"], s["cones"] = 1, [[0.0, True, 1.8]]
    for one in s["cones"]:
        one[0] += beats
        gap = (s["half"] - s["p"][:, 2]) + .55 - s["rad"] * (.75 if q.scene % 2 else .35) - one[0] * 1.75
        width = .25 if one[1] else .13
        shock = np.clip((width - np.abs(gap)) * 14, 0, 1) * (1 - one[0] / 2.4)
        rgb += (c["gold"] if one[1] else c["steel"]) * (shock * one[2] * wind * hush)[:, None]
        rgb += c["hot"] * (shock * np.clip((.06 - np.abs(gap)) * 20, 0, 1) * wind * hush)[:, None]
    s["cones"] = [one for one in s["cones"] if one[0] < 2.3]
    # --- the snare: the air parts at the middle of each post and shoots up and down it
    if ear.snap and wind > .4:
        s["splits"] = s["splits"][-1:] + [0.0]
    post = s["post"]
    for k, t in enumerate(s["splits"]):
        s["splits"][k] = t = t + beats
        bar = np.clip((.20 - np.abs(np.abs(y[post]) - 1.5 * (1 - exp(-t * 2.4)))) * 14, 0, 1)
        rgb[post] += c["smoke"] * (bar * exp(-t * 1.6) * 1.3 * wind * hush)[:, None]
    s["splits"] = [t for t in s["splits"] if t < 1.6]
    rgb *= float(1 - .45 * solo * h.shine) * (.4 + .6 * alive)

    # --- the solo: each note whips a gold curl round the front, over the top as the tune climbs, under as it falls
    whip = h.on and s["curls"] and s["curls"][-1][0] > .5
    if (h.note or whip) and solo > .12 and (not s["curls"] or s["curls"][-1][0] > .2):
        rise = h.pitch - s["last"]
        side = (1 if rise > 0 else -1) if abs(rise) > .02 else -s["curls"][-1][1] if s["curls"] else 1
        s["last"] = h.pitch
        s["curls"] = s["curls"][-1:] + [[0.0, side]]
    for one in s["curls"]:
        one[0] += beats
        t = one[0]
        head = 1.4 * (1 - exp(-t * 1.7))
        behind = head - s["over"] - .05 * np.sin(s["depth"] * 7 + 6 * t)
        curl = np.clip(behind * 25, 0, 1) * np.clip(1 - behind / .36, 0, 1)
        curl = curl * np.clip((.40 + .9 * (1 - exp(-t * 1.1)) - s["depth"]) * 7, 0, 1)   # torn off the front, blown back along the rails
        curl = curl * (y * one[1] > 0)
        fade = exp(-t * .8) * min(1.0, 1.5 * solo) * hush
        rgb += c["gold"] * (curl * 1.5 * fade)[:, None] + c["hot"] * (curl * curl * curl * .8 * fade)[:, None]
    s["curls"] = [one for one in s["curls"] if one[0] < 2.2]

"""Four tolls, then a wind tunnel. Each bell stroke is a bronze ring falling through the frame, shaking as it
goes. Then a dark smooth teardrop floats in the middle, seen only as the hole it leaves and a steel glint
where the frame cuts its skin, and thin white smoke lines stream front to back, bending round it, a puff
for every beat. The guitar solo tilts the shape and tears the lines into fast gold curls off its tail: every
note whips one round the back of the frame. When the solo and the riff come together it goes supersonic: shock
cones slam back from the nose on the beat, and it banks. The bell brings it all to a stop again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Aerodynamic", "artist": "Daft Punk", "bpm": 123.18, "seconds": 211}
SWATCHES = {"bronze": "#ff7a1c", "smoke": "#dcecff", "steel": "#2f7cff", "gold": "#ffc21a", "hot": "#fff3c8"}
R = 1.62  # the body, metres. It has to be this big for the frame to feel it


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    half = float(np.abs(p).max())
    # Smoke comes in at the front (z = +half). Around the back square, 0 to 1, starting at the foot
    around = (np.arctan2(p[:, 0], -p[:, 1]) / (2 * np.pi) % 1.0).astype(np.float32)
    return {"bell": Hero("stab", 200, 1500), "hero": Hero("lead", 450, 2000), "score": Score(fade=False), "p": p, "half": half,
            "y": p[:, 1], "gone": (half - p[:, 2]) / (2 * half), "lane": at.lane.astype(np.float32), "around": around,
            "back": np.clip((-p[:, 2] / half - .55) * 4, 0, 1).astype(np.float32), "tolls": [], "curls": [], "cones": [],
            "flow": 0.0, "wind": 0.0, "solo": 0.0, "tilt": 0.0, "bank": 0.0, "quiet": 9.0, "n": 0, "clock": 0.0, "seen": 0.0,
            "fast": 0.0, "since": 9.0, "busy": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, span = q.ear, q.span
    beats = dt / span
    s["bell"].hear(f.audio, ear, dt, span)
    if f.discontinuity:
        s["tolls"].clear(), s["curls"].clear(), s["cones"].clear()
        s["solo"] = s["wind"] = s["fast"] = 0.0
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))

    # how much wind: a steady beat blows, bells alone don't
    ease("busy", float(ear.beat or ear.snap) / max(beats, .02), 3.0)
    blowing = float(ear.drive > .45 and q.opened >= 8) * alive
    ease("wind", blowing, 2.0, 3.0)
    s["since"] += beats
    if h.note:
        s["since"] = 0.0
    ease("solo", float(np.clip((h.held - .22) * 4, 0, 1)) * s["wind"], 2.5, 4.0)
    fast = float(q.drops > 0 and (q.storm > .6 or q.since < 32)) * s["wind"]
    if q.since < 1:
        s["wind"], fast = max(s["wind"], .9), 1.0
    ease("fast", fast, .3, 2.0)
    wind, solo, boost = s["wind"], s["solo"], s["fast"]
    s["clock"] += beats

    # --- the bell: a ring falls a cube's height in two and a half beats
    s["quiet"] += beats
    still = 1 - np.clip(wind * 1.8, 0, 1)
    if s["quiet"] > 1.6 and still > .3 and alive > .1 and (s["bell"].note or ear.kick):
        s["quiet"] = 0.0
        s["tolls"] = s["tolls"][-3:] + [[0.0]]
    y = s["y"]
    for one in s["tolls"]:
        one[0] += beats
        t = one[0]
        at = s["half"] * (1.02 - .82 * t)
        shake = .05 * np.exp(-t * .7) * np.sin(2 * np.pi * 5 * t)
        gap = np.abs(y - at - shake)
        ring = np.clip((.15 - gap) * 16, 0, 1)
        hum = (y > at) * np.clip(np.cos((y - at) * 13) - .35, 0, 1) * np.exp(-(y - at) * 1.0)   # its overtones hang above it
        fade = np.exp(-t * .28) * still ** .5
        rgb += c["bronze"] * ((ring * 1.25 + .45 * hum) * fade)[:, None] + c["hot"] * (ring * np.exp(-t * 2.2) * still)[:, None]
    s["tolls"] = [t for t in s["tolls"] if t[0] < 3.2]

    # --- the body, and the flow round it
    s["seen"] += ((.9 if wind > .1 or q.opened < 8 and s["quiet"] < 9 else .5) * alive - s["seen"]) * (1 - np.exp(-beats / 4))
    ease("tilt", solo * (.55 * np.sin(s["clock"] * np.pi / 8) + .5 * (h.pitch - .4)), .8)
    ease("bank", boost, 3.0)
    roll = s["bank"] * .7 * np.sin(s["clock"] * np.pi / 16)
    p = turned(s["p"], yaw=.55 * solo * np.sin(s["clock"] * np.pi / 12), pitch=s["tilt"], roll=roll, at=(0, .25 * s["bank"], .15))
    # a teardrop: round at the front, drawn out to a tail at the back
    z = p[:, 2]
    long = np.where(z > 0, z * 1.15, z * .82)
    away = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 * 1.12 + long ** 2)
    skin = away - R - .28
    outside = np.clip(skin * 14, 0, 1)
    glint = np.clip(1 - np.abs(skin) / .075, 0, 1)
    rgb += c["steel"] * (glint * s["seen"] * (.55 + .45 * ear.thump * wind) * np.clip(.35 + wind + still * .3, 0, 1))[:, None]
    if wind > .02:
        s["flow"] += beats * (.30 + .22 * boost)
        squeeze = np.clip((R / np.maximum(away, .1)) ** 3, 0, .97)
        axis = np.hypot(p[:, 0], p[:, 1]) * np.sqrt(1 - squeeze)     # which streamline this light is on
        broken = solo * (1 - .7 * boost)
        wobble = broken * .16 * np.sin(5 * s["gone"] * np.pi - s["clock"] * 5) * s["gone"]
        lines = np.abs(((axis + wobble) * 5.2 + .3) % 1.0 - .5)
        line = np.clip((lines - .27) * 12, 0, 1)
        # puffs run down each line, quicker where the air is pinched
        run = (s["gone"] * 1.15 + .30 * squeeze - s["flow"] + .22 * np.floor(axis * 5.2 + .3)) % .5 * 2
        puff = np.clip((run - .42) * 3.0, 0, 1) * np.clip((1 - run) * 30, 0, 1)
        dim = 1 - .55 * solo * (1 - boost)
        rgb += c["smoke"] * (line * outside * puff * wind * dim * (.62 + .30 * ear.thump + .25 * boost))[:, None]

    # --- supersonic: cones off the nose, one a beat, two beats to cross
    if boost > .4 and ear.beat:
        s["n"] += 1
        s["cones"] = s["cones"][-2:] + [[0.0, s["n"] % 4 == 1]]
    if q.drop:
        s["cones"] = [[0.0, True]]
    for one in s["cones"]:
        one[0] += beats
        rad = np.sqrt(s["p"][:, 0] ** 2 + s["y"] ** 2)
        gap = (s["half"] - s["p"][:, 2]) + .55 - rad * (.75 if q.scene % 2 else .35) - one[0] * 1.75
        width = .26 if one[1] else .13
        shock = np.clip((width - np.abs(gap)) * 14, 0, 1) * (1 - one[0] / 2.4)
        rgb += (c["gold"] if one[1] else c["steel"]) * (shock * 1.25 * boost)[:, None]
        rgb += c["hot"] * (shock * np.clip((.06 - np.abs(gap)) * 20, 0, 1) * boost)[:, None]
    s["cones"] = [one for one in s["cones"] if one[0] < 2.3]
    rgb *= (1 - .35 * solo * h.shine) * (.4 + .6 * alive)

    # --- the solo: each note whips a gold curl round the back, left and right by turns
    if h.note and solo > .12:
        side = 1 if len(s["curls"]) == 0 or s["curls"][-1][1] < 0 else -1
        s["curls"] = s["curls"][-3:] + [[0.0, side, .10 + .36 * h.pitch]]
    for i, one in enumerate(s["curls"]):
        one[0] += beats
        t = one[0]
        # starts at the note's height on its side and winds on round, forward along the rails a little
        start = one[2] if one[1] > 0 else 1 - one[2]
        along = ((s["around"] - start) * one[1] + .10 * np.sin(s["gone"] * 9 + 6 * t)) % 1.0
        head = .16 + .42 * (1 - np.exp(-t * 2.2))
        arc = (along < head) * np.clip(1 - (head - along) / .30, 0, 1)
        curl = arc * np.maximum(s["back"], np.clip((s["gone"] - 1 + .55 * np.exp(-t * 1.5)) * 6, 0, 1))
        fade = np.exp(-t * 1.5) * solo
        rgb += c["gold"] * (curl * 1.25 * fade)[:, None] + c["hot"] * (curl ** 4 * .8 * fade)[:, None]
    s["curls"] = [one for one in s["curls"] if one[0] < 2.2]

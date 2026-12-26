"""One very bad night out, seen through one pair of eyes. The horizon is a sickly green line cutting the front of the
cube with murky water under it. Every snare lurches it over, it hangs there too steep, and the next bar snaps it level.
The bass gives you double vision: a red and a violet horizon slide out of the green one. Door frames in sodium orange
come rushing out of the dark on the kicks, always too close, never quite straight.

It begins nearly sober, just swaying. As a drop comes the eyelids close to a slit. Then the scenes: lurching, the
ceiling strip lights of a corridor flying over, and the bed spins, where the whole room turns and won't stop. In the long
breakdown the singer takes over and the horizon melts into a saffron ribbon that rises and falls with her voice. At
the last drop a white mirror line splits the front down the middle, and the other half looks back at you in crimson.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Smack My Bitch Up", "artist": "The Prodigy", "bpm": 136.2, "seconds": 342}
SWATCHES = {"sick": "#8dff1f", "murk": "#1f7a18", "red": "#ff1a26", "bruise": "#6a18ff", "door": "#ff8a1c",
            "tube": "#e2fff2", "saffron": "#ff9d14", "wine": "#c4105a", "mirror": "#fff6ec", "me": "#ff1838", "gore": "#7a0a16"}


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("voice", 350, 1500), "score": Score(), "at": g,
            "front": np.where(g.z > .7, 1.0, .55).astype(np.float32),
            "roof": (g.y > .7), "seam": (g.z > .7) & (np.abs(g.x) < .6), "turn": g.around.astype(np.float32),
            "roll": 0.0, "rollv": 0.0, "goal": 0.0, "way": 1, "high": 0.0, "highv": 0.0, "spin": 0.0, "flow": 0.0,
            "sway": 0.0, "rush": 0.0, "doors": [], "count": 0, "last": 0.0, "split": 0.0, "ribbon": 0.0, "lift": 0.0,
            "calm": 0.0, "kick": 0.0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["doors"], st["roll"], st["rollv"], st["goal"] = [], 0.0, 0.0, 0.0
    p = float(a.beat)
    tick = p < st["last"] - .5
    st["last"] = p
    st["count"] += tick
    if s.drop:
        st["count"], st["calm"] = 0, 0.0
        st["rollv"] += 14 * st["way"]
    n, drive, storm = st["count"], s.drive, s.storm
    st["calm"] += (float(drive < .45) - st["calm"]) * (1 - np.exp(-beats / 2))
    calm, up = st["calm"], 1 - st["calm"]
    scene = s.scene % 3 if storm > .7 else 0
    mirror = s.drops >= 2 and storm > .6
    fierce = .35 + .65 * storm

    # --- balance: a stiff spring that always goes too far
    st["sway"] += beats / 8
    if ear.snap and up > .5:
        st["way"] = -st["way"]
        st["goal"] = st["way"] * (.3 + .75 * storm * (.55 + .45 * f.cube.rng.random()))
        st["high"] += .12 * st["way"] * storm
    if tick and n % 4 == 0:
        st["goal"] = 0.0
    if scene == 2:
        st["spin"] += beats / 4 * TAU / 2 * (1 + .8 * ear.thump)
    else:
        st["spin"] -= st["spin"] * (1 - np.exp(-beats / .7))
        st["spin"] = 0.0 if abs(st["spin"]) < .01 else st["spin"]
    if st["spin"] > TAU and scene == 2:
        st["spin"] -= TAU
    step = min(dt, .04)
    st["rollv"] += ((st["goal"] - st["roll"]) * 210 - st["rollv"] * 11) * step
    st["roll"] += st["rollv"] * step
    st["highv"] += ((.18 * np.sin(TAU * st["sway"]) - .1 + .35 * h.level * up - st["high"]) * 70 - st["highv"] * 8) * step
    st["high"] += st["highv"] * step
    roll = st["roll"] + st["spin"] + .16 * np.sin(TAU * st["sway"] * .7)
    side = np.abs(g.x) * 2 - 1 if mirror else g.x + .35 * g.z - .35
    q = (g.y * np.cos(roll) + side * np.sin(roll) - st["high"]).astype(np.float32)
    st["flow"] += beats * (.25 + .9 * ear.rumble)
    st["split"] += (ear.rumble * (.12 + .45 * storm) - st["split"]) * (1 - np.exp(-dt / .06))
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / .5)

    # --- murky water, then the two ghosts
    alive = up * (.4 + .6 * fierce)
    water = (q < -.1) & ((q * 3.2 + st["flow"]) % 1 < .3)
    wet = water * np.clip(1.15 + .6 * q, .15, 1) * st["front"] * (.3 + .35 * storm + .4 * st["kick"]) * alive
    if mirror:
        left = (g.x < 0).astype(np.float32)
        rgb += c["murk"] * (wet * left)[:, None] + c["gore"] * (wet * 1.5 * (1 - left))[:, None]
    else:
        rgb += c["murk"] * wet[:, None]
    wide = .06 + .09 * storm ** 2
    for way, ink in ((1, "red"), (-1, "bruise")):
        gap = np.abs(q - way * (.1 + st["split"]))
        rgb += c[ink] * (np.clip((wide - gap) * 30, 0, 1) * st["front"] * .95 * alive * min(1, 5 * st["split"]))[:, None]

    # --- door frames, on the kicks
    if (ear.kick or tick and storm > .7) and drive > .5 and (not st["doors"] or st["doors"][-1][0] > .4):
        st["doors"] = st["doors"][-2:] + [[0.0, .45 * (1 if len(st["doors"]) % 2 else -1) * (.6 + .4 * f.cube.rng.random())]]
    for door in st["doors"]:
        door[0] += beats / (1.0 + .5 * (storm < .6))
    st["doors"] = [d for d in st["doors"] if d[0] < 1.25]
    for age, tilt in st["doors"]:
        z = -1.5 + 3.0 * age ** 1.6
        gap = np.abs(g.z + tilt * g.x + .12 * g.y - z)
        rgb += c["door"] * (np.clip((.16 + .16 * storm ** 2 - gap) * 14, 0, 1) * (.25 + .85 * min(1, age)) * fierce * (.6 + .5 * storm))[:, None]

    # --- a corridor's strip lights flying overhead, and the sides streaking by
    st["rush"] += beats * 1.5
    if scene == 1 or storm < .45 and calm < .9:
        bright = 1.0 if scene == 1 else .2
        over = st["roof"] & (((g.z * .5 + .5 * g.x) * 1.4 - st["rush"]) % 1 < .34)
        rgb += c["tube"] * (over * bright * up * (.6 + .4 * ear.crack))[:, None]

    # --- her: the horizon melts into a ribbon
    if calm > .03:
        st["ribbon"] += beats / 12
        st["lift"] += ((h.pitch - .4) * 1.1 * h.shine - st["lift"]) * (1 - np.exp(-beats / .8))
        wave = st["lift"] + .55 * np.sin(TAU * (st["turn"] * 2 - st["ribbon"])) + .18 * np.sin(TAU * (st["turn"] * 3 + st["ribbon"] * 1.7))
        gap = g.y - wave
        glow = .45 + .75 * h.level
        size = .13 + .17 * h.level
        rgb += c["saffron"] * (np.clip((size - np.abs(gap)) * 14, 0, 1) * glow * calm)[:, None]
        veil = (gap < -size) & ((gap * 4) % 1 < .35)
        rgb += c["wine"] * (veil * np.clip(1 + .5 * gap, .2, 1) * (.4 + .35 * h.level) * calm)[:, None]

    # --- the mirror
    if mirror:
        rgb += c["mirror"] * (st["seam"] * np.clip((.05 + .16 * st["kick"] - np.abs(g.x)) * 40, 0, 1) * 1.1)[:, None]

    # --- eyelids: a blink every eight bars, and closing to a slit before a drop
    lid = 1.3
    if s.togo < 9 and up > .3:
        lid = .1 + 1.0 * max(0, (s.togo - 1) / 8)
    elif storm > .7 and n % 32 == 31:
        lid = 1.3 * abs(2 * p - 1)
    if lid < 1.2:
        rgb *= np.clip((lid - np.abs(g.y + .1)) * 12, 0, 1)[:, None]
    rgb *= s.light

    # --- the horizon itself, always on top
    line = np.clip((.075 + .1 * storm ** 2 - np.abs(q)) * 30, 0, 1) * (.75 + .55 * h.level) * st["front"] * up * s.hero_light
    if lid < 1.2:
        line = line * np.clip((lid - np.abs(g.y + .1)) * 12, .12, 1)
    rgb *= 1 - .8 * np.clip(line, 0, 1)[:, None]
    if mirror:
        rgb += c["sick"] * (line * left)[:, None] + c["me"] * (line * 1.2 * (1 - left))[:, None]
    else:
        rgb += c["sick"] * line[:, None]

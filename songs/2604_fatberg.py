"""A fatberg in a Victorian sewer. A pale greasy lump is wedged between the two front posts, a trickle
of dirty jade squeezes past under it, brick arches creak behind, and two head torches climb down, poke
it and back off. Every growl of the bass slaps more fat on, always worse on one side. At the drop the pressure
wins: one fat, lopsided, greasy yellow lump swells out of that front corner, half a face wide, and two beats later
a jade flood tears it loose and carries it across, bobbing from post to post and flinging bits up the frame.
The next drop bursts out of the other corner. Every other time the flood is a whirlpool, and after the long
breakdown the pipe fills from the roof too."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Fatso (Original Mix)", "artist": "Metrik", "bpm": 174, "seconds": 230}
SWATCHES = {"tallow": "#e8c04c", "grease": "#8a7430", "jade": "#00b25e", "foam": "#9dffcb",
            "brick": "#8a2408", "torch": "#fff3d6"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 1.0
    # How far along the front frame from the middle of the top beam, down either post
    down = np.where(front & (y > 1.0), np.abs(x), np.where(front & (np.abs(x) > 1.0), 2.6 - y, 9.0)).astype(np.float32)
    frame, posts = np.flatnonzero(down < 9), np.flatnonzero(front & (np.abs(x) > 0.85))
    floor, brick = np.flatnonzero(y < -1.12), np.flatnonzero((z < -1.0) & (y > -1.0))
    lumps = ((np.sin(5.1 * y + 2.3 * x + 1.1) + 0.7 * np.sin(8.7 * y - 3.1 * z + 4 * x) + np.sin(3.3 * z + 2.2 * x)) / 2.7).astype(np.float32)
    joint = np.where(np.abs(x) > 1.0, (y + 1.3) / 0.26 % 1.0, (x / 0.36 + 0.5) % 1.0).astype(np.float32)
    mottle = (0.55 + 0.45 * np.sin(17 * y + 9 * x + 6 * z)).astype(np.float32)
    return {"xyz": cube.xyz.astype(np.float32), "mottle": mottle, "hero": Hero("bass", 160, 420), "score": Score(), "x": x, "y": y, "z": z, "lumps": lumps,
            # just the lights each part can touch, so a frame stays quick
            "frame": frame, "down": down[frame], "left": x[frame] < 0,
            "posts": posts, "py": y[posts], "pleft": x[posts] < 0, "plump": lumps[posts], "pmottle": mottle[posts],
            "floor": floor, "run": (0.55 * x + 0.3 * z)[floor], "brick": brick, "joint": joint[brick],
            "creak": np.sin(9 * y + 5 * x)[brick], "ripple": 7 * x + 6 * z,
            "mass": 0.12, "slaps": [], "chunks": [], "flow": 0.0, "slosh": 0.0, "push": 0.0, "turn": 0.0,
            "torch": np.array([0.3, 0.9]), "aim": np.array([0.3, 0.9]), "step": 0, "flung": 0, "quake": 0.0, "squelch": 0.0, "side": 1.0}


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v["slaps"].clear(), v["chunks"].clear()
        v["mass"] = 0.12
    x, y, z, beats = v["x"], v["y"], v["z"], f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip((s.storm - 0.42) / 0.35, 0, 1))  # a verse is still the blocked pipe
    wedged = float(np.clip(1.2 - 1.4 * storm, 0, 1))
    # the corner it bursts from: the right one first, then they take turns
    side = 1.0 if (s.drops + (s.since > 24 and storm < 0.4)) % 2 or not s.drops else -1.0
    if s.drop:
        v["mass"], v["push"], v["side"] = 0.15, 0.0, side
        v["slaps"].clear(), v["chunks"].clear()
    v["flow"] += beats * (0.35 + 0.9 * storm)
    v["quake"] += (h.level - v["quake"]) * (1 - np.exp(-f.dt / 0.06))

    # --- the blocked pipe ---------------------------------------------------------
    if h.note and wedged > 0.3:
        v["mass"] = min(1.0, v["mass"] + 0.022)
        v["step"] += 1
        v["slaps"] = v["slaps"][-4:] + [[0.0, v["step"] % 2, (v["step"] * 0.618) % 1.0 * 2 - 1]]
    tall, mid = 0.30 + 0.72 * v["mass"] + 0.07 * v["quake"], -0.32 + 0.12 * v["mass"]
    if wedged > 0.01:
        on = alive * wedged * float(np.clip(s.togo / 8, 0.35, 1))  # it goes tight and dim before it bursts
        # brick arches, a course at a time, creaking under the load
        gap = np.abs(v["joint"] - 0.5 + 0.10 * v["quake"] * v["creak"])
        rgb[v["brick"]] += c["brick"] * ((gap < 0.34) * ((0.30 + 0.6 * v["quake"] * v["mass"]) * on))[:, None]
        # the trickle: short dirty dashes pushed along the floor, thinner as the plug grows
        run = (v["run"] - v["flow"]) % 1.0
        rgb[v["floor"]] += c["jade"] * ((run < 0.42 - 0.2 * v["mass"]) * (0.75 * on))[:, None]
        # the berg
        heavy = np.where(v["pleft"] == (side < 0), 1.0, 0.45)  # it sags to one side
        edge = tall * heavy * (1 + 0.28 * v["plump"]) - np.abs(v["py"] - mid + 0.5 * (1 - heavy))
        body = np.clip(edge / 0.03, 0, 1)
        skin = np.clip(1 - np.abs(edge - 0.05) / 0.06, 0, 1) * body
        fat = (skin * 0.8 * on).astype(np.float32)
        for one in v["slaps"]:
            one[0] += beats
            fade = np.exp(-one[0] / 1.1) * on * 1.3
            spot = np.abs(v["py"] - (-0.25 + one[2] * tall * 0.85)) / (0.13 + 0.10 * min(1.0, one[0]))
            fat += np.clip(1.5 - spot, 0, 1) * (v["pleft"] == (one[1] == 0)) * fade
        v["slaps"] = [one for one in v["slaps"] if one[0] < 4]
        rgb[v["posts"]] += c["grease"] * (body * v["pmottle"] * ((0.38 + 0.35 * v["quake"]) * on))[:, None] + c["tallow"] * fat[:, None]
        # two head torches come down for a look, and jump back when it growls
        if s.ear.beat and s.ear.beats % 4 == 0:
            i = s.ear.beats // 4 % 2
            v["aim"][i] = max(0.25, 2.6 - mid - tall - 0.12)
            v["aim"][1 - i] = 0.35 + 0.5 * f.cube.rng.random()
        v["torch"] += (v["aim"] - 0.25 * v["quake"] - v["torch"]) * (1 - np.exp(-beats / 0.7))
        beam = np.clip(1.6 - np.abs(v["down"] - np.where(v["left"], v["torch"][0], v["torch"][1])) / 0.13, 0, 1)
        rgb[v["frame"]] += c["torch"] * (beam * 0.9 * on)[:, None]

    # --- the flood ----------------------------------------------------------------
    burst, from_ = s.since, v["side"]
    if storm > 0.02:
        if s.ear.beat:
            v["slosh"] = 1.0 if s.ear.beats % 2 else -1.0
        v["push"] += (v["slosh"] - v["push"]) * (1 - np.exp(-beats / 0.30))
        v["turn"] += beats / 8
        if (s.scene + (s.drops % 2 == 0)) % 2:  # a whirlpool: the whole surface leans and goes round
            a = TAU * v["turn"]
            tilt = x * (0.72 * np.sin(a)) + z * (0.72 * np.cos(a))
        else:
            tilt = x * (0.52 * v["push"]) + 0.13 * np.sin(2.6 * z - 5 * v["flow"])
        surge = 0.55 * np.clip(burst - 1, 0, 1) * np.exp(-max(0.0, burst - 2) / 7)
        depth = -0.38 + float(surge) + 0.28 * s.ear.rumble + 0.06 * np.sin(v["ripple"] + 9 * v["flow"]) + tilt - y
        streak = ((0.9 * z + 0.5 * v["push"] * x + 0.35 * y - 1.1 * v["flow"]) * 1.4) % 1.0 < 0.55
        solid = 0.22 + 0.50 * float(np.exp(-max(0.0, burst - 2) / 8))  # a wall of it at first, then streaks
        water = np.clip(depth * 50, 0, 1) * (solid + (1 - solid) * streak)
        crest = np.clip(1.5 - np.abs(depth) * 11, 0, 1)
        if s.drops >= 4:  # it comes in through the roof as well
            above = y - 1.02 + 0.5 * tilt
            water = np.maximum(water, np.clip(above * 50, 0, 1) * (0.05 + 0.6 * streak))
            crest = np.maximum(crest, 0.8 * np.clip(1.4 - np.abs(above) * 16, 0, 1))
        show = storm * (1 - 0.25 * h.shine)
        if burst < 2.6:  # it squirts out round the lump, then breaks through and runs across
            show = show * np.clip((0.9 + 2.2 * max(0.0, burst - 0.8) - (1.3 - from_ * x) - 0.5 * (1.3 - z)) * 6, 0, 1)
        rgb += c["jade"] * (water * show)[:, None] + c["foam"] * (crest * show)[:, None]

    # --- the lump: swells out of its corner, is torn loose, and bobs from post to post --------------
    if storm > 0.02 and s.drops:
        if s.ear.kick:
            v["squelch"] = 1.0
        v["squelch"] *= np.exp(-beats / 0.4)
        if burst < 2:
            size, where = 0.95 + 0.40 * (1 - np.exp(-5 * burst)), from_ * 1.15
            high = -0.50
        else:
            size = 0.78 + 0.57 * np.exp(-(burst - 2) / 1.2)
            where = from_ * 1.15 * np.cos(np.pi * (burst - 2) / 8)
            high = -1.0 + 0.62 * abs(where / 1.15) ** 2 + 0.12 * v["push"] * np.sign(where)
        size *= 1 + 0.10 * v["squelch"]
        off = v["xyz"] - np.array([where, high, 1.12], np.float32)
        # lopsided: it bulges towards the middle of the face, and its edge is all knobs
        off[:, 0] *= np.where(off[:, 0] * from_ < 0, 0.92, 1.25)
        far = np.sqrt(np.square(off).sum(axis=1))
        rim = size * (1 + 0.24 * v["lumps"]) - far
        lump = np.clip(rim * 25, 0, 1) * (storm if burst > 20 else 1.0)
        shine = np.clip(1.4 - np.abs(rim - 0.09) / 0.07, 0, 1)
        rgb *= (1 - lump)[:, None]
        rgb += c["grease"] * (lump * (0.35 + 0.65 * v["mottle"]))[:, None] + c["tallow"] * (lump * (0.25 * v["mottle"] + 0.75 * shine + 0.35 * v["squelch"]))[:, None]
    rgb *= s.light if burst > 2 else 1.0

    # --- the hero: lumps of fat, flung up a post, over the corner, splat in the middle ----
    if storm > 0.5 and burst > 4 and (s.ear.kick or s.ear.snap or h.note):
        if not v["chunks"] or v["chunks"][-1][0] > 0.9:
            v["flung"] += 1
            v["chunks"] = v["chunks"][-4:] + [[0.0, v["flung"] % 2, 0.13 + 0.08 * (v["flung"] % 3 == 0)]]
    if v["chunks"]:
        fat = np.zeros(len(v["frame"]), np.float32)
        for one in v["chunks"]:
            one[0] += beats
            away = v["down"] - (2.5 - 2.5 * min(1.0, one[0] / 1.5) ** 0.7)
            fade = np.clip(3 - 1.2 * one[0], 0, 1) * storm * s.hero_light
            tail = np.clip(1 - away / 0.7, 0, 1) * (away > 0) * 0.22
            fat += (np.clip(1.6 - np.abs(away) / one[2], 0, 1) * 1.3 + tail) * fade * (v["left"] == (one[1] == 0))
        v["chunks"] = [one for one in v["chunks"] if one[0] < 2.6]
        rgb[v["frame"]] += c["tallow"] * fat[:, None]

"""The last seconds before sunrise. Night is a few huge sheets of crystal, seen only as thin cold
cuts where their faces pass through the frame, and orange leaks out only where two of them cross.

The growling bass is the light behind the night: each note (or kick, under one endless growl) wrenches one sheet to a new angle about
a hinge somewhere on the frame, and the crossing there burns as loud as the bass does. A snare
moves the hinge. The intro is a single cold sheet; the second brings the first leak. In a breakdown
two sheets lie down almost flat, scissoring slowly, so a long ember slides along the horizon.
At the drop the horizon bursts: jaws of night hinged on one corner post are flung wide with the day
between them, snap to a slit and are forced open a notch a beat, then do it from the opposite post. After that the scenes are three
sheets, two racks of blades that cross in many hot chips, and the sun itself with black sheets
cutting it. A second drop cracks upright instead of flat and starts with the sun.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Break of Dawn", "artist": "G Jones/Eprom", "bpm": 130.0, "seconds": 250}
SWATCHES = {"night": "#2614c8", "ice": "#7aa8ff", "leak": "#ff4a00", "sun": "#ff9a2e"}


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def setup(cube):
    c = cube.corner_xyz
    mids = np.array([(c[i] * (1 - t) + c[i ^ b] * t) for i in range(8) for b in (1, 2, 4)
                     if not i & b for t in (0.3, 0.7)], np.float32)
    # Steep, tilted cuts. Consecutive ones are far apart, so every note is a wrench.
    turns = unit(np.array([(1, .5, .2), (-.3, 1, .7), (.6, -.4, 1), (-1, .6, .5), (.2, 1, -.8),
                           (.9, .3, -1), (-.7, 1, -.2), (.4, -.7, .9)], np.float32))
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube),
            "xyz": np.array(cube.xyz, np.float32), "mids": mids, "turns": turns,
            "n": turns[:3].copy(), "goal": turns[:3].copy(), "p": mids[5].copy(), "p_goal": mids[5].copy(),
            "show": np.array([1.0, 0, 0]), "count": 0, "hinge": 5, "gap": 9.0, "moved": 9.0,
            "sway": 0.0, "slide": 0.0, "heat": 0.0, "flare": 0.0, "busy": 0.0}


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["heat"] = st["flare"] = st["busy"] = 0.0
    st["busy"] *= np.exp(-beats / 8)
    if h.note:
        st["busy"] += 1
    # halftime has few kicks, so a busy bass also keeps the sheets on their feet
    calm = s.calm > 6 and s.since > 8 and (st["busy"] < 3.0 or s.since > 900 and s.calm > 14)
    raging = (s.storm > 0.5 or st["busy"] > 3.0) and s.drops > 0
    scene = (s.scene + (2 if s.drops > 1 else 0)) % 3 if raging else -1

    # --- the wrench: a note turns one sheet, a snare moves the hinge they share
    st["gap"] += beats
    st["moved"] += beats
    # one endless growl has no new notes, so there the kick does the wrenching
    if (h.note and st["gap"] > 0.45 or ear.kick and st["gap"] > (0.9 if raging else 1.9)) and not calm:
        st["gap"], st["flare"] = 0.0, 1.0
        st["count"] += 1
        i = st["count"] % (3 if scene == 0 else 2)
        st["goal"][i] = st["turns"][(st["count"] * 3 + i) % 8]
    if (ear.snap and st["moved"] > 0.9 or st["moved"] > 8) and not calm:
        st["moved"] = 0.0
        st["hinge"] = (st["hinge"] + 7) % 24
        st["p_goal"] = st["mids"][st["hinge"]]
    st["sway"] += beats
    st["slide"] += beats * (0.06 + 0.12 * h.level)
    if calm:  # they lie down, nearly parallel
        a, w = 0.055 * st["sway"], 0.16 + 0.05 * np.sin(0.11 * st["sway"])
        lie = np.array([np.cos(a) * w, 1, np.sin(a) * w], np.float32)
        st["goal"][0] = unit(lie)
        st["goal"][1] = unit(lie * (-1, 1, -1))
        # the crossing slides round the sill, so the ember runs along whole rails
        w = 0.10 * st["sway"]
        st["p_goal"] = np.clip(np.array([1.7 * np.cos(w), -1.17, 1.7 * np.sin(w)], np.float32), -1.2, 1.2)
    quick = 1 - np.exp(-beats / (3.0 if calm else 0.10))
    st["n"] = unit(st["n"] + (st["goal"] - st["n"]) * quick)
    st["p"] = st["p"] + (st["p_goal"] - st["p"]) * quick
    second = calm or s.opened >= 16 or s.drops > 0
    want = np.array([1.0, second, scene == 0], np.float32)
    st["show"] += (want - st["show"]) * (1 - np.exp(-beats / 0.7))
    st["heat"] += (h.level - st["heat"]) * (1 - np.exp(-beats / 0.12))
    st["flare"] *= np.exp(-beats / 0.45)
    heat = (0.6 + 0.2 * np.sin(0.4 * st["sway"]) if calm else 0.16 + 0.84 * st["heat"]) * alive

    # --- the sheets
    far = (xyz - st["p"]) @ st["n"].T.astype(np.float32)
    half = 0.17 + 0.04 * np.sin(0.2 * st["sway"]) if calm else (0.42 if raging else 0.27) + 0.09 * ear.thump * s.drive + 0.09 * st["flare"]
    if scene == 1:  # each sheet is a rack of blades
        far = (far + st["slide"] * np.array([1, -1, 1], np.float32) + 0.65) % 1.3 - 0.65
        half = 0.24 + 0.06 * st["flare"]
    d = np.abs(far) - half
    show = st["show"]
    cold, hot = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    for i in range(3):
        if show[i] > 0.02:
            cold = np.maximum(cold, np.maximum(skin(d[:, i], 0.08), 0.3 * st["flare"] * inside(d[:, i], 0.015)) * show[i])
            for j in range(i):
                hot = np.maximum(hot, inside(np.maximum(d[:, i], d[:, j]), 0.015) * show[i] * show[j])
    if scene == 2:  # the sun comes up behind the sheets, which are now only shadow
        r = 1.0 + 0.45 * st["heat"] + 0.2 * st["flare"]
        rise = min(1.0, (s.since % 32) / 24)
        a = 0.196 * st["sway"]
        centre = np.array([1.25 * np.cos(a), -1.3 + 1.9 * rise, 1.25 * np.sin(a)], np.float32)
        ball = np.sqrt(np.square(xyz - centre).sum(axis=1)) - r
        shade = np.minimum(d[:, 0], d[:, 1])
        hot = inside(np.maximum(ball, -shade), 0.015)
        cold *= 1 - 0.4 * rise  # night fades as it climbs

    # --- the drop: jaws of night prised open on one post, then on the one opposite
    jaws = float(np.clip((8 - s.since) * 4, 0, 1)) if s.drops else 0.0
    if jaws > 0:
        side = 1 if s.since < 4 else -1
        bite = s.since % 4
        if bite < 1:  # flung wide on the beat, then snapping shut
            notch, burst = 3.4 - 1.8 * np.clip((bite - 0.7) / 0.3, 0, 1) ** 2, np.exp(-bite / 0.6)
        else:
            notch, burst = np.floor(bite) + 1 - np.exp(-(s.since % 1) / 0.10), 0.0
        out = (g.x + side * g.z) * side / 2 + 1  # 0 at the hinge, 2 at the far post
        up = (g.x - side * g.z) / 1.4 if s.drops > 1 else g.y
        mouth = (np.abs(up) - out * 0.18 * notch) * 1.3
        day = inside(mouth, 0.02)
        # only the light just inside the teeth is full; the gulf behind it glows with the bass
        hot = hot * (1 - jaws) + jaws * day * np.where(mouth > -0.22, 1.0, max(burst, 0.25 + 0.5 * st["heat"]))
        cold = cold * (1 - jaws) + jaws * skin(mouth - 0.12, 0.06)
        heat = max(heat, (0.85 + 0.15 * burst) * jaws)
        st["flare"] = max(st["flare"], burst)

    cold *= (1 - 0.8 * np.clip(hot, 0, 1))
    rim = 0.40 + 0.35 * ear.crack + 0.25 * st["flare"]
    rgb += (c["night"] * 1.0 + c["ice"] * rim) * (cold * alive * (0.85 - 0.3 * h.shine * raging))[:, None]
    rgb *= s.light
    white = np.clip(0.5 * st["flare"] + 0.12 * st["heat"], 0, 0.6)
    rgb += (c["leak"] * (1 - white) + c["sun"] * white) * (hot * heat * 1.25 * s.hero_light)[:, None]

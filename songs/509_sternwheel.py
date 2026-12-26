"""A paddle steamer in brown water. A great red wheel, wider than the cube, turns half sunk in the frame:
its flat blades climb the front posts and flash along the rails, a heave for each beat, and muddy gold
water runs off them. Brown folds of river roll away underneath.

The bass is the boiler. Each note fires a puff up one of the two front posts, the twin funnels, and at the
top it spills along the rail as cream steam. The drop is full steam: both funnels flare at once and
the wheel takes twice the stride. After that the wake grows fat, then she goes astern with
the wheel turning the other way, then flat out with more blades than before.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Mississippi (Original Mix)", "artist": "Skope", "bpm": 105, "seconds": 234}
SWATCHES = {"paddle": "#e60f12", "mud": "#7a3c08", "gold": "#ffa114", "steam": "#ffe9c4", "deep": "#3a1a04"}


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    depth = np.clip((at.z + 1) / 2, 0, 1)
    # how far along a funnel a light is: up the post, then out along the top
    out = np.minimum(np.abs(1.3 - np.abs(x)), 9) / 2.6 + np.clip(1.3 - z, 0, 3) / 2.6
    pipe = np.where(at.y > 0.86, 1 + out, (at.y + 1) / 2)
    funnel = (at.z > 0.75) & ((np.abs(at.x) > 0.75) | (at.y > 0.86)) | (at.y > 0.86) & (at.z > 0)
    pipe = np.where(funnel, pipe, 9.0).astype(np.float32)
    stack = np.flatnonzero(pipe < 1.9)
    return {
        "stack": stack, "pipe": pipe[stack], "side": (x > 0).astype(int)[stack], "lick": at.lane[stack],
        "hero": Hero("bass", 48, 260), "score": Score(), "at": at, "x": x, "y": y, "z": z,
        "angle": np.arctan2(y + 0.55, z - 0.1).astype(np.float32),
        "far": np.hypot(y + 0.55, z - 0.1).astype(np.float32),
        "front": (0.07 + 0.93 * depth**2).astype(np.float32),
        "lane": at.lane.astype(np.float32),
        "turn": 0.0, "to": 0.0, "fall": 0.0, "roll": 0.0, "puffs": [], "n": 0, "heave": 0.0,
        "flare": np.zeros(2), "blades": 8, "sea": 0.0, "blast": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, dt / s.span, s.drive
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["puffs"].clear()
        st["flare"][:] = 0
        st["to"] = st["turn"]
    steam = s.drops > 0 and drive > 0.4
    scene = s.scene % 4 if s.drops else -1
    astern, flat_out, wake = scene == 2, scene == 3, scene == 1
    st["blades"] = 12 if flat_out else 8
    pitch = TAU / st["blades"]

    # --- the wheel: a heave on each beat, a slow drift in between ---------------------------
    if ear.beat and drive > 0.3:
        st["to"] += pitch * (0.5 if steam else 0.25) * (-1 if astern else 1)
        st["heave"] = 1.0
    st["to"] += beats * pitch * 0.10 * (-1 if astern else 1) * alive
    st["heave"] *= np.exp(-beats / 0.45)
    st["turn"] += (st["to"] - st["turn"]) * (1 - np.exp(-beats / 0.22))
    if abs(st["turn"]) > 60 * TAU:
        st["to"] -= st["turn"] // TAU * TAU
        st["turn"] %= TAU
    k = (st["angle"] - st["turn"]) / pitch
    lead = (k - np.floor(k + 0.5)) * pitch * st["far"]     # metres ahead of or behind the nearest blade
    half = (0.15 if flat_out else 0.19) + 0.05 * st["heave"] * drive
    blade = np.clip((half - np.abs(lead)) / 0.03, 0, 1)
    lip = np.clip((0.045 - np.abs(lead - half * (-0.8 if astern else 0.8))) / 0.02, 0, 1)
    push = (0.28 + (0.24 if steam else 0.10) * drive + (0.46 if steam else 0.34) * st["heave"] * drive) * (0.75 if wake else 1.0) * alive
    rgb += c["paddle"] * (blade * push * st["front"])[:, None]
    rgb += c["gold"] * (lip * push * 0.8 * st["front"])[:, None]

    # --- the river: hard-sided folds that roll back under the boat -----------------------------
    st["roll"] += beats * (0.10 + 0.30 * drive) * (-1 if astern else 1)
    st["sea"] += ((0.9 if wake else 0.35) * drive - st["sea"]) * (1 - np.exp(-beats / 2))
    swell = 0.10 * np.sin(2.2 * st["x"] + TAU * st["roll"]) + 0.08 * np.sin(3.1 * st["z"] - TAU * st["roll"])
    top = -1.12 + swell + (0.16 + 0.55 * st["sea"]) * ear.rumble
    under = np.clip((top - st["y"]) / 0.03, 0, 1) * (1 - blade)
    fold = (0.55 * np.abs(st["x"]) - 0.45 * st["z"] - 0.25 * st["y"] - st["roll"]) % 0.62 / 0.62
    fat = np.clip((fold - 0.45) / 0.04, 0, 1)
    river = under * (0.06 + fat * (0.34 + 0.30 * ear.rumble + 0.25 * st["sea"])) * alive
    rgb += c["mud"] * (river * st["front"])[:, None]
    crest = np.clip((0.05 - np.abs(st["y"] - top)) / 0.02, 0, 1) * (st["y"] > -1.15)
    rgb += c["gold"] * (crest * 0.55 * alive * st["front"])[:, None]

    # Water running off the blades
    st["fall"] += beats * (0.45 + 0.35 * drive)
    run = (0.55 * st["y"] + st["fall"] * (0.7 + 0.6 * st["lane"]) + 7 * st["lane"]) % 1.0
    drip = np.clip(1 - run / 0.16, 0, 1) * st["at"].post * (st["lane"] < 0.7)
    rgb += c["gold"] * (drip * (1 - blade) * (0.22 + 0.45 * ear.air) * alive * st["front"])[:, None]

    # The backbeat rings the ship's bell: the top corners of the front
    bell = np.clip((0.42 - np.minimum(st["at"].gaps[:, 7], st["at"].gaps[:, 3]) * 2.6) / 0.03, 0, 1)
    rgb += c["steam"] * (bell * ear.crack * drive * 0.7)[:, None]
    rgb *= s.light

    # --- the funnels: a puff of fire for each bass note ------------------------------------------
    if s.drop:
        st["blast"] = 1.0
        st["puffs"] = [[0, 0.0, 1.0], [1, 0.0, 1.0]]
        st["flare"][:] = 1
    st["blast"] *= np.exp(-beats / 2.0)
    if h.note and drive > 0.25:
        st["n"] += 1
        for side in ((0, 1) if steam and st["n"] % 4 == 0 else (st["n"] % 2,)):
            st["puffs"] = st["puffs"][-5:] + [[side, 0.0, 0.7 + 0.3 * h.pitch]]
            st["flare"][side] = 1.0
    st["flare"] *= np.exp(-beats / 0.6)
    g, side = st["pipe"], st["side"]
    top_side = rgb[st["stack"]]     # only the funnels and the rail above them
    power = (1.0 if steam else 0.6) * alive * s.hero_light
    # the fire in the pipe stands as high as the bass is loud
    tall = (0.10 + (0.45 if steam else 0.18) * h.level * (0.35 + 0.65 * st["flare"]) + 0.5 * st["blast"])[side]
    lick = 0.05 * np.sin(23 * st["lick"] + 9 * f.t)
    fire = np.clip((tall + lick - g) / 0.03, 0, 1) * drive
    heat = np.clip(1.2 - g / np.maximum(tall, 0.05), 0, 1)
    if fire.any():
        top_side *= (1 - 0.8 * fire)[:, None]
        top_side += (c["gold"] * heat[:, None] + c["paddle"] * (0.8 * (1 - heat))[:, None]) * (fire * power)[:, None]
    for p in st["puffs"]:
        p[1] += beats * 0.85
        size = (0.07 + 0.10 * p[1]) * p[2]
        puff = np.clip((size - np.abs(g - p[1])) / 0.03, 0, 1) * (side == p[0])
        fade = float(np.clip(1.7 - p[1], 0, 1)) * power
        top_side *= (1 - 0.8 * puff * min(1.0, fade))[:, None]
        top_side += c["steam"] * (puff * fade * 0.95)[:, None]
    rgb[st["stack"]] = top_side
    st["puffs"] = [p for p in st["puffs"] if p[1] < 1.7]

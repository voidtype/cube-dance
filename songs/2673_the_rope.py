"""The penance on the cliff. A net of rusty armour is hauled up a wet slate post on a rope, a heave to a
kick, and slips back half of it, with thin grey water falling beside it and moss creeping on the ledges.
At the drop the rope is cut. Red bundles clang down the posts a ledge at a time and burst along the ground,
while a sheet of pale gold, weighing nothing, tilts and drifts up through them. The melody is the climber:
a pair of gold hands reaching out from the top of the front, wider for every note.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Absolution", "artist": "Mohican Sun", "bpm": 174, "seconds": 295}
SWATCHES = {"iron": "#d92a12", "spark": "#ff7a2a", "moss": "#1f7a2e", "water": "#8fa3ad", "gold": "#ffdc8a"}
LEDGES = np.array([1.0, 0.33, -0.33, -1.0], np.float32)
FALLS = ((0, 2, 2, 0), (0, 1, 3, 2), (0, 0, 2, 2), (0, 3, 1, 2))  # which ledge each post's bundle starts on


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    post = (x > 0).astype(int) + 2 * (z < 0)       # 0 front left, 1 front right, 2 and 3 behind
    away = np.where(axis == 2, 1 - np.abs(z), 1 - np.abs(x))
    weave = (np.floor(x * 5.5) + np.floor(y * 5.5) + np.floor(z * 5.5)).astype(int) % 2 == 0
    arms = np.where(axis == 1, 2 - y, np.abs(x))   # from the middle of the top, out and down
    front = (z > 0.75) & ((axis == 1) | (axis == 0) & (y > 0))
    return {"hero": Hero("lead", 380, 1100), "score": Score(), "xyz": cube.xyz, "x": x, "y": y, "z": z,
            "post": axis == 1, "which": post, "away": away.astype(np.float32), "weave": weave,
            "side": np.maximum(np.abs(np.abs(x) - 1), np.abs(np.abs(z) - 1)), "lane": at.lane.astype(np.float32),
            "arms": np.where(front, arms, 99).astype(np.float32), "flat": np.where(axis == 2, z, x),
            "load": -0.8, "load_to": -0.8, "heave": 0, "drip": 0.0, "big": np.where(z > 0, 0.46, 0.28).astype(np.float32), "step": 0, "fell": 9.0, "drift": 0.0,
            "sway": 0.0, "open": 0.0, "wide": 0.0, "snap": 0.0, "kick": 0.0, "noted": 9.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y = s.ear, q["x"], q["y"]
    beats = f.dt / s.span
    alive = min(1.0, 3.5 * f.energy)
    hold = float(np.clip(s.togo / 8, 0.1, 1)) if s.togo < 8 else 1.0
    free = min(1.0, 1.15 * max(s.storm, 0.9 * s.drive * (s.drops > 0))) * hold
    bound = 1 - free
    if ear.kick:
        q["kick"] = 1.0
    if ear.snap and q["snap"] < 0.3:
        q["snap"] = 1.0
    q["kick"] *= np.exp(-beats / 0.6)
    q["snap"] *= np.exp(-beats / 0.6)

    # --- water, the whole way down the right-hand post ---------------------------
    q["drip"] += beats * (0.35 + 0.35 * s.drive)
    fall = (y * 0.9 + q["drip"] + q["lane"]) % 1.0
    wet = q["post"] & (q["which"] == 1) | (y < -0.8) & (x > 0.35) & (q["z"] > 0)
    rgb += c["water"] * (wet * (fall < 0.36) * (0.25 + 0.5 * (1 - fall / 0.36)) * alive * (0.75 - 0.35 * free) * hold)[:, None]

    # --- moss: the bass creeping in from the corners of the ground and the roof ---
    reach = 0.22 + 0.55 * ear.rumble
    moss = (~q["post"]) & (y < 0) & (q["z"] > 0.1) & (q["away"] < reach)
    rgb += c["moss"] * (moss * (0.28 + 0.40 * ear.rumble) * alive * hold)[:, None]

    # --- the haul -----------------------------------------------------------------
    if ear.beat:
        q["heave"] += 1
        q["load_to"] += -0.34 if q["heave"] % 4 == 0 else 0.20
        if q["load_to"] > 0.75:
            q["load_to"] = -0.8
    q["load"] += (q["load_to"] - q["load"]) * (1 - np.exp(-beats / 0.22))
    if bound > 0.01:
        near = q["side"] < 0.7
        ball = np.hypot(y - q["load"], q["side"]) < 0.55
        mine = (q["which"] == 0) & near
        if s.drive > 0.4:                # with the drums there's a load on the far post too
            mine |= (q["which"] == 3) & near
        load = mine * ball * np.where(q["weave"], 1.0, 0.08)
        rgb += c["iron"] * (load * (0.65 + 0.35 * q["kick"]) * alive * bound)[:, None]
        rope = (q["which"] == 0) & q["post"] & (y > q["load"] + 0.55) & ((y * 6 - q["load"] * 6) % 1.0 < 0.5)
        rgb += c["water"] * (rope * 0.55 * alive * bound * hold)[:, None]
        rgb += c["spark"] * (mine * (np.abs(y - q["load"]) < 0.1) * q["snap"] * s.drive * bound)[:, None]

    # --- the fall -------------------------------------------------------------------
    scene = (s.scene + 2 * (s.drops > 1)) % 4 if s.drops else 0
    q["fell"] += beats
    if s.drop:
        q["step"], q["fell"] = 0, 0.0
    elif ear.kick and q["fell"] > 0.6 or q["fell"] > 2.5 and s.drive > 0.5:
        q["step"], q["fell"] = q["step"] + 1, 0.0
    if free > 0.01:
        ledge = (np.array(FALLS[scene]) + q["step"]) % 4
        start, end = LEDGES[(ledge - 1) % 4], LEDGES[ledge]
        start = np.where(ledge == 0, 1.6, start)
        go = min(1.0, q["fell"] / 0.45) ** 2
        here = (start + (end - start) * go)[q["which"]]
        near = (np.abs(y - here) < q["big"]) & (q["side"] < 0.6)
        rgb += c["iron"] * (near * np.where(q["weave"], 1.0, 0.10) * free * alive)[:, None]
        clang = float(np.exp(-max(0.0, q["fell"] - 0.4) / 0.6)) * (q["fell"] > 0.4)
        rgb += c["spark"] * ((np.abs(y - end[q["which"]]) < 0.20) * q["post"] * clang * free)[:, None]
        # The one that lands bursts along the ground from its corner
        down = (ledge == 3)[q["which"]] & (y < -0.8)
        run = max(0.0, q["fell"] - 0.4) * 1.3
        burst = down & (q["away"] < run) & (q["away"] > run - 0.55)
        rgb += c["spark"] * (burst * free * np.exp(-q["fell"] / 1.8))[:, None]

        # --- and what's left weighs nothing: gold sheets drifting up -------------------
        q["drift"] += beats * (0.11 + 0.05 * ear.voice)
        q["sway"] += beats * 0.13
        thick = 0.17 + 0.16 * q["snap"]
        for k in range(1 + (scene % 2 or s.drops > 1)):
            lean = (0.42 + 0.12 * np.sin(q["sway"])) * (-1 if k else 1)
            tip = 0.35 * np.sin(0.7 * q["sway"] + k)
            up = np.array([-np.sin(lean), np.cos(lean) * np.cos(tip), np.cos(lean) * np.sin(tip)], np.float32)
            gap = np.abs((q["xyz"] @ up - 1.3 * q["drift"] - 1.9 * k + 1.9) % 3.8 - 1.9)
            sheet = (gap < thick) * (0.55 + 0.45 * q["snap"])
            rgb *= (1 - 0.8 * free * (gap < thick))[:, None]
            rgb += c["gold"] * (sheet * free * alive)[:, None]
    if s.since < 1.0:                    # the knife: the rope whips down the front
        rgb += c["gold"] * ((q["z"] > 0.75) & (np.abs(y - 1 + 2 * s.since) < 0.16))[:, None]
    rgb *= s.light

    # --- the climber's arms -----------------------------------------------------------
    q["noted"] += beats
    if h.note and q["noted"] > 0.3:
        q["noted"] = 0.0
        q["wide"] = min(2.3, max(q["wide"], 0.35) + 0.30 + 0.45 * h.pitch)
    q["wide"] *= np.exp(-beats / (3.0 if h.on else 1.5))
    q["open"] += (q["wide"] - q["open"]) * (1 - np.exp(-beats / 0.25))
    arm = (q["arms"] < q["open"]) & (q["arms"] > q["open"] - 0.70)  # hands and forearms, the rest let go
    tip = arm & (q["arms"] > q["open"] - 0.40)
    shine = h.shine * alive * s.hero_light
    rgb *= (1 - 0.8 * min(1.0, shine) * arm)[:, None]
    rgb += c["gold"] * ((arm * 0.35 + tip * 0.65) * shine * hold**0.5)[:, None]

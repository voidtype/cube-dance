"""Pedalling to France a hand's width above the sea. One enormously long glass wing, all hair-thin ribs, spans the front
and barely clears the pewter water, with a small warm rider turning in the middle. He tires and it sinks, green licks
of swell climb the posts after it, and he finds a little more. The drop is the warm air off the beach: the wing leaps to
the roof, turns rose gold rib by rib from the rider out to the tips, and banks from side to side with its tips drooping
down the posts while the thermal streams up past it. Then it swoops to the water and back, meets its own reflection, and
races along the sand. Every sung note runs out along both halves of the wing and off the tips.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chasing a Dream", "artist": "Technimatic", "bpm": 174, "seconds": 296}
SWATCHES = {"glass": "#8fd0e6", "pewter": "#2c4c70", "lick": "#12a878", "rider": "#ff7420", "rose": "#ff4f58",
            "gold": "#ffb04a", "pearl": "#fff0d8"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    depth = np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.35, 0.6)).astype(np.float32)
    post = (np.abs(g.x) > 0.7) & (np.abs(g.z) > 0.7)
    low = np.flatnonzero(g.y < -0.7)
    lane = (g.run * 0.381) % 1.0
    # ribs: slats along the span, rungs where the tips hang down the posts
    rib = np.where(post & (np.abs(g.y) < 0.74), g.y * 5.0, g.x * 8.0) % 1.0
    front = np.flatnonzero(g.z > 0.7)
    ax = np.abs(g.x)
    over = np.where((g.y > 0.7) & (ax < 0.98), ax, 1 + (1 - g.y) * 0.8)[front]
    under = np.where((g.y < -0.7) & (ax < 0.98), ax, 1 + (1 + g.y) * 0.8)[front]
    return {"hero": Hero("voice", 380, 1350), "score": Score(), "at": g, "depth": depth, "post": np.flatnonzero(post),
            "low": low, "lane": lane, "rib": rib, "front": front, "over": over.astype(np.float32),
            "under": under.astype(np.float32), "h": -0.72, "bank": 0.0, "clock": 0.0, "pedal": 0.0, "air": 0.0,
            "flex": 0.0, "crest": [], "notes": [], "sea": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"], st["crest"] = [], []
        st.update(h=-0.72, bank=0.0, flex=0.0, clock=0.0)
    alive = min(1.0, 3 * f.energy)
    fly = s.storm if s.drops or s.opened > 16 else 0.0
    high = fly > 0.45
    fly = fly if high else 0.0
    st["clock"] += beats
    st["sea"] += beats * (0.05 + 0.10 * s.drive)
    st["pedal"] += beats * (0.5 if not high else 0.25)
    st["air"] += beats * (0.32 + 0.25 * ear.rumble)
    scene = s.scene % 4 if high else -1
    if high and s.drops >= 2:
        scene = (scene + 2) % 4   # the second time it starts by meeting its reflection
    if ear.beat and s.drive > 0.4:
        st["flex"] = 1.0
        st["crest"] = st["crest"][-3:] + [0.0]
    st["flex"] *= np.exp(-beats / 0.5)
    st["crest"] = [a + beats * 0.75 for a in st["crest"] if a < 2.6]

    # --- where the wing is ---
    q = st["clock"]
    since = min(s.since, 900.0)
    if not high:
        tired = 0.5 - 0.5 * np.cos(TAU * q / 32)
        goal, bow, bank, thick = -0.80 + 0.26 * tired * (0.4 + 0.6 * h.held) + 0.05 * h.level, 0.42, 0.06 * np.sin(TAU * q / 16), 0.13
    elif scene == 1:
        goal, bow, bank, thick = 0.95 * np.cos(TAU * since / 8), 0.10, 0.25 * np.sin(TAU * since / 16), 0.24
    elif scene == 2:
        goal, bow, bank, thick = 0.90 * np.cos(TAU * since / 16), 0.0, 0.30 * np.sin(TAU * since / 16), 0.20
    else:
        goal, bow, bank, thick = 0.92, -0.55, 0.42 * np.sin(TAU * since / 8), 0.24
    st["h"] += (goal - st["h"]) * (1 - np.exp(-beats / (0.35 if high else 1.2)))
    st["bank"] += (bank - st["bank"]) * (1 - np.exp(-beats / 0.5))
    curve = bow * (1 - 0.35 * st["flex"] * high) * g.x**2 + st["bank"] * g.x
    wing = np.clip((thick + 0.10 * st["flex"] * high - np.abs(g.y - st["h"] - curve)) * 14, 0, 1)
    if not high:
        wing *= g.y > -0.86   # it never touches the water
    if scene == 2:   # and the reflection comes up to meet it
        wing = np.maximum(wing, np.clip((thick + 0.10 * st["flex"] - np.abs(g.y + st["h"] + curve)) * 14, 0, 1))
    if scene in (0, 3):   # hung from the roof, from the rider to the drooping tips
        droop = 0.45 + 0.42 * np.sin(TAU * since / 8) * np.sign(g.x) + 0.18 * st["flex"]
        wing = np.maximum(wing, np.clip((g.y - 1 + droop) * 14, 0, 1) * (np.abs(g.x) > 0.7))
    rib = st["rib"] < (0.58 if high else 0.42)
    film = np.where(rib, 1.0, 0.0) * wing * st["depth"]
    if high:   # glass turns to rose gold from the middle out
        turned = np.clip((since * 0.35 - np.abs(g.x)) * 5, 0, 1)
        warm = c["rose"] + (c["gold"] - c["rose"]) * (0.5 + 0.5 * np.sin(TAU * (np.abs(g.x) * 0.7 - q / 8)))[:, None]
        rgb += (c["glass"] + (warm - c["glass"]) * turned[:, None]) * (film * (0.74 + 0.36 * st["flex"]) * alive)[:, None]
    else:
        rgb += c["glass"] * (film * (0.38 + 0.25 * h.level) * alive)[:, None]

    # --- the warm air: long streaks streaming up the posts ---
    if high:
        i = st["post"]
        lane = st["lane"][i]
        pace = 2.2 if scene == 3 else 1.0
        stream = (g.up[i] * 1.6 - st["air"] * pace + lane) % 1.0
        streak = np.where(stream < 0.30, stream / 0.30, 0.0)
        rgb[i] += c["gold"] * (streak * st["depth"][i] * (1 - wing[i]) * (0.35 + 0.40 * ear.rumble) * fly * alive)[:, None]

    # --- the sea ---
    j = st["low"]
    x, z, y = g.x[j], g.z[j], g.y[j]
    swell = -0.90 + 0.10 * np.sin(TAU * (0.8 * x + 0.3 * z - st["sea"])) + 0.07 * np.sin(TAU * (1.7 * x - 0.5 * z + 1.3 * st["sea"]))
    water = np.clip((swell - y) * 12, 0, 1) * st["depth"][j]
    crest = np.zeros(len(j), np.float32)
    for a in st["crest"]:   # each beat sends a wave out from under the rider
        crest += np.clip(1 - np.abs(np.abs(x) + 0.35 * (1 - z) - a) / 0.16, 0, 1) * np.exp(-a / 1.8)
    if scene == 3:   # sand racing by underneath
        dash = (x * 2.2 + z * 1.1 + st["air"] * 2.4 + st["lane"][j] * 0.5) % 1.0 < 0.42
        rgb[j] += c["gold"] * (dash * st["depth"][j] * 0.6 * alive)[:, None]
    else:
        rgb[j] += c["pewter"] * (water * (0.75 + 0.3 * ear.rumble) * alive)[:, None]
        rgb[j] += (c["rose"] if high else c["lick"]) * (np.minimum(crest, 1) * st["depth"][j] * (0.85 if high else 0.6) * alive)[:, None]
    if not high:   # green licks reaching up the posts for the wing
        i = st["post"]
        reach = 0.10 + 0.13 * np.sin(TAU * (st["sea"] * 2 + 0.31 * g.quarter[i])) + 0.05 * np.sin(TAU * (g.x[i] * 6 + st["sea"] * 3)) + 0.08 * ear.rumble
        lick = np.clip((reach - g.up[i]) * 14, 0, 1) * st["depth"][i]
        rgb[i] += c["lick"] * (lick * 0.45 * alive)[:, None]
        coast = (g.z < -0.7) & (np.abs(g.y + 0.72) < 0.06)
        rgb += c["gold"] * (coast * 0.30 * alive)[:, None]

    rgb *= s.light

    # --- the rider, small and warm, legs going round ---
    k = st["front"]
    x, y = g.x[k], g.y[k]
    where = (y > 0.7) if st["h"] > 0 else (y < -0.7)
    leg = 0.22 * np.cos(TAU * st["pedal"])
    top = y * np.sign(st["h"] or 1) > 0.86
    foot = np.abs(x - np.where(top, leg, -leg)) < 0.07
    heart = np.abs(x) < 0.09 + 0.05 * h.level + 0.04 * st["flex"]
    rider = where * np.maximum(heart * 1.0, foot * 0.8)
    rgb[k] = rgb[k] * (1 - 0.9 * rider[:, None]) + c["rider"] * (rider * max(alive, 0.25) * s.hero_light)[:, None]

    # --- the voice, out along both halves and off the tips ---
    if h.note:
        st["notes"] = st["notes"][-2:] + [0.0]
    st["notes"] = [a + beats * (0.85 if high else 0.5) for a in st["notes"] if a < 2.5]
    path = st["over"] if st["h"] > 0 else st["under"]
    glow = np.zeros(len(k), np.float32)
    for a in st["notes"]:
        glow = np.maximum(glow, (1 - rider) * np.clip(1.5 - np.abs(path - a) / 0.07, 0, 1) * np.clip(1.5 - a / 1.8, 0, 1))
    rgb[k] += c["pearl"] * (glow * (0.65 + 0.35 * h.level) * s.hero_light * alive)[:, None]
    np.clip(rgb, 0, 1, out=rgb)

"""The first permanent wave machine. A brass ring hangs under the roof with sixteen rods on it, and from every
rod falls a long lock of ink-black hair with a plum sheen. In the intro the locks hang straight; each kick heats
one rod to rose and the heat slides down its lock, and lock by lock they take a bend, then a slow S.
Before a drop the hair is pinned up short. The drop lets go of the clips: it falls to the floor in deep glossy
waves, every lock rolling a moment after its neighbour, while the brass ring swings empty above. The voice is the
gloss itself, a hot highlight that runs from root to tip down the two front locks. In the second drop the waves
cross over each other like a plait and the sheen turns from plum to rose.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Her Waves", "artist": "Halogenix", "bpm": 172, "seconds": 343}
SWATCHES = {"ink": "#3a0a5c", "plum": "#8a1fa8", "rose": "#ff3f74", "brass": "#e08a1e", "gloss": "#ffd9e2"}
LOCKS = 16  # numbers 2 and 6 hang on the two front posts, 3 to 5 between them
ORDER = (2, 6, 4, 3, 5, 6, 2, 4)


def setup(cube):
    at = Place(cube)
    for k in ("x", "y", "z", "up"):
        setattr(at, k, getattr(at, k).astype(np.float32))
    turn = at.around * LOCKS
    lock = np.round(turn).astype(int) % LOCKS
    down = (1 - at.up).astype(np.float32)
    return {
        "hero": Hero("voice", 280, 900), "score": Score(), "at": at, "turn": turn.astype(np.float32),
        "lock": lock, "lag": (0.17 * lock).astype(np.float32), "odd": (0.5 * (lock % 2)).astype(np.float32),
        "still": np.abs(turn - np.round(turn)).astype(np.float32), "down": down, "loose": np.power(down, 0.6),
        "front": np.clip(0.6 + 0.8 * at.z, 0, 1).astype(np.float32), "ago": 9.0,
        "face": (at.z > 0.6) & at.post,
        "heat": np.full(LOCKS, 99.0, np.float32), "turned": 0, "roll": 0.0, "swing": 0.0, "wide": 0.0, "fall": 1.0,
        "curl": 0.0, "flick": 0.0, "rod": np.zeros(LOCKS, np.float32), "shine": [], "press": 0.0, "plait": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["shine"].clear()
        st["heat"][:] = 99.0
        st["fall"] = 1.0
    alive = float(min(1.0, 3 * f.energy))
    down, storm, drive, light, hero_light = st["down"], *(float(v) for v in (s.storm, s.drive, s.light, s.hero_light))
    shine, voice, rumble = float(h.shine), float(h.level), float(ear.rumble)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - math.exp(-beats / length))

    # --- the machine -----------------------------------------------------------
    st["heat"] += beats
    st["rod"] *= math.exp(-beats / 1.6)
    st["flick"] *= math.exp(-beats / 0.45)
    st["press"] *= math.exp(-beats / 0.5)
    if ear.beat and drive > 0.35:
        st["press"] = 1.0
        k = ORDER[st["turned"] % len(ORDER)]
        st["turned"] += 1
        for one in (k, (k + 8) % LOCKS, (k * 3 + st["turned"]) % LOCKS):
            st["heat"][one], st["rod"][one] = 0.0, 1.0
    if ear.snap and drive > 0.35:
        st["flick"] = 1.0
    # The locks take their bend slowly through the intro, and have it for good after a drop
    learnt = 1.0 if s.drops else min(1.0, s.opened / 110)
    ease("curl", 0.12 + 0.36 * learnt + 0.28 * storm, 2.0)
    ease("wide", 0.55 * storm + 0.45 * drive, 1.5)
    ease("plait", float(storm > 0.5 and (s.scene % 2 == 1) != (s.drops >= 2)), 1.5)
    st["roll"] += beats * (0.10 + 0.14 * drive + 0.26 * storm)
    st["swing"] += beats * (0.05 + 0.075 * storm)
    # Pinned up before a drop, let go on it
    if s.since < 3:
        st["fall"] = min(1.15, 0.3 + s.since * 0.75)
    elif s.togo < 12:
        ease("fall", 0.22 + 0.05 * s.togo, 0.8)
    else:
        ease("fall", 1.15, 2.5)

    # --- the hair ----------------------------------------------------------------
    turns = 0.55 + 0.75 * learnt
    phase = TAU * (turns * down - st["roll"] + st["lag"] + st["plait"] * st["odd"])
    bend = np.sin(phase) * st["loose"] * (st["curl"] + 0.18 * rumble * drive)
    v = st["turn"] + bend
    off = np.abs(v - np.round(v))
    hair = np.clip((0.15 + 0.05 * st["wide"] - off) * 11, 0, 1)
    hair *= np.clip((st["fall"] - down) * 14, 0, 1) * (down > 0.12)
    sheen = np.clip(np.cos(phase + 0.9), 0, 1)
    gloss = np.square(np.square(sheen))
    level = alive * (0.30 + 0.32 * drive + 0.50 * storm)
    level = level * (st["front"] * (1 - 0.45 * storm) + 0.45 * storm)
    rich = min(1.0, 0.75 * (s.drops >= 2) * storm + 0.25 * storm)
    body = c["ink"] * (1 - 0.5 * rich) + c["plum"] * (0.35 + 0.5 * rich)
    rgb += body * (hair * level * (0.55 + 0.45 * sheen))[:, None]
    warm = c["plum"] * (1 - rich) + c["rose"] * rich
    rgb += (warm * 0.6 + c["rose"] * 0.4) * (hair * gloss * level * (0.45 + 0.55 * drive + 0.35 * st["press"] * drive))[:, None]
    # The heat of a rod slides down its own lock
    age = st["heat"][st["lock"]]
    slug = np.clip(1.3 - np.abs(down - 0.1 - 0.42 * age) / 0.13, 0, 1) * np.exp(-0.32 * age)
    near = np.clip((0.42 - off) * 9, 0, 1)
    rgb += c["rose"] * (slug * near * alive * (0.35 + 0.65 * st["front"]) * (0.45 + 0.75 * drive))[:, None]
    # The snare flicks every tip out along the floor
    if st["flick"] > 0.02:
        tips = np.clip((0.16 + 0.12 * st["flick"] - g.up) * 14, 0, 1)
        cut = np.clip((0.34 + 0.16 * st["flick"] - off) * 9, 0, 1)
        rgb += (c["rose"] * 0.6 + c["brass"] * 0.55) * (tips * cut * st["flick"] * alive * (0.5 + 0.6 * storm))[:, None]

    # --- the brass ring ------------------------------------------------------------
    way = TAU * st["swing"]
    tilt = 0.015 + 0.11 * storm
    plane = g.up - (0.945 - tilt) - tilt * (g.x * math.cos(way) + g.z * math.sin(way))
    ring = np.clip((0.045 + 0.02 * storm - np.abs(plane)) * 40, 0, 1)
    st_rod = st["rod"][st["lock"]]
    still = st["still"]
    rod = np.clip((0.2 - still) * 14, 0, 1)
    rgb += c["brass"] * (ring * alive * (0.10 + 0.14 * drive + 0.30 * st["press"] * drive + 0.35 * rod * (1 - storm)))[:, None]
    rgb += c["rose"] * (ring * rod * st_rod * alive * 0.9)[:, None]

    rgb *= light * (1 - 0.35 * shine)
    # --- her voice: the gloss, running from root to tip ------------------------------
    st["ago"] += beats
    if h.note and st["ago"] > 1.4:
        st["ago"] = 0.0
        st["shine"] = st["shine"][-2:] + [[0.0, h.pitch]]
    band = np.zeros_like(down)
    for one in st["shine"]:
        one[0] += beats
        if one[0] < 4:
            band = np.maximum(band, np.clip(1.4 - np.abs(down - 0.06 - 0.36 * one[0]) / 0.075, 0, 1) * math.exp(-0.3 * one[0]))
    st["shine"] = [one for one in st["shine"] if one[0] < 4]
    where = st["face"] + 0.75 * hair * (g.z > 0) * ~st["face"]
    rgb += c["gloss"] * (where * band * alive * hero_light * (0.75 + 0.4 * voice))[:, None]
    # and while she holds a note the front posts keep a line of light along the bend
    line = np.clip(1.2 - np.abs(np.sin(phase * 0.5)) / 0.22, 0, 1) * st["face"]
    rgb += c["rose"] * (line * shine * alive * hero_light * 0.4)[:, None]

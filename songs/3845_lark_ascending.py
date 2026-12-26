"""A lark over a hayfield. One fawn dot leaves the floor and climbs from post to post in a tight spiral, a
hop for each note, and leaves a turn of silver thread at every place it has been. The pale stubble on the
floor thins and dims below it. At the very top it only hangs there, trembling.
At the drop the thread turns out to be tied to the field. It snaps straight, and the one small dot hauls
the whole straw floor off the ground, tilting like a tray, stalks hanging, spilling seed at every thump
on to bare dark earth. Later the tray wheels, the lark dives round it, and the field ends up on the roof.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lark Ascending", "artist": "Geode", "bpm": 140, "seconds": 307}
SWATCHES = {"fawn": "#ffa662", "silver": "#c4dcf4", "straw": "#f2d26a", "seed": "#fff2b8", "stubble": "#b08a34"}
KNOBS = {"lark": Knob(1.0, 0.3, 1.4), "sway": Knob(1.0, 0.0, 1.8)}
POSTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))  # x and z, going round, the near one first
STEP = 0.030  # how much higher each hop is, as a share of the cube


def _add(rgb, colour, light):
    """Add a colour only where there's light, which is most often not many places."""
    lit = np.flatnonzero(light)
    rgb[lit] += np.multiply.outer(np.asarray(light)[lit].astype(np.float32), np.asarray(colour, np.float32))


def setup(cube):
    p, g = cube.xyz, Place(cube)
    corner = np.array([[1.3 * x, 1.3 * z] for x, z in POSTS], np.float32)
    flat = np.abs(p[:, 0:1] - corner[:, 0]) + np.abs(p[:, 2:3] - corner[:, 1])
    post = np.linalg.norm(p[:, None, [0, 2]] - corner[None], axis=2)
    which = post.argmin(axis=1)
    upright = post.min(axis=1) < 0.46
    # Straw: short stalks side by side along the rails, each its own length and age
    along = np.where(np.abs(p[:, 0]) < np.abs(p[:, 2]), p[:, 0], p[:, 2])
    cell = np.floor((along + 1.4) / 0.065).astype(int) + 50 * g.edge
    pick = cube.rng.random(1000)
    stalk = np.where(upright, g.lane, pick[cell]).astype(np.float32)
    down = (1 - g.up) * 2.6
    cord = g.lane < 0.42  # the strips that carry thread: some along the rails, and a few up every post
    seen = [0, 0, 0, 0]
    for run in cube.runs:
        if np.ptp(p[run, 1]) > 0.5:
            q = which[run.start]
            cord[run] = seen[q] % 3 == 0
            seen[q] += 1
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "at": g, "which": which, "cord": cord, "upright": upright, "stalk": stalk,
            "line": [(flat[:, i] + down).astype(np.float32) for i in range(4)],  # metres along the frame from a top corner
            "thread": np.zeros(cube.n, np.float32), "post": 0, "high": 0.02, "hop": 0.0, "flutter": 0.0,
            "lifted": False, "since": 999.0, "lifts": 0, "began": 0, "fast": 0.0, "slow": 0.0, "most": 0.0, "age": 0.0, "low": 0.0,
            "tray": 0.0, "speed": 0.0, "sway": 0.0, "plucks": [], "seeds": [], "ground": 0.0, "dip": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(lifted=False, since=999.0, lifts=0, high=0.02, tray=0.0, speed=0.0, age=0.0, fast=0.0, slow=0.0, most=0.0)
        st["thread"][:] = 0
        st["plucks"].clear(), st["seeds"].clear()

    # --- the lift: a drop, or the weight of the song arriving all at once ----------------------
    loud = float(np.sqrt(np.mean(np.square(f.audio.wave)))) if f.audio.wave is not None and len(f.audio.wave) else f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.15))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 6.0))
    st["age"] += beats
    st["since"] += beats
    st["most"] = max(st["fast"], st["most"] * np.exp(-dt / 300))
    arrived = (ear.beat and st["age"] > 24 and st["since"] > 16 and st["fast"] > 1.55 * st["slow"]
               and st["fast"] > 0.8 * st["most"] and st["fast"] > 0.03)
    lift = s.drop or arrived
    snap = s.drop or lift and not st["lifted"]
    if lift:
        st.update(lifted=True, since=0.0, began=ear.beats, speed=0.0 if snap else 0.35, low=0.0, post=0, hop=0.0)
        st["lifts"] += 1
    st["low"] = st["low"] + beats if ear.drive < 0.4 else 0.0
    if st["lifted"] and st["low"] > 8 and st["since"] > 20:  # let down again, and the bird starts over
        st.update(lifted=False, high=0.02)
        st["thread"][:] = 0
    lifted = st["lifted"]
    scene = ((0, 1, 2, 3) if st["lifts"] % 2 else (1, 3, 2, 0))[(ear.beats - st["began"]) // 32 % 4] if lifted else -1
    st["hop"] += beats
    st["flutter"] += beats
    st["sway"] += beats / (8 if scene != 1 else 6) * k["sway"]

    # --- where the lark is -----------------------------------------------------------------------
    hop = h.note and st["hop"] > 0.9 or st["hop"] > 2.0 and alive > 0.4
    if not lifted:
        if hop and st["high"] < 0.95:
            line = (st["which"] == st["post"]) & st["upright"] & (np.abs(g.up - st["high"]) < 0.0095)
            st["thread"][line] = 1.0
            st["post"], st["hop"] = (st["post"] + 1) % 4, 0.0
            st["high"] = min(0.97, st["high"] + STEP)
        elif st["high"] >= 0.95 and st["post"]:
            st["post"], st["high"] = (st["post"] + 1) % 4, 0.97
        high = st["high"]
    elif scene == 2:  # it dives and climbs round the tray
        if hop:
            st["post"], st["hop"] = (st["post"] + 1) % 4, 0.0
        high = 0.52 + 0.42 * np.cos(st["flutter"] * np.pi / 8)
    else:
        if h.note and st["hop"] > 3.5:
            st["post"], st["hop"] = (st["post"] + 1) % 4, 0.0
        high = 0.97
    waver = 0.012 * np.sin(5.0 * st["flutter"]) + 0.010 * np.sin(8.3 * st["flutter"])
    if h.note:
        st["plucks"] = st["plucks"][-3:] + [[0.0, st["post"]]]

    # --- the field ---------------------------------------------------------------------------------
    st["dip"] = 1.0 if ear.kick else st["dip"] * np.exp(-beats / 0.35)
    goal = 0.0 if not lifted else 0.94 if scene == 3 else 0.40 if st["lifts"] == 1 else 0.52
    st["speed"] += (goal - st["tray"]) * beats * 1.1 - st["speed"] * min(1.0, beats * 0.85)
    st["tray"] = float(np.clip(st["tray"] + st["speed"] * min(beats, 0.3), 0.0, 0.97))
    if snap:
        st["tray"] = 0.10  # off the ground on the beat itself
    climb = st["high"] if not lifted else 0.0
    if not lifted and st["tray"] < 0.03:
        # stubble: thins and dims as the bird goes up
        stand = (st["stalk"] > 0.30 + 0.55 * climb) * np.where(st["upright"], g.up < (0.05 + 0.20 * st["stalk"]) * (1 - 0.8 * climb), g.up < 0.16)
        _add(rgb, (c["straw"] * (1 - climb) + c["stubble"] * climb), (stand * (0.62 - 0.42 * climb + 0.15 * ear.rumble) * alive))
        # the thread, a turn for every hop, with the newest note running down it
        glow = np.full(g.n, 0.45)
        for pluck in st["plucks"]:
            glow = np.maximum(glow, 1.1 * (np.abs(g.up - high + 0.45 * pluck[0]) < 0.07))
        _add(rgb, c["silver"], (st["thread"] * glow * alive))
    else:
        a = 2 * np.pi * st["sway"]
        lean = (0.10 if scene in (0, 2) else 0.21 if scene == 1 else 0.03) * k["sway"] * min(1.0, st["tray"] * 4)
        slope = lean * (np.cos(a) * g.x + (np.sin(a) if scene == 1 else 0.45 * np.sin(a)) * g.z)
        above = g.up - (st["tray"] + slope - 0.030 * st["dip"] * (scene != 3))
        # taut thread: one straight line up each post from the tray and round the top to the bird
        bird = st["line"][st["post"]]
        cord = st["cord"] * (above > 0.05)
        ring = np.full_like(bird, 0.36)
        for pluck in st["plucks"]:
            ring = np.maximum(ring, 1.0 * (np.abs(bird - 5.0 * pluck[0]) < 0.28))
        if scene == 2:  # slack behind a diving bird: only the strand it is on
            cord = cord * (st["which"] == st["post"]) * (g.up < high + 0.02)
        _add(rgb, c["silver"], (cord * ring * alive))
        # the tray, and the stalks hanging from it
        tray = np.abs(above) < 0.055
        hang = (above <= -0.055) * (above > -0.06 - 0.24 * st["stalk"]) * (st["stalk"] > 0.35)
        _add(rgb, c["straw"], (tray * (0.75 + 0.25 * st["dip"]) * alive))
        _add(rgb, c["stubble"], (hang * 0.75 * alive))
        # seed: a handful at each thump, falling faster and faster to the floor
        if ear.kick and lifted and st["since"] > 0.5:
            st["seeds"] = st["seeds"][-3:] + [[0.0, float(f.cube.rng.random())]]
        for seed in st["seeds"]:
            fell = 0.10 * seed[0] + 0.16 * seed[0] ** 2
            some = (g.grain + seed[1]) % 1.0 < 0.22
            _add(rgb, c["seed"], ((np.abs(above + 0.06 + fell) < 0.045) * some * 1.0 * alive))
            if fell > st["tray"]:
                st["ground"], seed[0] = 1.0, 99.0
        st["ground"] *= np.exp(-beats / 0.7)
        _add(rgb, c["seed"], ((g.up < 0.14) * (st["stalk"] > 0.88) * st["ground"] * 0.8 * alive))
    for pluck in st["plucks"]:
        pluck[0] += beats
    for seed in st["seeds"]:
        seed[0] += beats
    st["plucks"] = [p for p in st["plucks"] if p[0] < 2.5]
    st["seeds"] = [p for p in st["seeds"] if p[0] < 6]
    rgb *= s.light

    # --- the lark, last: one hard dot, with its wings out on each note ----------------------------------
    x, z = POSTS[st["post"]]
    wing = 0.13 + 0.10 * h.level + (0.12 * np.exp(-st["since"]) if lifted else 0.0)
    gap = np.sqrt(np.square(f.cube.xyz - np.array([1.3 * x, 2.6 * (high + waver) - 1.3, 1.3 * z], np.float32)) @ np.array([0.35, 1.0, 0.35], np.float32))
    dot = np.clip((wing - gap) * 25, 0, 1) * k["lark"] * alive * s.hero_light
    rgb *= (1 - np.clip((wing + 0.09 - gap) * 25, 0, 1))[:, None]
    rgb += (c["fawn"] * (0.85 + 0.35 * h.level))[None] * dot[:, None]

"""The minute between rounds. The cube is a boxing ring. A slumped slate-blue figure sits in the front corner,
breathing, sitting taller as the song goes on, while a quick amber dot works round it, a cold steel bar presses
on a swelling red spot across the ring and water beads run down the post. The drop is the bell: a gold shell
opens from the top and the figure crosses the front in huge strides, throwing a pale fist along the rail on
each kick while the ropes jump on each snare. The growl of the bass is how wide it squares its shoulders.
Every eight bars the fight changes: strides, then haymakers from the middle, then pinned and bouncing off the
ropes. After the second bell the amber one has grown to full size and fights back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Good to Me", "artist": "Alix Perez;Monty", "bpm": 174.0, "seconds": 294}
SWATCHES = {"slate": "#1f55ff", "amber": "#ff8a00", "swell": "#ff0d1e", "steel": "#cfe6ff", "aqua": "#00d9c0"}
PAINTS = tuple(SWATCHES)


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = np.clip((z - 0.6) * 8, 0, 1)
    ropes = np.zeros(cube.n, np.float32)
    for high in (-0.45, 0.05, 0.55):
        ropes = np.maximum(ropes, np.clip(1.6 - np.abs(y - high) * 16, 0, 1))
    ropes *= np.abs(y) < 0.8
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "front": front,
            "ropes": ropes, "level": (np.abs(y) > 0.8).astype(np.float32), "lane": at.lane.astype(np.float32),
            "swing": np.arctan2(y, x) / (2 * np.pi), "side": 1.0, "from": 1.0, "step": 9.0, "beat": 0,
            "fists": [], "snap": 9.0, "way": 1.0, "dot": 0.0, "breath": 0.0, "run": 0.0, "tall": 0.0,
            "wide": 0.4, "sweep": 0.0, "bell": 9.0, "bruise": 0.4, "press": 0.0}


def ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, front = m["x"], m["y"], m["z"], m["front"]
    if f.discontinuity:
        m["fists"] = []
        m.update(step=9.0, snap=9.0, bell=9.0)
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(max(s.storm, 1.3 * s.drive - 0.2), 0, 1))
    fight = s.storm > 0.4
    scene = s.scene % 3 if fight else 0
    narrow = 0.35 + 0.65 * np.clip(s.togo / 12, 0, 1)
    paint = {name: np.zeros(len(x), np.float32) for name in PAINTS}

    def add(name, amount, much=1.0):
        paint[name] += amount * np.float32(much)

    if s.drop:
        m["bell"] = 0.0
    m["bell"] += beats
    m["step"] += beats
    m["snap"] += beats
    m["breath"] += beats / 8
    m["run"] += beats * (0.3 + 0.5 * busy)
    m["sweep"] += beats / 4
    if ear.beat:
        m["beat"] += 1
        if busy > 0.35 and m["beat"] % (2 if fight and scene != 2 else 4) == 0:
            m["from"], m["side"], m["step"] = m["side"], -m["side"], 0.0
    if ear.kick and busy > 0.3:
        m["fists"] = m["fists"][-1:] + [0.0]
    if ear.snap:
        m["snap"], m["way"] = 0.0, -m["way"]
        m["press"] = 1.0
    m["press"] *= np.exp(-beats / 1.5)
    smooth = 1 - np.exp(-beats / 0.12)
    m["wide"] += (0.30 + 0.32 * h.level - m["wide"]) * smooth
    stand = 1.0 if fight else 0.15 + 0.85 * min(1.0, s.opened / 128)
    m["tall"] += (stand - m["tall"]) * (1 - np.exp(-beats / 0.5))

    # --- where the figure is: a corner of the ring, or the middle of the front
    cross = ease(m["step"] / 0.9)
    here = m["from"] + (m["side"] - m["from"]) * cross
    if scene == 1:
        here = 0.25 * here
    elif scene == 2:  # bounced off the ropes, one side then the other
        here = here * (0.72 + 0.28 * abs(np.cos(np.pi * min(m["step"], 4) / 2)))
    air = 4 * cross * (1 - cross)
    calm = 1 - busy
    chest = 0.5 + 0.5 * np.sin(2 * np.pi * m["breath"])
    top = -1.1 + 2.3 * m["tall"] + 0.22 * chest * calm
    wide = m["wide"] * (1 + 0.35 * air) + 0.12 * (m["bell"] < 6) + (0.10 * chest - 0.02) * calm

    # Canvas: the floor of the ring, breathing with the low end
    boards = (np.abs((x * 3 + 0.5) % 1 - 0.5) < 0.30) * (y < -0.8)
    add("slate", boards * (0.4 + 0.6 * front), busy * (0.10 + 0.32 * ear.rumble) * narrow)

    # The figure: a solid block of blue with a lit outline where it meets the frame
    off = np.maximum(np.abs(x - here) - wide, 0.55 * (np.abs(z - 1) - 0.62))
    body = np.clip(-off * 14, 0, 1) * np.clip((top - y) * 12, 0, 1)
    rim = np.clip(1.3 - np.abs(off + 0.05) * 16, 0, 1) * (y < top)
    power = alive * narrow * (0.40 + 0.25 * chest * calm + 0.55 * busy * (0.45 + 0.55 * h.level))
    figure = (body * (0.25 + 0.75 * front), power)
    add("steel", rim * front, busy * (0.25 + 0.55 * ear.thump))

    # Second bell: the amber one has got up and mirrors every step
    rival = fight and s.drops % 2 == 0 and s.drops > 0
    if rival:
        off2 = np.maximum(np.abs(x + here) - 0.75 * wide - 0.05, 0.55 * (np.abs(z - 1) - 0.62))
        add("amber", np.clip(-off2 * 14, 0, 1) * (0.2 + 0.8 * front), 0.35 + 0.6 * ear.crack)

    # Ropes: they jump on the snare, a wave running out from the figure
    if m["snap"] < 2.5:
        gone = np.exp(-m["snap"] / 0.7)
        reach = np.abs(x - here) + 0.6 * (1 - z)
        wave = np.clip(1.2 - np.abs(reach - 3.2 * m["snap"]) * 2.6, 0, 1)
        add("steel", (m["ropes"] + 0.8 * m["level"]) * wave * (0.3 + 0.7 * front), gone * (0.35 + 0.95 * busy) * alive)
    add("steel", m["ropes"], (0.13 + 0.14 * ear.air) * alive * narrow)

    # Haymakers: from the middle, two arms swing right round the front
    if scene == 1:
        turn = (m["swing"] * 2 - 2 * m["sweep"] * m["side"]) % 1.0
        arm = np.clip((0.36 - turn) * 12, 0, 1) * np.clip(turn * 30, 0, 1)
        add("slate", arm * front, 0.65 + 0.4 * h.level)
        add("steel", np.clip(1 - np.abs(turn - 0.03) * 16, 0, 1) * front, 1.0)

    # The red spot swells across the ring until the cold bar presses it down
    m["bruise"] += ((0.25 + 0.35 * ear.rumble + 0.25 * calm) * (1 - 0.6 * m["press"]) - m["bruise"]) * (1 - np.exp(-beats / 0.4))
    there = -m["side"] if busy > 0.35 else -1.0
    spot = np.hypot(x - there, y - 0.15)
    add("swell", np.clip((m["bruise"] - spot) * 12, 0, 1) * front, alive * narrow * (0.55 + 0.45 * ear.rumble))
    bar = (np.abs(y - 0.15 - 0.5 * (1 - m["press"])) < 0.07) * (np.abs(x - there) < 0.4)
    add("steel", bar * front, alive * narrow * calm * (0.35 + 0.65 * m["press"]))

    # Water running down the posts
    bead = (0.7 * y + m["run"] * 0.7 + m["lane"]) % 0.5
    add("aqua", (bead < 0.10) * (np.abs(y) < 0.8) * (0.35 + 0.65 * front) * (m["lane"] < 0.55),
        alive * narrow * (0.65 - 0.15 * busy))

    # The amber dot, bouncing: small hops round the figure, long ones when the fight is on
    if not rival:
        m["dot"] += beats * (0.20 + 0.18 * busy) * m["way"]
        px = float(np.sin(np.pi * m["dot"]))
        hop = abs(np.sin(np.pi * (m["beat"] + min(1.0, m["step"] % 1))))
        py = -0.9 + 1.85 * hop if px * px > 0.6 else -0.9
        near = np.sqrt(np.square(x - np.clip(1.3 * px, -1, 1)) + np.square(y - py))
        add("amber", np.clip((0.34 + 0.10 * ear.thump - near) * 12, 0, 1) * front, 1.1 * alive * narrow)

    # The bell
    if m["bell"] < 3:
        far = np.sqrt(np.square(x) + np.square(y - 1) + np.square(z - 1))
        ring = np.clip(1.8 - np.abs(far - 1.5 * m["bell"]) * 5, 0, 1)
        add("amber", ring, 1.2 * np.exp(-m["bell"] / 1.8))
        add("steel", ring * front, 0.7 * np.exp(-m["bell"] / 1.0))

    layers = np.stack([paint[k] for k in PAINTS], 1) @ np.stack([c[k] for k in PAINTS])
    layers *= (1 - 0.75 * np.clip(body * front, 0, 1) * (0.4 + 0.6 * busy))[:, None]
    rgb += layers
    rgb *= s.light

    # The hero last: the figure, then its fists along the rails
    light = s.hero_light if s.togo < 90 else 1.0
    rgb += c["slate"] * (figure[0] * figure[1] * light * 1.5)[:, None]
    for i, age in enumerate(m["fists"]):
        m["fists"][i] = age = age + beats
        out = np.sin(np.pi * min(1.0, age / 0.85))
        way = -1.0 if here > 0 else 1.0
        tip = here + way * (wide + 1.5 * out)
        lo, hi = min(here, tip), max(here, tip)
        high = 1 if (m["beat"] // 2 + i) % 2 else -1
        rail = (y * high > 0.7) * front
        arm = np.clip((x - lo) * 14, 0, 1) * np.clip((hi - x) * 14, 0, 1) * rail
        glove = np.clip((0.30 - np.abs(x - tip)) * 10, 0, 1) * rail
        fade = np.exp(-max(0.0, age - 0.6) / 0.15) * busy * light
        rgb += c["slate"] * (arm * fade * 0.8)[:, None] + c["steel"] * (glove * fade * 1.2)[:, None]
    m["fists"] = [a for a in m["fists"] if a < 1.1]

"""A zoot suiter you never see, only his watch chain. It hangs in a long loop of brass links down one front post, along
the floor and up the other, and swings as he strolls: one end climbs while the other dips. Two-tone shoes, cream and
oxblood, tick left and right in the front corners. The suit is plum chalk stripes that breathe with the bass, and the
padded shoulders shrug along the top on the snare.

At the drop he twirls it, and the loop stands out as a humming gold wheel, with the end of the chain sweeping round it. Eight bars on he slings it
as a hoop that rides up and down the whole cube, then he crosses two chains that meet at the top and the floor. Before
every change it stops dead, wound once, twice, three times round one post like a finger, with only the shoes still
ticking. From the second drop he turns it the other way, with a second chain chasing the first.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Ghetto Strut", "artist": "Hans Glader", "bpm": 132.0, "seconds": 329}
SWATCHES = {"brass": "#ffae22", "shade": "#9a4a06", "glint": "#fff2c8", "cream": "#ffe6c0",
            "oxblood": "#a8101c", "plum": "#7a1c8c"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 0.85
    floor = y < -0.93
    side = np.where(x > 0, 1, -1)
    loop = np.where(floor & (np.abs(x) < 1.0), x, side * (1.0 + np.maximum(0, y + 1.33)))  # metres along the chain
    toe = np.hypot(np.abs(x) - 1.35, np.where(front, z - 1.35, 9))
    stripe = ((np.abs(cube.xyz) > 1.24).sum(axis=1) >= 2) & ~at.corner
    return {"hero": Hero("bass", 45, 250), "score": Score(), "x": x, "y": y, "z": z, "side": side, "front": front,
            "loop": loop.astype(np.float32), "hangs": np.flatnonzero((front | (z < -0.85)) & ((np.abs(x) > 0.9) | floor)),
            "round": np.arctan2(y, x).astype(np.float32), "flat": np.arctan2(z, x).astype(np.float32),
            "stripe": stripe & at.post, "far": np.where(front, 1.0, 0.55).astype(np.float32),
            "shoe": front & floor & (toe < 0.62), "cap": np.abs(x) > 1.15,
            "shoulder": np.flatnonzero((y > 0.93) & (z > 0.85)), "finger": np.flatnonzero((x > 0.85) & front),
            "wrap": (np.arctan2(z - 1.15, x - 1.15) / TAU).astype(np.float32),
            "swing": 0.0, "angle": 0.0, "twirl": 0.0, "shrug": 0.0, "step": np.zeros(2), "wind": 0.0, "hang": 0.0,
            "stop": 0.0, "foot": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, far = st["hero"], st["x"], st["y"], st["far"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(swing=0.0, twirl=0.0, stop=0.0, wind=0.0, hang=0.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the walk ---
    if ear.beat:
        st["foot"] = ear.beats % 2
        st["step"][st["foot"]] = 1.0
    st["step"] *= np.exp(-beats / 0.55)
    st["shrug"] = 1.0 if ear.snap else st["shrug"] * np.exp(-beats / 0.45)
    level, hit = h.level, st["step"].max()
    hold = float(np.clip(s.togo / 8, 0, 1))  # he gathers the chain in before a drop
    walking = 0.25 + 0.75 * s.drive
    st["swing"] += beats * walking
    ease("hang", hold * (0.45 + 0.55 * s.drive), 0.6)

    # --- twirling, and when it stops dead ---
    storming = s.drops > 0 and (s.storm > 0.7 or s.since < 16)
    count = (ear.beats - s._began) % 32
    stopped = storming and count >= 28 and s.since > 20
    if s.drop:
        st["twirl"] = 1.0
    ease("twirl", float(storming and not stopped), 0.1 if storming else 1.0)
    ease("stop", float(stopped), 0.08)
    ease("wind", (count - 27.0) if stopped else 0.0, 0.14 if stopped else 0.05)
    twirl, stop = st["twirl"], st["stop"]
    way = -1 if s.drops >= 2 else 1
    st["angle"] = (st["angle"] + beats * TAU / 2 * (1 - stop)) % (TAU * 4)

    # --- the suit: chalk stripes, wide at the shoulder and nipped at the ankle ---
    cut = np.clip((y + 1.1 - 0.9 * (1 - level)) * 5, 0, 1)
    cloth = st["stripe"] * cut * (0.16 + 0.42 * level * walking) * (1 - 0.35 * twirl)
    rgb += c["plum"] * (cloth * far * alive * (0.15 + 0.85 * hold))[:, None]
    if st["shrug"] > 0.02:  # padded shoulders, out from the middle on the snare
        k = st["shoulder"]
        pad = np.abs(x[k]) > 1.25 - 0.95 * st["shrug"]
        rgb[k] += c["plum"] * (pad * st["shrug"] * walking * alive * hold)[:, None]
        rgb[k] += c["cream"] * ((pad & (np.abs(x[k]) < 1.40 - 0.95 * st["shrug"])) * st["shrug"] * alive * hold)[:, None]

    # --- the chain, slung and swinging ---
    slung = (1 - twirl) * (1 - stop)
    if slung > 0.02:
        k = st["hangs"]
        sway = np.sin(st["swing"] * TAU / 4)
        lean = np.where(st["front"][k], sway, -sway) * st["side"][k]  # the back of the loop goes the other way
        top = -1.0 + st["hang"] * (0.95 + 0.80 * lean * walking)
        links = np.cos((st["loop"][k] - 0.55 * sway) * TAU / 0.36)
        on = (y[k] < top) * far[k]
        tone = np.clip(links * 5 + 1.5, 0, 1)
        rgb[k] += (c["brass"] * (on * tone * (0.62 + 0.38 * hit))[:, None]
                   + c["shade"] * (on * (1 - tone) * 0.35)[:, None]) * (slung * alive)
        tip = np.clip(1.5 - np.abs(y[k] - top) / 0.07, 0, 1) * far[k] * (np.abs(x[k]) > 0.9)
        rgb[k] += c["glint"] * (tip * slung * alive * st["hang"])[:, None]

    # --- the chain, twirled ---
    if twirl > 0.02:
        act = s.scene % 3
        wide = 1.75 + 0.95 * level + 0.8 * np.exp(-s.since / 6)
        lag = 0.45 * (1.3 - st["z"])  # the far side follows behind
        if act == 1:  # a hoop that rides up and down
            high = 1.12 * np.cos(st["angle"] / 4)
            tilt = 0.30 * np.cos(st["flat"] - way * st["angle"])
            gap = np.abs(y - high - tilt)
            ring = np.clip((0.20 + 0.10 * level - gap) * 14, 0, 1)
            behind = (way * st["angle"] - st["flat"]) % TAU
            shine = ring * (0.50 + 0.50 * np.exp(-behind / 1.4))
            edge = np.clip(1.5 - gap / 0.05, 0, 1) * 0.8
            # its shadow chain still sweeps the front
            behind = (way * st["angle"] - st["round"]) % TAU
            shine = np.maximum(shine, st["front"] * (behind < 0.9) * 0.75)
        else:
            behind = (way * st["angle"] - st["round"] - lag) % TAU
            shine = (behind < wide) * (1 - 0.40 * behind / wide)
            edge = behind < 0.16
            if act == 2 or s.drops >= 2:
                turn = -way if act == 2 else way
                other = (turn * (st["angle"] + (np.pi if act != 2 else 0.0)) - turn * st["round"] - lag) % TAU
                shine = np.maximum(shine, (other < 0.7 * wide) * (1 - 0.40 * other / wide))
                edge = edge | (other < 0.16)
        links = np.cos(st["round"] * 17 - 3 * way * st["angle"])
        tone = np.clip(links * 4 + 2.2, 0.25, 1)
        hum = st["front"] * (links > -0.1) * (0.24 + 0.22 * hit)  # going so fast it stands out as a whole wheel
        shine = np.maximum(shine, hum)
        k = np.flatnonzero((shine > 0.02) | (edge > 0.02))
        rgb[k] *= 1 - 0.8 * twirl
        gold = shine[k] * tone[k]
        rgb[k] += (c["brass"] * (gold * (0.85 + 0.15 * hit))[:, None]
                   + c["glint"] * (edge[k] * 0.7)[:, None]) * (far[k] * twirl * alive)[:, None]

    # --- stopped: wound round one finger, a turn a beat ---
    if stop > 0.02:
        k = st["finger"]
        lap = (0.95 - y[k]) / 0.62 + st["wrap"][k]
        coil = (lap % 1.0 < 0.46) & (lap < st["wind"]) & (lap > -0.6)
        rgb[k] *= 1 - 0.8 * stop
        rgb[k] += (c["brass"] * 0.9 + c["glint"] * 0.35 * hit) * (coil * stop * alive)[:, None]

    # --- the shoes ---
    tap = np.where(x < 0, st["step"][0], st["step"][1]) * st["shoe"] * (0.35 + 0.65 * walking) * (0.3 + 0.7 * hold)
    k = np.flatnonzero(st["shoe"])
    tap, cap = tap[k], st["cap"][k]
    rgb[k] *= (1 - np.clip(1.4 * tap, 0, 1))[:, None]
    rgb[k] += (c["cream"] * (tap * cap)[:, None] + c["oxblood"] * ((tap * 0.9 + 0.12) * ~cap)[:, None]) * alive
    rgb *= max(s.light, 0.0)

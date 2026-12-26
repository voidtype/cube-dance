"""Heavy white blocks in a shaft with no floor. They drop out through the bottom and come straight back in at the top,
faster than before, with icy streaks behind them, and the lip they fall over glows hot orange as they go.

Each kick lets go of a white block down one half of the front, each snare a blue one down the other half, and the
bass makes them thicker. In the quiet a single hollow slab falls slowly, alone. The drop stops one dead in mid-air for two beats,
then it falls upwards. After that down keeps changing: up, sideways across the front, tumbling. The second drop has
blocks falling both ways at once, passing each other in the middle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Falling Through", "artist": "Noisia/Spor", "bpm": 172.0, "seconds": 342}
SWATCHES = {"block": "#f4f6ff", "frost": "#4fb8ff", "deep": "#1557e6", "lip": "#ff5a10"}
SHAFT = 4.4    # metres from leaving at the bottom to being back at the top
WAYS = (np.pi, np.pi / 2, np.pi, -np.pi / 2)     # which way is down in each act of a drop


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    big = np.abs(cube.xyz) > 1.0
    return {
        "hero": Hero("lead", 330, 560), "score": Score(), "at": at, "x": x, "y": y,
        "front": np.clip(1.0 - 0.62 * (1.3 - z) / 2.6, 0.3, 1.0),
        "upright": np.where(at.corner, 0.6, at.post * 1.0).astype(np.float32),
        "level": np.where(at.corner, 0.6, (big[:, 1] & big[:, 2] & ~at.post) * 1.0).astype(np.float32),
        "lane": at.lane.astype(np.float32),
        "blocks": [], "down": 0.0, "side": 1, "gap": 9.0, "slow": 9.0, "speed": 1.0, "frost": 0.0,
    }


def let_go(st, side, kind, way=1, start=0.0):
    st["blocks"] = st["blocks"][-5:] + [[start, side, kind, way]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["blocks"] = []
    drive, storm = s.drive, s.storm
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0
    st["gap"] += beats
    st["slow"] += beats
    st["frost"] = max(st["frost"] * np.exp(-beats / 0.5), 1.0 if h.note else 0.0)
    second = s.drops >= 2 and storm > 0.7

    # Which way is down
    act = (s.scene + (2 if second else 0)) % 4 if storm > 0.7 else -1
    goal = WAYS[act] if act >= 0 else 0.0
    if s.drop:
        st["down"] = np.pi
    st["down"] += (goal - st["down"]) * (1 - np.exp(-beats / 0.35))
    gx, gy = np.sin(st["down"]), -np.cos(st["down"])
    x, y = st["x"], st["y"]
    along, over = gx * x + gy * y, gy * x - gx * y     # metres down the shaft, and across it
    lines = np.abs(gy) * st["upright"] + np.abs(gx) * st["level"]

    # Letting go
    if s.drop:
        st["blocks"] = []
    elif s.since > 1.7 and hold < 0.75:
        if drive > 0.4:
            if (ear.kick or ear.beat and st["gap"] > 1.6) and st["gap"] > 0.6:
                st["side"], st["gap"] = -st["side"], 0.0
                let_go(st, st["side"], 0)
            elif ear.snap and st["gap"] > 0.3:
                st["side"], st["gap"] = -st["side"], 0.0
                let_go(st, st["side"], 1, -1 if second else 1)
        elif st["slow"] > 5 and alive > 0.3:
            st["slow"] = 0.0
            let_go(st, 0, 2)
    st["speed"] = 1.0 + 0.35 * (s.scene % 2) if storm > 0.7 else 0.85

    solid = np.zeros(len(x), np.float32)
    cold = np.zeros(len(x), np.float32)
    trail = np.zeros(len(x), np.float32)
    lip = 0.0
    lip_back = 0.0
    left = []
    for b in st["blocks"]:
        b[0] += beats * (0.30 if b[2] == 2 else st["speed"])
        age, side, kind, way = b
        gone = 0.9 * age + 0.72 * age * age            # metres fallen, always gaining
        if gone > 1.75 * SHAFT:
            continue
        left.append(b)
        lap, pos = divmod(gone, SHAFT)
        pos -= 2.0
        half = 0.36 if kind == 2 else (0.44 if kind == 0 else 0.32) + 0.24 * ear.rumble
        lean = 0.0 if kind == 2 else 0.16 * side
        if act == 2:
            lean += 1.3 * np.sin(1.5 * age) * side     # tumbling
        behind = pos - (way * along + lean * over)     # above zero is where it has been
        lane = 1.0 if side == 0 else np.clip(side * over * 14 + 0.5, 0, 1)
        power = 0.75 if lap else 1.0
        d = np.abs(behind) - half
        if kind == 2:
            solid += np.clip(1.5 - np.abs(d) / 0.10, 0, 1) * 0.8
        elif kind == 0:
            solid += np.clip(0.5 - d * 16, 0, 1) * lane * power
        else:
            cold += np.clip(0.5 - d * 16, 0, 1) * lane * power
        reach = 0.45 + 0.65 * min(1.0, gone / 3)
        trail += np.where(behind > half, np.exp(np.minimum(0, half - behind) / reach), 0) * lines * lane * (0.35 + 0.65 * (st["lane"] > 0.3)) * power
        glow = np.exp(-np.square((pos - 1.35) / 0.42)) * power * (0.5 if kind == 2 else 1.0)
        if way > 0:
            lip = lip + glow * lane
        else:
            lip_back = lip_back + glow * lane
    st["blocks"] = left

    # The drop: it stops dead in mid-air, hangs there, and then falls up
    if s.since < 4.2:
        rise = 2.4 * max(0.0, s.since - 2.0) ** 2
        half = 0.80 + 0.30 * np.exp(-s.since / 0.3)
        shake = 0.10 * np.exp(-s.since / 0.5) * np.sin(38 * s.since)
        behind = rise + shake - along
        solid += np.clip(0.5 - (np.abs(behind) - half) * 16, 0, 1)
        trail += np.where(behind > half, np.exp(np.minimum(0, half - behind) / 0.8), 0) * lines
        lip = lip + 0.9 * np.exp(-s.since / 1.2)
        lip_back = lip_back + 0.9 * np.exp(-s.since / 1.2)

    front, fade = st["front"], alive * (1 - 0.70 * hold)
    solid = np.minimum(solid, 1)
    cold = np.minimum(cold, 1) * (1 - solid)
    trail = np.minimum(trail, 1) * (1 - solid) * (1 - cold)
    full = 0.62 + 0.20 * ear.thump + 0.18 * np.exp(-s.since / 4)
    rgb += c["frost"] * (trail * front * fade * (0.45 + 0.5 * st["frost"] * h.level))[:, None]
    rgb += c["deep"] * (trail * front * fade * 0.35)[:, None]
    rgb += c["frost"] * (cold * front * fade * 0.95)[:, None]
    if np.ndim(lip) or lip:
        rgb += c["lip"] * (np.clip((along - 1.18) * 30, 0, 1) * np.minimum(lip, 1) * front * fade * (1 - 0.8 * solid))[:, None]
    if np.ndim(lip_back) or lip_back:
        rgb += c["lip"] * (np.clip((-along - 1.18) * 30, 0, 1) * np.minimum(lip_back, 1) * front * fade * (1 - 0.8 * solid))[:, None]
    rgb *= s.light
    rgb += c["block"] * (solid * front * fade * full * s.hero_light)[:, None]

"""Low sun through a carved lattice in a Moorish courtyard. It throws rows of eight-pointed stars on the walls, in
apricot with cobalt edges, and they lean over and stretch as the sun sinks. Each clap knocks the whole lattice half a
star sideways. A fountain at the front ticks out jade drops that run along the floor, climb both front posts and meet
over the top. When the voice soars two white-gold lattice doors part in the middle of the front and swing to the
posts, clearing the stars from between them. On the drop they fly open and the stars whirl away: spinning, then
raining on the floor, then two star fields turning against each other, lit where they cross."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pasilda (Knee Deep Club Mix)", "artist": "Afro Medusa", "bpm": 127.01, "seconds": 430}
SWATCHES = {"apricot": "#ff7a3a", "cobalt": "#1238ff", "jade": "#12f0a0", "door": "#ffe2a0", "rose": "#ff2f6a"}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.75
    # every wall is flat to the lattice: across it and up it
    across = np.where(np.abs(z) >= np.abs(x), x, z).astype(np.float32)
    # the water: from the middle of the front floor rail, along, up the post and in along the top
    path = np.where(y > 0.78, 2.8 + (1 - np.abs(x)), np.abs(x) + np.maximum(y + 0.9, 0))
    path = np.where(front, path, 99.0).astype(np.float32)
    return {"hero": Hero("voice", 350, 1400), "score": Score(), "x": x, "y": y, "u": across, "path": path,
            "front": front.astype(np.float32), "wall": np.where(front, 1.0, np.where(z > -0.75, 0.24, 0.11)).astype(np.float32),
            "drops": [], "kick": 0.0, "clap": 0.0, "shift": 0.0, "goal": 0.0, "turn": 0.0, "rain": 0.0, "door": 0.0,
            "soar": 0.0, "sink": 0.0, "tick": 0, "splash": 9.0}


def stars(u, v, size, tile=0.72):
    """Metres-ish from each light to the nearest eight-pointed star, negative inside: a square and a diamond."""
    a = np.abs((u / tile) % 1.0 - 0.5)
    b = np.abs((v / tile) % 1.0 - 0.5)
    return np.minimum(np.maximum(a, b), (a + b) * 0.7071) - size


def spun(u, v, angle):
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    return u * ca + v * sa, v * ca - u * sa


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, u = s.ear, st["x"], st["y"], st["u"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["drops"], st["door"], st["soar"], st["sink"] = [], 0.0, 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    storm, drive, level = float(s.storm), float(s.drive), float(h.level)
    party = storm > 0.6
    st["kick"] = 1.0 if ear.beat else float(st["kick"] * np.exp(-beats / 0.4))
    st["clap"] = 1.0 if ear.snap else float(st["clap"] * np.exp(-beats / 0.35))
    kick = st["kick"] * drive
    act = (s.scene + (s.drops > 1)) % 4 if party else -1

    # --- the sun sinks: slowly in the verses, all the way in a breakdown ---
    low = 0.15 if party else min(1.0, 0.2 + (s.opened % 128) / 160 + s.calm / 64)
    st["sink"] += (low - st["sink"]) * (1 - np.exp(-beats / 4))
    sink = float(st["sink"])
    if ear.snap and drive > 0.4 or ear.beat and ear.beats % 4 == 0:
        st["goal"] += 0.36
    st["shift"] += (st["goal"] - st["shift"]) * (1 - np.exp(-beats / 0.12))
    if st["goal"] > 72:
        st["goal"], st["shift"] = st["goal"] - 72, st["shift"] - 72
    shift = float(st["shift"])
    st["turn"] = (st["turn"] + beats * (0.02 + 0.20 * storm + 0.10 * kick * storm)) % (2 * np.pi * 8)
    st["rain"] = (st["rain"] + beats * (0.36 * storm + 0.03)) % 72

    # --- the stars ---
    near = float(np.clip(s.togo / 40, 0, 1)) if s.togo < 40 else 1.0  # they shrink to pinholes before a drop
    size = (0.19 + 0.04 * storm + 0.07 * kick) * (0.35 + 0.65 * near)
    if act == 0 or act == 3:  # whirling about the middle of each wall
        a, b = spun(u, y, st["turn"])
        gap = stars(a + 0.36, b + 0.36, size)
    elif act == 1:  # raining on to the floor, bigger
        gap = stars(u + shift, y + st["rain"], size, 0.95)
    else:  # thrown by the sun: leaning and stretched
        lean = 0.25 + 0.9 * sink
        gap = stars(u + lean * (y + 1) + shift, (y + 1) / (1 + 1.4 * sink) + 0.30 + 0.3 * st["rain"], size)
    if act == 3 or act == 2:  # a second field turns the other way, lit where they cross
        a, b = spun(u, y, -0.8 * st["turn"] + 0.4)
        other = stars(a + 0.36, b + 0.36, size + 0.12, 1.1)
        cross = np.clip(0.5 - np.maximum(gap, other) * 16, 0, 1)
    else:
        cross = None
    star = np.clip(0.5 - gap * 16, 0, 1)
    line = np.clip(1.5 - np.abs(gap - 0.045) * 45, 0, 1)

    # --- the doors ---
    soar = min(1.0, 1.3 * float(h.held)) * min(1.0, 0.3 + level)
    st["soar"] += (soar - st["soar"]) * (1 - np.exp(-beats / (0.8 if soar > st["soar"] else 3)))
    want = 1.0 if s.since < 6 else 0.12 if s.togo < 10 else 1.1 * float(np.clip(1.8 * st["soar"] - 0.35, 0, 1))
    st["door"] += (want - st["door"]) * (1 - np.exp(-beats / (0.35 if s.since < 6 else 1.2)))
    door = float(st["door"])
    inner = np.clip((door - 0.1 - np.abs(x)) * 14, 0, 1) * st["front"]  # swept clear between them
    clear = 1 - 0.85 * inner
    bright = (0.32 + 0.18 * drive + 0.34 * kick + 0.24 * storm) * alive * (0.4 + 0.6 * near)
    wall = st["wall"] * clear
    if cross is None:
        rgb += c["apricot"] * (star * wall * bright)[:, None]
    else:
        rgb += c["apricot"] * (star * wall * bright * 0.45)[:, None]
        rgb += c["rose"] * (cross * wall * (0.5 + 0.5 * kick) * alive)[:, None]
    rgb += c["cobalt"] * (line * clear * st["wall"] * (0.30 + 0.35 * drive * ear.rumble + 0.5 * st["clap"] * drive) * alive * near)[:, None]
    # daylight pours in low through the open doors, pushed by the bass
    pour = inner * (y < -0.7) * (0.25 + 0.6 * ear.rumble * drive) * alive
    rgb += c["rose"] * pour[:, None]

    # --- the fountain ---
    if ear.beat or s.drive < 0.3 and ear.snap:
        st["tick"] += 1
        st["drops"] = st["drops"][-4:] + [0.0]
    st["drops"] = [d + beats * (0.85 + 0.25 * storm) for d in st["drops"]]
    if any(d > 3.75 for d in st["drops"]):
        st["splash"] = 0.0
    st["drops"] = [d for d in st["drops"] if d <= 3.75]
    st["splash"] += beats
    wet = np.zeros_like(x)
    for d in st["drops"]:
        behind = d - st["path"]
        wet = np.maximum(wet, np.clip((behind + 0.02) * 20, 0, 1) * np.clip(1 - behind / 0.30, 0, 1))
    if st["splash"] < 1.5:  # two drops meet over the top
        wide = 0.7 * st["splash"]
        wet = np.maximum(wet, np.clip(1.5 - np.abs(st["path"] - 3.8 + wide) * 12, 0, 1) * (1 - st["splash"] / 1.5))
    wet *= (0.75 + 0.25 * kick) * alive
    rgb *= (1 - 0.8 * np.minimum(wet, 1))[:, None]
    rgb += c["jade"] * wet[:, None]
    rgb *= s.light

    # --- the door leaves, last: bars that part, then the posts they hang on ---
    leaf = np.clip(1.5 - np.abs(np.abs(x) - min(door, 0.93)) / 0.10, 0, 1) * st["front"]
    slats = 0.45 + 0.55 * ((y * 4.5 + shift) % 1.0 < 0.6)  # carved right through
    shine = max(float(h.shine) * (0.35 + 0.65 * level), max(0.0, 1 - s.since / 5)) * min(1.0, 4 * door)
    glow = leaf * slats * shine * s.hero_light * alive
    rgb *= (1 - 0.8 * glow)[:, None]
    rgb += c["door"] * glow[:, None]

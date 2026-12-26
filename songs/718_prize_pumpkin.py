"""The prize pumpkin. A ribbed orange ball sits politely on the front of the floor, in a neat fence of green
dots, with a smug gold rosette pinned to a corner that swells and throws a ring for every word sung. The ball
grows a size at a time and shoves the fence out of its way: the dots bunch up against its skin. At the drop
only one enormous curved side of it fits, rolling round the frame like a planet, a notch for every kick.
Then it shrinks back to something merely large, on another side, and starts growing again."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Audacity of Huge", "artist": "Simian Mobile Disco", "bpm": 126.96, "seconds": 227}
SWATCHES = {"skin": "#ff5a00", "deep": "#c01e00", "vine": "#12b060", "gold": "#ffc21a", "cream": "#fff2c0"}
CORNERS = np.array([(1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1)], np.float32) * 1.2
SEATS = np.array([(0, -1, 1), (1, -1, 0), (-1, -1, 0)], np.float32) * 1.15  # the middle of a floor rail
SIZES = (0.42, 0.62, 0.90, 1.25, 1.85)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "p": p.T.copy(), "axis": np.abs(p).argmin(axis=1),
            "from_corner": [np.sqrt(np.square(p - c).sum(axis=1)) for c in CORNERS], "all": np.arange(cube.n),
            "r": 0.3, "v": 0.0, "turn": 0.0, "orbit": 0.0, "step": 0.0, "rings": [], "flare": 0.0, "pin": 0,
            "act": -9, "grew": 9.0, "seat": 0, "planet": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["rings"].clear()
        st.update(act=-9, r=0.3, v=0.0)
    x, y, z = st["p"]

    # --- how big is it now? ---
    if s.drops:
        act = s.scene
        huge = act % 3 == 0
        size = SIZES[2 + act % 3]
    else:
        act = -8 + min(7, s.opened // 8) if s.opened < 64 else s.scene
        huge = act >= 0 and act % 3 == 2
        size = SIZES[min(2, s.opened // 12)] if s.opened < 64 else SIZES[3 + act % 2]
    if act != st["act"]:
        st["act"], st["grew"] = act, 0.0
        if act >= 0:
            st["pin"] = act % 3
            st["seat"] = act // 3 % 2
    st["grew"] += beats
    st["planet"] += beats if huge else -st["planet"]
    if s.calm > 6:
        size *= 0.8
    step = min(beats, 0.25) / 2
    for _ in range(2):  # it wobbles like something heavy each time it grows
        st["v"] += (30 * (size - st["r"]) - 4.2 * st["v"]) * step
        st["r"] = float(np.clip(st["r"] + st["v"] * step, 0.2, 2.2))
    if ear.beat and s.drive > 0.3:
        st["step"] += 1.0
    was = st["turn"]
    st["turn"] += (st["step"] - st["turn"]) * (1 - np.exp(-beats / 0.22))
    st["orbit"] += (st["turn"] - was) * (1 if act // 3 % 2 == 0 else -1) / 32

    if huge:
        # --- one enormous side, rolling round the outside of the frame ---
        around = 0.45 + 1.25 * np.sin(2 * np.pi * st["orbit"])  # to and fro past the front, never lost behind
        arrive = 1.1 * np.exp(-st["planet"] / 0.35)
        tilt = -0.55 if act // 3 % 2 == 0 else 0.55  # from below, and the next one from above
        out = np.array([np.sin(around), tilt + 0.12 * np.sin(st["planet"] * np.pi / 8), np.cos(around)], np.float32)
        out /= np.linalg.norm(out)
        along = np.array([out[2], 0, -out[0]], np.float32) / max(1e-3, float(np.hypot(out[0], out[2])))
        big = 2.5 + 0.06 * ear.thump
        cx, cy, cz = (float(v) for v in out * (2.45 + arrive))
        dx, dy, dz = x - np.float32(cx), y - np.float32(cy), z - np.float32(cz)
        far = np.sqrt(dx * dx + dy * dy + dz * dz)
        d = far - np.float32(big)
        ahead = dx * along[0] + dy * along[1] + dz * along[2]
        lon = np.arctan2(ahead, -(dx * out[0] + dy * out[1] + dz * out[2])) * np.float32(18 / (2 * np.pi))
        lon = lon + np.float32(st["turn"] * 0.5)
        size_, groove = big, 0.34
    else:
        # --- a ball on a rail, seen from outside, ribs and all ---
        r = st["r"] * (1 + 0.05 * ear.thump * s.drive)
        seat = SEATS[st["seat"]]
        lift = 0.45 * r
        dx, dy, dz = x - seat[0], y - np.float32(seat[1] + lift), z - seat[2]
        far = np.sqrt(dx * dx + dy * dy * np.float32(1.25) + dz * dz)
        d = far - np.float32(r)
        side = dx if seat[2] else dz
        round_ = np.sqrt(np.maximum(np.float32(r * r) - dy * dy * np.float32(1.25), 1e-3))
        lon = np.arcsin(np.clip(side / round_, -1, 1)) * np.float32(7 / np.pi) + np.float32(0.5 + st["turn"] * 0.0625)
        size_, groove = r, 0.30

    # --- the neat fence, shoved outwards by exactly as much room as the pumpkin takes ---
    room = np.cbrt(np.maximum(far * far * far - np.float32(size_**3), 0)) / np.maximum(far, 1e-3)
    if huge:
        room = np.minimum(1, room + 0.25)
    place = np.where(st["axis"] == 0, dx * room, np.where(st["axis"] == 1, dy * room, dz * room))
    dots = (place / np.float32(0.46) + 0.09) % 1.0 < 0.18
    shoved = 1 - np.clip(d / 0.5, 0, 1)
    jolt = float(np.exp(-st["grew"] / 0.8))
    fence = dots * (d > 0.05) * (0.34 + 0.45 * shoved + 0.35 * jolt)
    fence *= 1 - 0.55 * s.drive * (1 - ear.thump) * (1 - shoved)
    rgb += c["vine"] * (fence * alive * (0.7 if huge else 1.0))[:, None]
    ripple = np.abs(d - np.float32(2.4 * st["grew"])) < 0.12  # a shove goes through it when it grows
    if st["grew"] < 1.2:
        rgb += c["vine"] * (ripple * dots * (1.2 - st["grew"]) * alive)[:, None]

    # --- the pumpkin: hard-edged ribs with black grooves, and a lit rim ---
    on = np.clip(-d / 0.03, 0, 1)
    rib = np.abs(lon % 1.0 - 0.5) * 2  # 0 on the ridge, 1 in the groove
    ridge = np.clip((1 - groove - rib) / 0.08, 0, 1)
    round_off = np.clip(1 - rib, 0, 1)
    lit = 0.48 + 0.34 * ear.thump * s.drive + 0.20 * ear.rumble
    every = np.floor(lon).astype(int) % 2 == int(st["step"]) % 2  # one rib in two takes each kick
    lit = np.where(every, np.float32(1.17 * lit), np.float32(0.62 * lit))
    rgb += (c["deep"] + (c["skin"] - c["deep"]) * round_off[:, None]) * (on * ridge * lit * 1.25 * alive)[:, None]
    rim = np.clip(1.5 - np.abs(d + 0.04) / 0.035, 0, 1)
    rgb += c["skin"] * (rim * (0.55 + 0.5 * ear.thump) * alive)[:, None]
    if huge and st["planet"] < 1.5:  # it arrives with a cream edge
        rgb += c["cream"] * (np.clip(1.5 - np.abs(d) / 0.09, 0, 1) * np.exp(-st["planet"] / 0.6))[:, None]
    rgb *= s.light

    # --- the hero: a rosette, for the voice ---
    st["flare"] = 1.0 if h.note else float(st["flare"] * np.exp(-beats / 0.45))
    if h.note:
        st["rings"] = st["rings"][-2:] + [[0.0, st["pin"], 0.5 + 0.5 * h.level]]
    show = s.hero_light * alive
    gap = st["from_corner"][st["pin"]]
    swell = 0.30 + 0.10 * h.level + 0.10 * st["flare"]
    rgb[gap < swell + 0.12] *= 0.04
    pleat = np.where((gap * 13) % 1.0 < 0.62, np.float32(1), np.float32(0.35))
    rosette = (gap < swell) * pleat * float(0.55 + 0.5 * h.level + 0.45 * st["flare"])
    rgb += (c["gold"] + (c["cream"] - c["gold"]) * (0.7 * st["flare"])) * (rosette * show)[:, None]
    for ring in st["rings"]:
        ring[0] += beats
    st["rings"] = [q for q in st["rings"] if q[0] < 1.6]
    for age, pin, strong in st["rings"]:
        where = np.abs(st["from_corner"][pin] - np.float32(0.4 + 1.5 * (1 - np.exp(-age / 0.7))))
        rgb += c["gold"] * (np.clip(1.5 - where / 0.05, 0, 1) * np.float32(np.exp(-age / 0.6) * strong * 1.1 * show))[:, None]

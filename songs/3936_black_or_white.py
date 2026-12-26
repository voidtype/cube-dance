"""An orca under the pack ice, and then through it.

The roof square is a thick white floe with one round breathing hole over the crowd. Blue light falls
through it into the water, and a smooth black bulk swims past: posts blank out, one white oval goes by,
a white belly slides along the floor, then black again. On each note of the guitar riff he noses the ice
from below and it jumps apart there, and the drums crack it in straight black lines until it freezes over.
At the chorus the whole animal comes up through the lid, white one side and black the other, split
exactly down the middle, and each bar he crashes over sideways, so the ice becomes the sea and the sea
becomes ice. Later the sea is black and he is white, and the floes trade colours like a chessboard.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Black or White", "artist": "Michael Jackson", "bpm": 115.09, "seconds": 255}
SWATCHES = {"white": "#f2faff", "ice": "#8fd4ff", "sea": "#0b57ff", "deep": "#0a1f9c"}

NOSE = (0.55, -0.5, 0.0, 0.85, -0.85, 0.25, -0.25)  # where he bumps the front of the roof, note by note


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {
        "riff": Hero("stab", 300, 2000), "score": Score(), "x": x, "y": y, "z": z,
        "roof": np.clip((y - 0.93) * 14, 0, 1), "floor": np.clip((-0.93 - y) * 14, 0, 1),
        "front": np.clip((z - 0.9) * 8, 0, 1), "near": np.clip((z + 0.8) * 5, 0, 1),
        "slant": (0.62 * x + 0.40 * y + 0.55 * z).astype(np.float32),
        "board": (np.floor((x + 1.5) / 0.75) + np.floor((y + 1.5) / 0.75) + np.floor((z + 1.5) / 0.75)).astype(int) % 2,
        "t": 0.0, "swim": 0.10, "drift": 0.0, "bump": 9.0, "at": 0, "turn": 0, "swap": 0,
        "kick": 9.0, "snare": 9.0, "cracks": [], "up": 0.0,
    }


def whale(st, angle, size=1.0):
    """The bulk, its eye patch and its belly, on a lap that passes close behind the front."""
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    x, y, z = st["x"] - 1.25 * ca, st["y"] + 0.10 + 0.15 * float(np.sin(2 * angle)), st["z"] - 1.25 * sa
    along, out = x * sa - z * ca, x * ca + z * sa  # he swims left to right across the front
    body = np.sqrt((along / (1.25 * size)) ** 2 + (y / (1.0 * size)) ** 2 + (out / (0.75 * size)) ** 2)
    bulk = np.clip((1.12 - body) * 9, 0, 1)
    patch = np.clip((1.05 - np.sqrt(((along - 0.55) / 0.42) ** 2 + ((y - 0.25) / 0.30) ** 2 + (out / 0.8) ** 2)) * 7, 0, 1)
    belly = np.clip((0.60 * size - np.abs(along)) * 9, 0, 1) * np.clip((0.7 - np.abs(out)) * 9, 0, 1) * st["floor"]
    return bulk, patch, belly


def render(f, rgb):
    st, c = f.state, f.colour
    riff = st["riff"]
    s = st["score"].follow(f, riff)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cracks"].clear()
        st.update(t=0.0, bump=9.0, kick=9.0, snare=9.0, up=0.0)
    if s.drop:
        st["cracks"].clear()
        st["t"] = 0.0
    drive = s.drive
    st["t"] += beats
    st["swim"] = (st["swim"] + beats * (1 / 24 + drive / 24)) % 1.0
    st["drift"] += beats * (0.03 + 0.09 * drive)
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap and st["snare"] > 0.7 else st["snare"] + beats
    st["bump"] += beats
    if riff.note and st["bump"] > 0.22:
        st["bump"] = 0.0
        st["at"] = (st["at"] + 1) % len(NOSE)
        st["swap"] += 1
    x, y, z = st["x"], st["y"], st["z"]
    alive = 0.25 + 0.75 * min(1.0, 4 * f.energy)
    punch, snare = float(np.exp(-st["kick"] / 0.4)) * drive, float(np.exp(-st["snare"] / 0.4)) * drive
    bump = float(np.exp(-st["bump"] / 0.45))
    # once he's through he stays up while the deck says it's still the chorus, even if the drums thin out
    deck = f.track.phrase.kind == "chorus" if f.track and f.track.phrase else False
    out = s.since < 30 or s.storm > 0.7 or deck and s.drops > 0 and f.energy > 0.15
    st["up"] = 1.0 if s.drop else st["up"] + (out - st["up"]) * (1 - np.exp(-beats / 0.8))
    up = float(np.clip(st["up"] * 1.2 - 0.1, 0, 1))
    hold = float(np.clip((8 - s.togo) / 7, 0, 1))  # the bulk gathers under the hole before the chorus
    act = int(st["t"] // 32) + max(0, s.drops - 1)

    # --- cracks: each drum hit adds a straight black line, eight and it freezes over --------
    if (ear.kick or st["snare"] == 0.0) and drive > 0.5:
        if len(st["cracks"]) >= 8:
            st["cracks"].clear()
        lean = f.cube.rng.uniform(-0.9, 0.9)
        st["cracks"].append((float(np.cos(lean)), float(np.sin(lean)), float(f.cube.rng.uniform(-1.2, 1.2))))
    solid = np.ones(len(x), np.float32)
    for cx, cz, off in st["cracks"]:
        solid *= np.clip((np.abs(cx * x + cz * z + 0.25 * y - off) - 0.055) * 30, 0, 1)

    if up < 0.99:  # --- under the ice ------------------------------------------------------------
        level = alive * (1 - up)
        lap = 6.283 * st["swim"]
        # quicker round the back, so the front is seldom without him
        angle = lap + 0.55 * np.cos(lap)
        off = (angle - 1.571 + 3.1416) % 6.2832 - 3.1416
        angle = 1.571 + off * (1 - hold)  # before the chorus he comes to the middle of the front
        bulk, patch, belly = whale(st, angle, 1.0 + 0.5 * hold)
        if drive > 0.5 and act % 2 == 1 and hold < 0.01:  # a second one, half a lap behind
            other = whale(st, angle + 3.1416, 0.85)
            bulk, patch, belly = (np.maximum(a, b) for a, b in zip((bulk, patch, belly), other))
        # light falling through the ice in slanting shafts
        shaft = np.clip((0.17 + 0.09 * punch - np.abs((st["slant"] * 0.9 + st["drift"]) % 1.0 - 0.5)) * 12, 0, 1)
        water = shaft * (1 - st["roof"]) * st["near"] * (1 - bulk) * (1 - 0.9 * hold)
        rgb += c["sea"] * (water * (0.42 + 0.25 * snare + 0.33 * punch) * level)[:, None]
        # the bass rolls along the bottom from the middle
        roll = st["floor"] * st["front"] * (np.abs(np.abs(x) - 2.0 * st["kick"]) < 0.40)
        rgb += c["ice"] * (roll * (1 - belly) * punch * 0.9 * level)[:, None]
        rgb += c["white"] * (np.maximum(patch * (1 - st["roof"]), belly * 0.85) * (1 - 0.7 * hold) * level)[:, None]
        # the floe, its breathing hole, and the place where he bumps it
        hole = np.clip((np.hypot(x, z - 1.25) - 0.24) * 14, 0, 1)
        nose = np.abs(x - NOSE[st["at"]]) + 3 * (1 - st["front"])
        gap = 0.42 * bump
        floe = st["roof"] * hole * solid * (0.12 + 0.88 * st["near"]) * np.clip((1.75 + z) * 2, 0, 1) * np.clip((nose - gap) * 14, 0, 1)
        floe = floe * np.clip((1.8 - 1.35 * hold - np.abs(x)) * 10, 0, 1)
        rgb += c["ice"] * (floe * (0.42 + 0.25 * snare) * level)[:, None]
        shove = st["roof"] * np.clip((0.40 - np.abs(nose - gap - 0.40)) * 12, 0, 1) * solid * bump
        rgb += c["white"] * (shove * level * s.hero_light)[:, None]
        # breath: the rim of the hole, always just alight
        rim = st["roof"] * np.clip((0.12 - np.abs(np.hypot(x, z - 1.25) - 0.34)) * 14, 0, 1)
        rgb += c["white"] * (rim * (0.55 + 0.45 * np.sin(6.283 * st["t"] / 8) ** 2) * level)[:, None]

    if up > 0.01:  # --- through it ------------------------------------------------------------------
        level = up * alive
        kind = act % 4
        bar, part = int(st["t"] // 4), st["t"] % 4
        near = st["near"]
        if kind in (0, 3):
            fall = float(np.clip((part - 3.0) / 0.8, 0, 1)) ** 2 if kind == 0 else part / 4
            tip = 1.5708 * (bar + fall)
            nx, ny = float(np.cos(tip)), float(np.sin(tip))
            side, cross = -(nx * x + ny * y), -ny * x + nx * y
            white = np.clip(side * 20, 0, 1)
            if kind == 3:  # quarters, tumbling
                white = np.abs(white - np.clip(cross * 20, 0, 1))
            rise = np.clip((-1.0 + 5.0 * st["t"] - y) * 10, 0, 1) if st["t"] < 2 else 1.0
            white = white * near * rise
            rgb += c["white"] * (white * solid * (0.80 + 0.20 * punch) * level)[:, None]
            # the black half shows only its wet edge, and the riff glints along it
            seam = np.clip((0.10 + 0.30 * bump - np.abs(side + 0.12)) * 12, 0, 1) * near * (1 - white)
            rgb += c["sea"] * (seam * rise * (0.6 + 0.4 * bump) * level)[:, None]
            # the splash, thrown out from where he lands
            if kind == 0 and st["t"] > 4 and part < 1.6:
                spray = np.clip((0.35 - np.abs(np.hypot(x, y + 1.3) - 0.4 - 2.0 * part)) * 10, 0, 1) * st["front"]
                rgb += c["ice"] * (spray * (1 - white) * (1 - part / 1.6) * level)[:, None]
        elif kind == 1:  # black sea, white animals
            for k in range(2):
                bulk, patch, belly = whale(st, 6.283 * (st["t"] / 8 + 0.5 * k), 1.12)
                rgb += c["white"] * (bulk * (1 - patch) * (0.85 + 0.15 * punch) * level)[:, None]
            nose = np.abs(x - NOSE[st["at"]]) + 3 * (1 - st["front"])
            jump = st["roof"] * np.clip((0.55 - nose) * 12, 0, 1) * bump
            keel = st["floor"] * near * (np.abs(np.abs(x) - 2.0 * st["kick"]) < 0.45) * punch
            rgb += c["sea"] * ((jump + keel + 0.35 * st["roof"] * near * solid) * level)[:, None]
        else:  # floes trading colours, one step for every bump
            mine = (st["board"] == (st["swap"] // 2) % 2) * near * solid
            theirs = (st["board"] != (st["swap"] // 2) % 2) * st["front"]
            rgb += c["white"] * (mine * (0.72 + 0.28 * bump) * level)[:, None]
            rgb += c["sea"] * (theirs * snare * 0.8 * level)[:, None]
    rgb *= s.light

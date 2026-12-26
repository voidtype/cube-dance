"""Clocking off.

The working week is five slate-grey slabs, Monday to Friday. They slide shut across the cube one after another
from the top down, and each lands with the clunk of a punched card: a white flash and a hole left in it. Then
the weekend shows: two tall doors hung on the front posts, hot coral on the left and electric turquoise on the
right, swing the other way for a couple of bars before Monday comes round again.

When the kick stops, everything goes dark within a few beats. In a long breakdown one day at a time is lit, with
thin lines of colour leaking out behind the ones already done. The first kick back is the drop: it knocks the grey ones flat like deckchairs, tumbling to the floor, and the two doors take
over the cube: slamming in turn, meeting in the middle, going round like a revolving door, and turning into
deckchair stripes. The next drop starts with the stripes.
"""
import numpy as np

from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "7422478_The_Weekend_Original_12_Inch_Mix", "artist": "", "bpm": 127.01, "seconds": 472}
SWATCHES = {"slate": "#a6bcdc", "punch": "#fff6e6", "coral": "#ff4030", "turquoise": "#00e0d0"}
SLATE, PUNCH, CORAL, TURQUOISE = range(4)
ROWS = np.array([1.17, 0.585, 0.0, -0.585, -1.17], np.float32)  # Monday at the top


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    far = np.abs(y[:, None] - ROWS[None])
    row = far.argmin(axis=1)
    away = far[np.arange(cube.n), row]
    doors = []
    for side in (-1, 1):  # measured from the hinge: along the front, and back into the cube
        doors.append((1.33 - side * x, 1.33 - z))
    return {"hero": Hero("stab"), "score": Score(), "p": p, "x": x, "y": y, "z": z, "row": row,
            "slab": away < 0.19, "hole": away < 0.055, "near": np.where(z > 0, 1.0, 0.24).astype(np.float32),
            "post": (np.abs(x) > 1.0) & (np.abs(z) > 1.0), "front": z > 1.0, "doors": doors,
            "beat": 0, "part": 0.0, "clunk": np.zeros(5), "shut": np.zeros(5), "fall": 99.0, "flare": 0.0,
            "turn": 0.0, "roll": 0.0, "dim": np.where(z > 0, 1.0, 0.13).astype(np.float32),
            "loud": 1e-3, "gap": 0.0, "heard": 0.0, "slams": 0, "since": 999.0, "scene_at": 0.0}


def _sub(wave):
    """The kick's lowest part, straight from the sound, and whether it's more than a rumble in the mix."""
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    low = float(np.sqrt(np.square(spec[1:3]).sum()))
    return low, low > 0.12 * len(mono) * float(np.sqrt(np.square(mono).mean()))


def _door(st, side, angle, wide):
    """Light a door hung on a front post, turned this far from shut (0) to open along the side of the cube."""
    along, deep = st["doors"][side]
    c, s = np.cos(angle), np.sin(angle)
    out, off = along * c + deep * s, np.abs(deep * c - along * s)
    return (out > -0.12) & (out < wide) & (off < 0.17), (out > wide - 0.30) & (out < wide) & (off < 0.17)


def _swing(w):
    """1 while shut, just under half the time. It swings open quickly, and slams on the beat."""
    w = w % 1.0
    return float(np.clip(1 - (w - 0.40) / 0.16, 0, 1) if w < 0.7 else np.clip((w - 0.78) / 0.22, 0, 1) ** 2)


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beat=0, part=0.0, fall=99.0, flare=0.0, gap=0.0, heard=0.0, slams=0, since=999.0)
        st["shut"][:] = st["clunk"][:] = 0
    alive = float(min(1.0, 3 * f.energy))
    # --- the kick: gone for a bar and a half, its first hit back is the drop
    sub, real = _sub(f.audio.wave) if f.audio.wave is not None and len(f.audio.wave) >= 64 else (0.0, False)
    st["loud"] = max(sub, st["loud"] * float(np.exp(-f.dt / 120)), 1e-3)
    st["since"] = min(999.0, st["since"] + beats)
    slam = False
    st["heard"] += beats
    if real and sub > 0.45 * st["loud"] and f.energy > 0.05:
        slam = st["gap"] > 5.5 and st["heard"] > 16
        st["gap"] = 0.0
    else:
        st["gap"] += beats
    gap = st["gap"]
    s.drop = slam
    level, thump = float(h.level), float(ear.thump)
    st["part"] = min(0.999, st["part"] + beats)
    if ear.beat:
        st["beat"] += 1
        st["part"] = 0.0
    if slam:
        st["slams"] += 1
        st["since"] = 0.0
    weekend = st["slams"] > 0 and gap < 6
    locked = not weekend and gap > 6
    # Lights out while the kick is away, and only a little comes back if it stays away
    hush = float(np.clip(1.15 - 0.55 * (gap - 1.5), 0.08, 1.0)) if gap < 9 else float(np.clip((gap - 9) / 6, 0.08, 1))
    st["fall"] += beats
    st["clunk"] *= float(np.exp(-beats / 0.6))
    st["flare"] *= float(np.exp(-beats / 0.5))
    if h.note:
        st["flare"] = 1.0
    if slam:
        st["shut"][:] = st["clunk"][:] = 0
        st.update(fall=0.0, beat=0, part=0.0, turn=0.0, roll=0.0)
    row, near = st["row"], st["near"]
    ink = np.zeros((4, len(row)), np.float32)
    w = st["beat"] % 32 + st["part"]

    # --- the working week ------------------------------------------------------------------
    peek = 0.0
    if not weekend:
        goal = np.zeros(5)
        today = int(max(0.0, gap - 12) / 8)
        if locked:  # locked in, and let out a day at a time
            goal[:] = np.arange(5) == today % 5
            pace = 1 - float(np.exp(-beats / 1.2))
            st["shut"] += (goal - st["shut"]) * pace
        else:
            was = st["shut"].copy()
            for k in range(5):  # each slams on the second beat of its bar
                goal[k] = np.clip(w - (4 * k + 0.9), 0, 1.1) / 1.1 if w < 24 else np.clip(1 - (w - 30.5), 0, 1)
            st["shut"][:] = goal**2
            st["clunk"][(was < 0.999) & (st["shut"] >= 0.999) & (w < 24)] = 1.0
            peek = float(np.clip((w - 19.5) * 2, 0, 1) * np.clip((31.5 - w) * 2, 0, 1))
        shut = st["shut"].astype(np.float32)
        edge = -1.45 + 2.9 * shut[row]  # they come in from the left
        lit = st["slab"] & (st["x"] < edge)
        lead = lit & (st["x"] > edge - 0.16) & (shut[row] < 0.985)
        hole = st["hole"] & (shut[row] > 0.985)
        glow = (0.30 + 0.20 * level) if locked else (0.80 + 0.20 * thump) * (1 - 0.88 * peek)
        dim = st["dim"]
        ink[SLATE] += lit * ~hole * dim * (glow * alive)
        ink[SLATE] += st["slab"] * ~lit * st["front"] * ((0.0 if locked else 0.11) * alive * (1 - peek))  # the empty slots
        ink[PUNCH] += lead * near * ((0.35 if locked else 0.8) * alive)
        ink[PUNCH] += (lit & ~hole) * st["clunk"].astype(np.float32)[row] * near * (0.85 * alive)
        if locked:  # the colour that was behind them
            open_ = st["hole"] & st["front"] & (st["x"] > edge + 0.05) & (row < today)
            leak = near * open_ * ((0.20 + 0.35 * level) * alive)
            ink[CORAL] += leak * (row % 2 == 0)
            ink[TURQUOISE] += leak * (row % 2 == 1)
        else:
            # a clock hand ticks along the top while the week goes by
            tick = np.abs(st["x"] - (-1.25 + 2.5 * (int(w) % 8) / 7)) < 0.075
            ink[PUNCH] += (tick & st["front"] & (st["y"] > 1.0)) * (0.75 * alive * (1 - peek))

    # --- the drop knocks them flat ------------------------------------------------------------
    if st["fall"] < 5:
        for k, high in enumerate(ROWS):
            age = max(0.0, st["fall"] - 0.22 * (4 - k))
            drop = max(-1.27 + 0.05 * k, float(high) - 0.42 * age**2)
            lean = (1 if k % 2 else -1) * min(1.0, age) * 0.55 * max(0.0, (drop + 1.27) / 2.5 + 0.1)
            q = turned(st["p"], roll=lean, pitch=0.5 * lean, at=(0.0, drop, 0.0))
            ink[SLATE] += (np.abs(q[:, 1]) < 0.11) * near * (0.95 * alive * (1 - st["fall"] / 5))

    # --- the weekend ------------------------------------------------------------------------
    if weekend or peek > 0:
        t = st["beat"] + st["part"]
        order = (0, 1, 3, 2) if st["slams"] % 2 or not weekend else (1, 2, 0, 3)
        scene = order[int(st["since"] // 32) % 4] if weekend else 0
        slammed = weekend and st["since"] < 4  # the drop: both doors shut on the front at once, at full
        if slammed:
            scene = 1
        much = alive * (1.0 if weekend else peek)
        body = 0.78 + 0.22 * thump
        if scene in (0, 1):
            if scene == 0:  # slammed in turn, each one across the whole front
                shut = _swing(t / 2), _swing(t / 2 + 0.5)
                wide = 2.55
            else:  # both together, meeting in the middle
                shut = (_swing(t / 2),) * 2
                wide = 1.30
            if slammed:
                shut, wide, body = (1.0, 1.0), 1.30, 1.0
            for side, tone in enumerate((CORAL, TURQUOISE)):
                door, tip = _door(st, side, (1 - shut[side]) * np.pi / 2, wide)
                bright = body * (0.55 + 0.45 * shut[side]) * much
                ink[tone] += door * bright
                ink[PUNCH] += tip * (shut[side] * (0.25 + 0.65 * st["flare"]) * much)
        elif scene == 3:  # a revolving door with a leaf of each colour
            st["turn"] += beats * np.pi / 8 * (0.7 + 0.6 * level)
            a, b = float(np.cos(st["turn"])), float(np.sin(st["turn"]))
            one, two = np.abs(st["x"] * b - st["z"] * a), np.abs(st["x"] * a + st["z"] * b)
            ink[CORAL] += (one < 0.30) * (0.95 * much)
            ink[TURQUOISE] += (two < 0.30) * (0.95 * much)
            ink[PUNCH] += (np.minimum(one, two) < 0.07) * (0.7 * st["flare"] * much)
        else:  # deckchair canvas, let out a notch on every beat
            st["roll"] += beats * 0.6 * max(0.0, 1 - 1.6 * st["part"])
            post, shown = st["post"], st["front"] | st["post"]
            run = np.where(post, st["y"] * np.where(st["x"] > 0, 1, -1), st["x"])
            band = (run / 0.62 + st["roll"]) % 1.0
            ink[CORAL] += shown * (band < 0.40) * near * (body * 1.1 * much)
            ink[TURQUOISE] += shown * (band > 0.5) * (band < 0.90) * near * (body * 1.1 * much)
            ink[PUNCH] += shown * (band < 0.40) * st["front"] * (0.45 * st["flare"] * much)

    rgb += ink.T @ np.stack([f.colour[k] for k in SWATCHES])
    rgb *= hush

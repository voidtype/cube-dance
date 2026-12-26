"""Holding a banknote to the light. Real or not?

The front of the frame is one stiff note, printed in sour olive scrollwork that weaves like engraving.
A hard white lamp slides round behind it, moved on by the voice, and where it shines the ink turns into
black lines on white and a dark thread shows down one post. Kicks press the ink on and snares make the
paper jump.

The drop hits it with ultraviolet. The olive crumbles off in flakes and falls, violet paper glows
underneath, neon-yellow stars jump from corner to corner on the kick, and a burning red thread shoots
down the posts on the snare. Then the one true note turns over in the frame with a star in each
corner, threads are pulled across it, and fake after fake is slapped on and falls apart. The second
drop starts with the note turning, and the third with the threads.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Crystal Method feat. The Heavy - Play For Real (DIRTYPHONICS REMIX)", "artist": "",
        "bpm": 87.51, "seconds": 295}
SWATCHES = {"olive": "#6f7808", "lamp": "#fff6e2", "violet": "#5312ff", "star": "#dcff12", "thread": "#ff1200"}
FLAKE = 0.23  # metres


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    flat = np.stack((x, y), 1)
    spots = np.array([(-1.15, 1.15), (1.15, 1.15), (1.15, -1.15), (-1.15, -1.15),
                      (0, 1.15), (1.15, 0), (0, -1.15), (-1.15, 0)], np.float32)
    off = flat[None] - spots[:, None]
    gap = np.hypot(off[..., 0], off[..., 1])
    points = 0.42 + 0.58 * np.abs(np.cos(2.5 * np.arctan2(off[..., 0], off[..., 1]))) ** 3  # five of them
    cell = np.floor(np.asarray(cube.xyz) / FLAKE).astype(int) + 8
    _, flake = np.unique(cell @ np.array([400, 20, 1]), return_inverse=True)
    flake = flake.ravel()
    return {"hero": Hero("voice"), "score": Score(), "x": x, "y": y, "z": z,
            "r": np.hypot(x, y), "th": np.arctan2(y, x), "side": np.abs(x) > 0.95,
            "stars": [(gap[k], points[k]) for k in (slice(4, 8), slice(0, 4))],
            "front": np.where(z > 0.9, 1.0, np.where(z > -0.9, 0.6, 0.45)).astype(np.float32),
            "sheet": np.where(z > 0.9, 1.0, 0.25).astype(np.float32),
            "falls": cube.rng.random(flake.max() + 1).astype(np.float32)[flake],
            "weave": 0.0, "lamp": 0.0, "press": 0.0, "jump": 0.0, "clock": 0.0, "uv": 0.0, "set": 0, "fake": 99.0,
            "turn": 0.0, "pull": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(uv=0.0, press=0.0, jump=0.0, fake=99.0, clock=0.0)
    if s.drop:
        st.update(uv=1.0, clock=0.0, fake=0.0)
    st["clock"] += beats
    scene = (int(st["clock"] // 32) + max(0, s.drops - 1)) % 4
    st["fake"] += beats
    slap = scene == 3 and int(st["clock"] // 8) != int((st["clock"] - beats) // 8)
    if slap:
        st["fake"] = 0.0
    lit = 1.0 if s.drops and s.drive > 0.5 or s.since < 16 else 0.0
    st["uv"] += (lit - st["uv"]) * (1 - np.exp(-beats / (0.3 if lit else 2.0)))
    uv = st["uv"]
    playing = s.drive > 0.4
    st["press"] = 1.0 if ear.kick else st["press"] * np.exp(-beats / 0.35)
    st["jump"] = 1.0 if ear.snap and playing else st["jump"] * np.exp(-beats / 0.30)
    st["weave"] += beats * 0.35 + (0.7 if ear.snap and playing else 0.0)
    if ear.kick:
        st["set"] ^= 1
    build = float(np.clip((s.togo - 0.5) / 11, 0, 1))
    burst = float(np.exp(-s.since / 1.4)) if s.since < 16 else 0.0

    # --- the engraving: two sets of curves that weave through each other
    a = 5 * st["th"] + 6.0 * st["r"] + 1.2 * z + st["weave"]
    b = 5 * st["th"] - 6.0 * st["r"] + 1.2 * z - 0.6 * st["weave"]
    wide = 0.62 - 0.17 * (1 - uv) - 0.25 * st["press"] * playing * (1 - uv)
    ink = np.maximum(np.clip((np.sin(a) - wide) * 9, 0, 1), np.clip((np.sin(b) - wide - 0.1) * 9, 0, 1))

    if uv < 0.98:
        # --- the lamp slides round behind the note
        st["lamp"] += beats * (0.06 + 0.22 * h.level) + (0.05 if h.note else 0.0)
        q = 2 * np.pi * st["lamp"] / 4
        lx, ly = np.clip(1.6 * np.sin(q), -1.15, 1.15), np.clip(-1.6 * np.cos(q), -1.15, 1.15)
        size = (0.74 + 0.22 * h.level + 0.18 * st["jump"]) * (0.35 + 0.65 * build)
        lamp = np.clip((size - np.hypot(x - lx, y - ly)) * 18, 0, 1)
        thread = ((x > 0.95) & ((y * 2.6) % 1.0 > 0.35)).astype(np.float32)
        olive = ink * st["sheet"] * (0.62 + 0.5 * st["press"] * playing) * (0.2 + 0.8 * build)
        olive *= (1 - lamp) * (1 - 0.92 * thread)
        rgb += c["olive"] * (olive * (1 - uv))[:, None]
        shine = lamp * (1 - 0.94 * ink) * (1 - 0.96 * thread) * np.where(z > 0.9, 0.95, 0.4)
        rgb += c["lamp"] * (shine * (1 - uv))[:, None]

    if uv > 0.02:
        glow = uv * (0.2 + 0.8 * build)
        paper = np.maximum(ink * (0.55 + 0.35 * ear.rumble), burst)
        stars = threads = 0.0
        pop = 0.55 + 0.45 * st["press"]
        size = 0.40 + 0.22 * st["press"] + 0.12 * h.level + 0.08 * burst
        if scene == 1:  # the one true note turns over
            st["turn"] += beats * 0.20 + (0.16 if ear.snap else 0.0)
            co, si = np.cos(st["turn"]), np.sin(st["turn"])
            u, v = co * x + si * y, co * y - si * x
            edge = np.maximum(np.abs(u) - 1.62, np.abs(v) - 0.72)
            paper = np.clip(-edge * 25, 0, 1) * (0.5 + 0.35 * st["press"])
            threads = np.clip((0.13 - np.abs(u - 0.5)) * 25, 0, 1) * (np.abs(v) < 0.72) * (0.6 + 0.4 * st["jump"])
            for su, sv in ((1.35, 0.72), (1.35, -0.72), (-1.35, 0.72), (-1.35, -0.72)):
                stars = np.maximum(stars, np.clip((0.8 * size - np.hypot(u - su, v - sv)) * 18, 0, 1))
        elif scene == 2:  # threads pulled across, one more tug on each snare
            st["pull"] += beats * 0.25 + (0.35 if ear.snap else 0.0)
            across = (x + 0.35 * y + 0.4 * z + st["pull"]) % 1.35
            threads = np.clip((0.15 + 0.10 * st["jump"] - np.abs(across - 0.67)) * 25, 0, 1)
            fall = (y + 0.5 * st["pull"] + np.where(x > 0, 0.6, 0.0)) % 1.2 - 0.6
            stars = np.clip((0.55 * size - np.abs(fall)) * 18, 0, 1) * st["side"]
            paper = paper * 0.6
        else:
            gap, points = st["stars"][st["set"]]
            stars = np.clip((1.2 * size * points - gap) * 18, 0, 1).max(axis=0)
            dash = (y * 1.9 + 3.0 * st["clock"]) % 1.0 > 0.4
            threads = st["side"] * dash * (0.12 + 0.88 * st["jump"])
            paper = paper * (0.5 if scene == 3 else 0.85)
        threads = threads * (1 - stars)
        front = st["front"] * glow
        rgb += c["violet"] * (paper * (1 - stars) * (1 - threads) * front)[:, None]
        rgb += c["star"] * (stars * pop * front)[:, None]
        rgb += c["thread"] * (threads * front)[:, None]
        # --- the fake: whole for a moment, then every flake drops off in its own time
        gone = st["fake"] - 0.25 - (3.5 if scene == 3 else 2.0) * st["falls"]
        if st["fake"] < 5:
            on = (gone < 0) * (ink if scene != 3 else np.maximum(ink, 0.3)) * st["sheet"] * (0.7 + 0.5 * np.exp(-st["fake"] / 0.4))
            falling = ((gone >= 0) & (gone < 0.35)) * np.clip(1 - gone / 0.35, 0, 1)
            rgb *= (1 - 0.95 * np.minimum(1, 3 * on))[:, None]
            rgb += c["olive"] * (on * glow)[:, None]
            rgb += c["star"] * (falling * st["sheet"] * 0.8 * glow)[:, None]
    rgb *= s.light * min(1.0, 0.5 + 2 * f.energy)

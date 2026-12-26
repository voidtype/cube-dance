"""One voltage-controlled wave wrapped round the cube like the trace on an old oscilloscope, phosphor
green on black glass. It opens as a lazy sine: crests lie on the top rails, troughs on the bottom
ones, and the line slides up and down the posts between them. As the filter opens it leans into a
saw. The drop snaps it square: flat tops, sheer sides, and every beat the voltage flips, so what was
top is bottom. The bass is the pulse width, the clap burns the sheer sides white, and the old trace
fades slowly in blue-green behind the beam. Every eight bars the pitch steps to another number of
waves, and on every other pitch a detuned second oscillator beats against the first: short amber pulses
running the opposite way. From the second drop it never leaves.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "VCO", "artist": "Kove", "bpm": 126, "seconds": 377}
SWATCHES = {"beam": "#4dff3a", "glow": "#009a4a", "hot": "#e6ffd0", "amber": "#ff8a00"}

WAVES = (4, 2, 6, 3)  # whole waves round the cube, eight bars each


def setup(cube):
    p = Place(cube)
    a = np.arctan2(p.x, p.z) / (np.pi / 2) + 0.5  # 0 to 1 across the front, left to right
    side = np.floor(a)
    lap = (side + (np.tan((a - side - 0.5) * np.pi / 2) + 1) / 2) / 4 % 1.0
    return {
        "hero": Hero("bass"), "score": Score(), "lap": lap.astype(np.float32), "y": p.y.astype(np.float32),
        "face": np.where(p.z > 0.7, 1.0, 0.62).astype(np.float32),
        "trail": np.zeros(cube.n, np.float32), "phase": 0.0, "goal": 0.0, "slide": 0.0, "flip": 0,
        "square": 0.0, "saw": 0.0, "count": 4.0, "width": 0.5, "kick": 0.0, "clap": 0.0, "second": 0.0,
    }


def trace(turn, y, width, square, saw, thick, tall):
    """Light on the beam, and on its sheer sides, for a wave at this point of its cycle."""
    q = turn % 1.0
    wave = np.where(q < width, 1.0, -1.0).astype(np.float32)
    if square < 0.99:
        sine = np.sin(2 * np.pi * q)
        soft = sine + (1 - 2 * q - sine) * saw
        wave = soft + (wave - soft) * square
    wave = wave * tall
    beam = np.clip(1.5 - np.abs(y * 1.12 - wave * 0.98) / thick, 0, 1)
    fall = np.minimum(q, 1 - q)  # the sheer side at the start of each cycle
    drop = np.abs(q - width)
    return beam, np.clip(1.5 - fall / 0.045, 0, 1) * max(saw, square), np.clip(1.5 - drop / 0.045, 0, 1) * square


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["trail"][:] = 0
    busy = float(np.clip(1.4 * s.drive - 0.2, 0, 1))
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    # --- the patch: sine, saw, square ---
    storm = s.storm > 0.6 and busy > 0.4
    if s.drop:
        st["square"], st["saw"] = 1.0, 0.0
        st["trail"][:] = 0
    ease("square", 1.0 if storm else 0.0, 0.3 if storm else 2.0)
    lean = 0.0 if storm else min(1.0, s.opened / 96) * busy if busy > 0.4 else float(np.clip((16 - s.togo) / 12, 0, 1))
    ease("saw", lean, 2.0)
    waves = WAVES[s.scene % 4] if busy > 0.4 else 2
    ease("count", waves, 0.25)
    ease("second", 1.0 if storm and (s.drops >= 2 or s.scene % 2) else 0.0, 1.0)

    # --- the beat ---
    if ear.beat and busy > 0.4:
        st["flip"] += 1
        st["goal"] += 0.5 if storm else 0.25
    if ear.kick:
        st["kick"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
    st["kick"] *= np.exp(-beats / 0.35)
    st["clap"] *= np.exp(-beats / 0.40)
    st["phase"] += (st["goal"] - st["phase"]) * (1 - np.exp(-dt / 0.022))
    st["slide"] += beats * (0.03 if storm else 0.09 + 0.05 * busy)
    st["width"] += (0.30 + 0.38 * h.level * (0.5 + 0.5 * h.pitch) - st["width"]) * (1 - np.exp(-dt / 0.05))
    width = st["width"] if storm else 0.5

    turn = (st["lap"] - 0.125) * st["count"] + 0.25 - st["phase"] - st["slide"]
    thick = 0.13 + (0.10 if storm else 0.20) * st["kick"] * busy + 0.05 * h.level * busy
    tall = 1.0 if busy > 0.4 else 0.80 + 0.20 * h.level
    beam, rise, fall = trace(turn, st["y"], width, st["square"], st["saw"], thick, tall)
    sheer = np.maximum(rise, fall) * (np.abs(st["y"]) < 1.1)
    now = np.maximum(beam, sheer * 0.9) * alive * s.hero_light

    # --- the phosphor remembers ---
    st["trail"] *= np.exp(-beats / (0.32 if busy > 0.4 else 1.2))
    np.maximum(st["trail"], now, out=st["trail"])
    old = np.clip(st["trail"] - now, 0, 1) * st["face"] * s.light
    rgb += (0.55 * old**1.5)[:, None] * c["glow"]

    # --- the second oscillator, a little out of tune ---
    if st["second"] > 0.02:
        other = (st["lap"] - 0.125) * (st["count"] + 1) + 0.25 + st["phase"] + 1.5 * st["slide"]
        b2, r2, f2 = trace(other, st["y"], 0.28, st["square"], st["saw"], 0.12, 1.0)
        amber = np.maximum(b2 * (st["y"] > 0), 0.8 * np.maximum(r2, f2)) * (1 - 0.9 * now) * st["second"] * st["face"]
        rgb += (amber * alive * s.light * (0.45 + 0.55 * st["clap"]))[:, None] * c["amber"]

    power = 0.55 + 0.45 * max(st["kick"], h.level) if busy > 0.4 else 0.6 + 0.4 * h.level
    rgb += (beam * power * alive * s.hero_light * st["face"])[:, None] * c["beam"]
    burn = sheer * (0.35 + 0.65 * st["clap"]) * alive * s.hero_light * st["face"]
    rgb += burn[:, None] * (c["beam"] + (c["hot"] - c["beam"]) * st["clap"])
    np.clip(rgb, 0, 1, out=rgb)

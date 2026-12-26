"""The forged tenner. A violet lamp tube slides down the banknote and hidden serial numbers and
threads burn sour green where it has just been, then fade. The bass, which is the hero, opens
the lamp up; each kick shoves it on and each snare draws a second lamp across the note.
The drop is the moment of finding out: the lamp stops dead, the green turns to numbers that spell
nothing, and a fat black VOID bar with a lilac rim slams through the frame at a new angle every two bars.
Later the lamps cross and hunt faster, and the VOID comes back only as a stamp at the end of a phrase.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "I Found Out", "artist": "DLR", "bpm": 120, "seconds": 242}
SWATCHES = {"lamp": "#7a18ff", "green": "#a8ff00", "acid": "#4fc400", "rim": "#e6ccff"}
CELLS = 22  # digits along one edge


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis]
    cell = np.clip(((along / 2.6 + 0.5) * CELLS).astype(int), 0, CELLS - 1)
    # Sixteen different printings. The first is the one hidden in the note, the rest are nonsense.
    print_ = rng.random((16, 12, CELLS)) < 0.56
    digits = print_[:, at.edge, cell].astype(np.float32)
    groups = np.repeat(rng.random((12, 6)) < 0.62, 4, axis=1)[:, :CELLS]  # numbers come in blocks, with blank paper between
    serial = (print_[:4] & groups)[:, at.edge, cell].astype(np.float32)
    thread = np.maximum(np.abs((x + 0.55 * y + 3) % 0.9 - 0.45) < 0.09, np.abs((x - 0.8 * y + 3) % 1.3 - 0.65) < 0.07)
    front = np.clip((z + 1.3) / 2.6, 0, 1)
    return {"hero": Hero("bass"), "score": Score(), "digits": digits, "serial": serial, "thread": thread.astype(np.float32),
            "x": x, "y": y, "w": (0.42 + 0.58 * front).astype(np.float32), "cell": cell,
            "glow": np.zeros(cube.n, np.float32), "go": 0.0, "side": 0.0, "cross": 0.0, "push": 0.0,
            "heard": 0.0, "void": 999.0, "angle": 0.6, "slam": 9.0, "bars": 0, "voids": 0, "print": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y = s.ear, st["x"], st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = 0
        st.update(void=999.0, heard=0.0, slam=9.0, voids=0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    st["heard"] += beats * (f.energy > 0.1)
    st["void"] = min(999.0, st["void"] + beats)
    st["slam"] += beats
    if s.drop and st["heard"] > 40:  # the song opens at full tilt, so the finding out waits for a real drop
        st["void"], st["slam"], st["bars"] = 0.0, 0.0, 0
        st["voids"] += 1
    held = st["void"] < 64
    act = ear.beats // 32 % 4
    hold = float(np.clip(s.togo / 16, 0.0, 1))  # the build closes the lamp down
    busy = 0.35 + 0.65 * s.drive

    # --- the lamps ------------------------------------------------------------
    st["push"] *= np.exp(-beats / 0.3)
    st["cross"] *= np.exp(-beats / 0.9)
    if ear.kick and s.drive > 0.3:
        st["push"] = 1.0
    if ear.snap and s.drive > 0.3 and st["cross"] < 0.4:
        st["cross"], st["side"] = 1.0, 1 - st["side"]
    if ear.beat:
        st["print"] = (st["print"] + 1) % 30
    pace = 1 / 8 if act < 2 else 1 / 6
    st["go"] = (st["go"] + beats * (pace * busy + 0.12 * st["push"]) * (not held)) % 1.0
    lean = (0.0, 0.42, -0.42, 0.7)[act]
    if held:
        lean, place = 0.0, 0.0
    else:
        place = 1.55 - 3.1 * st["go"]
    size = (0.14 + 0.14 * h.level + 0.12 * st["push"]) * (0.35 + 0.65 * hold)
    d = np.abs(x * np.sin(lean) + y * np.cos(lean) - place * (1 + 0.35 * abs(lean)))
    lamp = np.clip(1.5 - d / size, 0, 1)
    halo = np.exp(-np.square(d / (0.20 + 0.24 * h.level * hold)))
    # The snare's lamp runs along the note, left to right, then right to left
    run = 1.5 * (1 - 2 * st["cross"]) * (1 if st["side"] else -1)
    d2 = np.abs(x - run + (0.25 * y if act % 2 else 0))
    sweep = st["cross"] ** 0.4 * busy * hold * (not held)
    lamp2 = np.clip(1.5 - d2 / 0.13, 0, 1) * sweep
    halo = np.maximum(halo, np.exp(-np.square(d2 / 0.3)) * sweep)

    # --- what they find -------------------------------------------------------------
    hidden = np.maximum(st["serial"][act], st["thread"] * 0.8)
    glow = st["glow"]
    glow *= np.exp(-beats / (0.35 + 0.75 * hold))
    np.maximum(glow, halo * hidden, out=glow)
    w = st["w"] * alive
    counter = np.abs(st["cell"] - st["print"] % 22) < 1.5  # one group of digits is being counted
    if held:
        nonsense = st["digits"][1 + st["print"] // 2]
        spread = np.clip(1 + st["void"] * 8 - d / 0.35, 0, 1)
        green = nonsense * spread * (0.78 + 0.22 * h.level)
    else:
        green = np.clip(1.6 * glow - 0.6, 0, 1) * (0.66 + 0.34 * h.level)
        green = np.maximum(green, st["serial"][act] * counter * 0.75 * s.drive * hold)
    deep = np.clip(1.6 * green - 0.5, 0, 1)[:, None]
    rgb += (c["acid"] * (1 - deep) + c["green"] * deep) * (green * w)[:, None]
    rgb += c["lamp"] * (np.clip(1.5 * halo - 0.5, 0, 1) * 0.42 * w * (1 - 0.7 * green))[:, None]
    # paper: the note itself is only just there while the drums play
    rgb += c["lamp"] * ((1 - hidden) * (0.02 + 0.05 * st["push"]) * s.drive * hold * w)[:, None]
    tube = np.maximum(lamp, lamp2)
    rgb *= (1 - tube)[:, None]  # the tube is solid violet, the green starts at its edge

    # --- VOID --------------------------------------------------------------------------
    stamp = held or (st["voids"] and ear.beats % 32 >= 24)
    if stamp and ear.beat and ear.beats % 8 == 0 and st["slam"] > 4:
        st["slam"], st["bars"] = 0.0, st["bars"] + 1
    if stamp:
        st["angle"] = (0.62, -0.62, 1.15, -0.3)[st["bars"] % 4]
        n, m = np.sin(st["angle"]), np.cos(st["angle"])
        off = 2.6 * max(0.0, 1 - st["slam"] / 0.3) ** 2 + 0.05 * st["push"]
        bar = np.abs(m * y - n * x - off) - 0.42
        keep = 1 - inside(bar, 0.02)
        rgb *= keep[:, None]
        tube = tube * keep
        rim = skin(bar - 0.05, 0.08) * (0.65 + 0.35 * max(st["push"], np.exp(-st["slam"])))
        rgb += c["rim"] * (rim * w)[:, None]
    rgb *= s.light
    core = np.clip(2 * tube - 1, 0, 1)[:, None] * 0.16
    rgb += (c["lamp"] * (1 - core) + c["rim"] * core) * (tube * (0.8 + 0.2 * h.level) * w * s.hero_light)[:, None]

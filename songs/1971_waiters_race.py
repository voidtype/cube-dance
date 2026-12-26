"""A Paris waiters' race. The top of the cube is a flat silver tray held high, with a bottle-green bottle and two
garnet glasses standing on it. Every sax note tips it: silver runs down the post on the low side and the bottle and
glasses slide along the rail, always stopping short of the edge. Underneath, quick white feet scissor along the floor
rail and white shins climb the posts in turn. At the drop he pirouettes: the tray's low side whirls round the cube
like a skirt, the glasses circle the other way with garnet tails, and the bottle stands tall on the far post.
On every second drop he has a tray on each arm, and two low sides chase each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Paris City Jazz", "artist": "Bellaire", "bpm": 125.0, "seconds": 343}
SWATCHES = {"silver": "#b4c8ff", "bottle": "#008c28", "garnet": "#d00038", "shirt": "#fff4e6", "wine": "#5a0020"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front, right, back = z >= np.abs(x), x >= np.abs(z), -z >= np.abs(x)
    # Once round the cube is 4: the front is 0 to 1 from left to right, then the right side, the back, the left
    per = np.where(front, (x + 1) / 2, np.where(right, 1 + (1 - z) / 2, np.where(back, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "x": x, "y": y, "z": z, "per": per.astype(np.float32),
            "up": g.up.astype(np.float32), "top": y > 0.84, "floor": y < -0.84, "high": z > -0.15,
            "post": (np.abs(x) > 0.8) & (np.abs(z) > 0.8), "which": np.floor(per + 0.5).astype(int) % 4,
            "tilt": 0.0, "speed": 0.0, "lean": 1, "bottle": 0.5, "roll": 0.0, "clink": 0.0, "spin": 0.5, "orbit": 0.0,
            "run": 0.0, "shin": np.zeros(4), "beat": 0, "snap": 0.0, "whirl": False, "storm": 0.0, "gleam": 0.0}


def far(per, at):
    """How far round the cube each light is from a place, 2 at most."""
    return np.abs((per - at + 2.0) % 4.0 - 2.0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["tilt"] = st["speed"] = 0.0
        st["shin"][:] = 0
    x, up, per = st["x"], st["up"], st["per"]
    live = min(1.0, 3 * f.energy)
    # Once he's spinning he keeps going through short gaps, until the song really rests
    if s.drop or s.storm > 0.65:
        st["whirl"] = True
    elif s.storm < 0.28 or f.discontinuity or s.togo < 6:
        st["whirl"] = False
    st["storm"] = 1.0 if s.drop else st["storm"] + (st["whirl"] - st["storm"]) * (1 - np.exp(-beats / 0.6))
    storm = st["storm"]
    drive = s.drive
    hold = min(1.0, 0.2 + 0.8 * s.togo / 6) if s.togo < 6 else 1.0
    way = 1 if s.scene % 2 == 0 else -1

    # --- the sax tips the tray, and it swings back like something carried by hand
    if h.note:
        st["lean"] = -st["lean"]
        st["speed"] += st["lean"] * (1.0 + 0.8 * h.pitch)
        st["clink"] = 1.0
    step = min(beats, 0.12)
    st["speed"] += (-7.0 * st["tilt"] - 1.7 * st["speed"]) * step
    st["tilt"] = float(np.clip(st["tilt"] + st["speed"] * step, -0.75, 0.75))
    st["clink"] *= np.exp(-beats / 0.5)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    st["bottle"] += (0.5 + 0.40 * st["tilt"] / 0.75 - st["bottle"]) * (1 - np.exp(-beats / 0.35))
    st["roll"] += (0.5 + 0.62 * st["tilt"] / 0.75 - st["roll"]) * (1 - np.exp(-beats / 0.20))
    st["gleam"] = (st["gleam"] + beats / 4) % 1.0

    # --- the tray: everything above a line that dips on the low side
    st["spin"] = (st["spin"] + way * beats * (0.75 if st["spin"] < 1.3 or st["spin"] > 3.7 else 1.5)) % 4.0
    dip = np.maximum(st["tilt"] * x, 0) * (1.1 + 0.5 * drive)
    if storm > 0.01:
        skirt = np.clip(1 - far(per, st["spin"]) / 0.85, 0, 1)
        if s.drops % 2 == 0:
            skirt = np.maximum(skirt, np.clip(1 - far(per, st["spin"] + 2) / 0.85, 0, 1))
        dip = dip * (1 - storm) + storm * skirt * (1.35 + 0.35 * ear.thump)
    edge = 0.92 - dip
    held = np.where(st["high"], 1.0, storm)
    tray = np.clip((up - edge) * 40, 0, 1) * held * (np.abs(x) < 0.25 + 0.85 * hold)
    rim = (np.abs(up - edge) < 0.025) * held * (dip > 0.06)
    shine = np.clip(1 - far(per, st["gleam"] * 2 - 0.5) / 0.16, 0, 1)
    silver = tray * (0.34 + 0.16 * ear.thump * drive + 0.5 * shine) + 0.7 * rim

    # --- what stands on it. Hard blocks with a dark gap round each, so they read against the silver
    top = st["top"] * st["high"]
    still = 1 - storm
    gap = np.abs(per - st["bottle"])
    bottle = top * (gap < 0.13) * still
    clear = top * (gap < 0.17) * still
    glass = np.zeros_like(up)
    for side in (-1, 1):
        at = np.clip(st["roll"] + side * 0.27, 0.07, 0.93)
        gap = np.abs(per - at)
        glass = np.maximum(glass, top * (gap < 0.055 + 0.02 * st["clink"]) * still)
        clear = np.maximum(clear, top * (gap < 0.09) * still)
    if storm > 0.01:
        st["orbit"] = (st["orbit"] - way * beats * 0.75) % 4.0
        for turn in (0.0, 2.0):  # two glasses, always opposite, each with a tail
            behind = (way * (per - st["orbit"] - turn)) % 4.0
            tail = st["top"] * (behind < 0.8) * (1 - behind / 0.8)
            glass = np.maximum(glass, storm * np.where(behind < 0.24, st["top"], tail * 0.6))
        # The bottle stands on the front post the skirt is furthest from
        stand = 0 if far(np.float32(0.0), st["spin"]) > far(np.float32(1.0), st["spin"]) else 1
        tall = st["post"] * (st["which"] == stand) * (up < 0.80) * (up > 0.12)
        bottle = np.maximum(bottle, tall * storm * (0.65 + 0.35 * h.level))
        clear = np.maximum(clear, tall * storm)
    clear = np.maximum(clear, np.minimum(glass * 1.5, 1))

    # --- the legs: a pair of feet to a side, scissoring twice a bar while he runs
    st["run"] = (st["run"] + beats * way * 0.25 * drive) % 1.0
    if ear.beat and drive > 0.35:
        st["beat"] += 1
        st["shin"][st["beat"] % 2] = 1.0  # the two front posts in turn
        st["shin"][2 + (st["beat"] + 1) % 2] = 1.0
    st["shin"] *= np.exp(-beats / 0.55)
    stride = 0.24 * np.cos(np.pi * (st["beat"] + min(1.0, f.audio.beat if f.audio.bpm else 0.0)))
    along = per % 1.0
    foot = np.zeros_like(up)
    for side in (-1, 1):
        off = np.abs((along - st["run"] - side * stride + 0.5) % 1.0 - 0.5)
        foot = np.maximum(foot, off < 0.085 + 0.02 * ear.thump)
    white = st["floor"] * foot * (0.25 + 0.75 * drive) * np.where(st["z"] > -0.8, 1.0, 0.3)
    leg = st["shin"][st["which"]]
    white = np.maximum(white, st["post"] * (up < 0.10 + 0.42 * leg) * (up > 0.05) * leg * drive * (0.9 - 0.35 * storm))
    # The bass is the wine: it fills the floor between his feet
    wine = st["floor"] * (1 - foot) * ear.rumble * (0.3 + 0.7 * drive) * (st["z"] > 0.8)

    rgb += c["silver"] * (silver * (1 - clear) * live)[:, None]
    rgb += c["shirt"] * (white * (1 - 0.8 * clear) * hold * live)[:, None]
    rgb += c["wine"] * (wine * hold * live * 1.2)[:, None]
    rgb += c["shirt"] * (tray * (1 - clear) * st["snap"] * (0.12 + 0.3 * storm) * drive * live)[:, None]
    rgb *= s.light
    show = live * s.hero_light
    rgb += c["bottle"] * (bottle * (0.85 + 0.5 * st["clink"]) * show)[:, None]
    rgb += c["garnet"] * (glass * (0.85 + 0.5 * st["clink"]) * show)[:, None]

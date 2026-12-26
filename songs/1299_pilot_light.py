"""A pilot light in a cold boiler. One small blue flame stands in the bottom front corner. It ducks under every kick, nearly
goes out, and stands up tall on the growl of the bass, which is the hero. Around it unlit gas creeps along the floor in
slow violet folds and gets thicker the longer nothing happens.

Once the drums run, the front burner bar is lit: a crown of hard pointed teeth along the floor that the bass pulls up the
two front posts, with a hiss of sparks along the roof bar on the snare. The drop is ignition. A flat sheet of blue races over
the floor from the pilot's corner, and behind it row on row of teeth roar up the whole frame. A tooth crosses a level bar as
a point that widens into a block, so the roof keeps being bitten open. Later drops burn other gas: copper green, then violet
with the pilot in the other corner and the rows driven down from the roof, a backdraught.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Precursor - Mefjus Remix", "artist": "Emperor", "bpm": 172, "seconds": 357}
SWATCHES = {"gas": "#3a08c0", "blue": "#0a3cff", "cyan": "#38d0ff", "white": "#e2f8ff", "violet": "#a020ff", "copper": "#08e070"}
KNOBS = {"pressure": Knob(1.0, 0.4, 1.6)}
TAU = 2 * np.pi
DEEP = 0.24  # how tall a tooth is, in edges


def setup(cube):
    at = Place(cube)
    x, y, z = ((np.where(np.abs(v) > 0.8, np.sign(v), v) + 1) / 2 for v in (at.x, at.y, at.z))
    along = np.where(np.abs(at.z) > 0.8, x, z)  # posts sit at 0 or 1, on the point of a tooth
    teeth = [(DEEP * 2 * np.abs((along * n + 0.5) % 1.0 - 0.5) * ~at.post).astype(np.float32) for n in (3, 5)]
    up = np.where(at.post, at.up, y)
    # How far the sheet of flame has to run from each front corner: floor first, then up
    run = [((side + (1 - z)) / 2 * 0.75 + 0.35 * up).astype(np.float32) for side in (x, 1 - x)]
    return {"hero": Hero("bass"), "score": Score(), "at": at, "up": up.astype(np.float32), "teeth": teeth, "run": run,
            "x": x.astype(np.float32), "z": z.astype(np.float32), "gaps": at.gaps.astype(np.float32),
            "front": z > 0.85, "floor": (y < 0.05) & ~at.post, "roof": (y > 0.95) & ~at.post,
            "climb": 0.0, "push": 0.0, "stand": 0.3, "growl": 0.3, "gather": 0.3, "drift": 0.0, "spark": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, up = s.ear, dt / s.span, st["up"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    kind = max(0, s.drops - 1) % 3
    corner = 5 if kind == 2 else 1
    tail = c["violet"] if kind != 1 else c["copper"]
    body = c["blue"] if kind != 1 else c["blue"] * 0.45 + c["copper"] * 0.55

    def ease(name, to, rise, fall):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (rise if to > st[name] else fall)))

    ease("growl", h.level, 0.10, 0.45)
    ease("gather", 0.35 + 0.65 * max(min(1.0, s.calm / 48), ear.lift), 3.0, 1.0)
    st["drift"] += way * beats * (0.05 + 0.10 * drive)

    # --- gas along the floor, never still, with hard-sided folds ----------------------------
    d = st["drift"]
    fold = np.sin(TAU * (1.5 * st["x"] + 0.8 * d)) + np.sin(TAU * (1.1 * st["z"] - 0.63 * d + 0.3)) + 0.6 * np.sin(TAU * (2.7 * st["x"] - 1.9 * st["z"] + 1.1 * d))
    calm = 1 - drive
    level = 0.05 + (0.10 + 0.32 * st["gather"]) * (0.35 + 0.65 * calm)
    creep = np.clip((level * (1 + 0.45 * fold) - up) * 14, 0, 1) * np.clip(0.9 + 0.6 * fold, 0.12, 1)
    rgb += c["gas"] * (creep * alive * (0.35 + 0.45 * st["gather"]) * (1 - 0.7 * storm) * np.where(st["front"], 1.0, 0.7))[:, None]

    # --- rows of teeth -----------------------------------------------------------------------
    if ear.beat and drive > 0.4:
        st["push"] += 0.28
    step = st["push"] * (1 - np.exp(-beats / 0.18))
    st["push"] -= step
    st["climb"] = (st["climb"] + way * (step + beats * (0.06 + 0.16 * drive + 0.10 * storm))) % 1.0
    tooth = st["teeth"][s.scene % 2]
    rise = up + tooth
    if kind == 2 and storm > 0.6:
        rise = 1 - up + tooth  # a backdraught: the points come down from the roof
    if drive > 0.05:
        age = (st["climb"] - 1.9 * rise) % 1.0  # 0 at the point of a row, growing towards its root
        long = np.where(st["front"], np.float32(0.40 + 0.18 * ear.rumble), np.float32(0.26 + 0.12 * storm))
        # The bass pulls the crown up the front posts. After ignition it fills the frame.
        top = 0.22 + 0.62 * st["growl"] + 0.12 * ear.thump
        since = min(9.0, s.since)
        top += (1.7 - top) * np.clip((storm - 0.5) * 2.5, 0, 1) * np.clip((since - 0.4) / 1.8, 0, 1)
        gate = np.clip((top - rise) * 22, 0, 1) * np.where(st["front"], 1.0, 0.10 + 0.9 * storm)
        flame = np.clip((long - age) * 16, 0, 1) * gate * drive * alive
        point = np.clip(1.4 - age / 0.09, 0, 1) * flame
        root = np.clip(age / long, 0, 1)
        force = (0.50 + 0.20 * storm + 0.40 * ear.thump) * f.knob["pressure"]
        rgb += body * (flame * (1 - root * 0.85) * force)[:, None] + tail * (flame * root * force * 0.9)[:, None]
        rgb += c["cyan"] * (point * (0.55 + 0.45 * st["growl"]))[:, None]
    # The kick opens the burner bar at the bottom of the front
    if ear.thump * drive > 0.03:
        bar = st["floor"] & st["front"]
        rgb += c["cyan"] * (bar * np.clip((0.05 + 1.1 * ear.thump - tooth / DEEP) * 9, 0, 1) * ear.thump * drive * 0.9)[:, None]
    # The snare spits along the roof bar and down to the shoulders of both front posts
    if ear.snap:
        st["spark"] += 1
    crack = ear.crack * drive
    if crack > 0.03:
        other = st["teeth"][st["spark"] % 2] / DEEP
        spit = st["front"] * np.clip((up - 1 + 0.30 * crack) * 25, 0, 1) * np.clip((0.75 - other) * 9, 0, 1)
        rgb += c["white"] * (spit * crack * 0.9)[:, None]

    # --- ignition ------------------------------------------------------------------------------
    if s.since < 3:
        reach = 1.35 * s.since / 1.5
        run = st["run"][corner == 5]
        burnt = np.clip((reach - run) * 16, 0, 1)
        rgb *= (0.03 + 0.97 * burnt)[:, None]
        behind = reach - run
        sheet = burnt * np.clip(1.25 - behind * 1.5, 0, 1) * np.clip(1.6 - s.since * 0.55, 0, 1)
        rgb += c["blue"] * (sheet * 1.0)[:, None] + c["white"] * (np.clip(1.4 - np.abs(behind) / 0.045, 0, 1) * (reach < 1.4))[:, None]
    rgb *= s.light

    # --- the pilot light, always there -------------------------------------------------------------
    flick = 0.5 + 0.28 * np.sin(5.1 * f.t) + 0.22 * np.sin(8.3 * f.t + 1.0)
    ease("stand", (0.13 + 0.05 * flick + 0.50 * h.level * alive) * (1 - 0.75 * ear.thump), 0.12, 0.10)
    tall = st["stand"] * (1 + 0.5 * storm)
    away = st["gaps"][:, corner]
    on_post = f.cube.posts | (st["gaps"][:, corner] < 0.16)
    wick = np.clip((tall - away) * 30, 0, 1) * on_post
    foot = np.clip((0.10 + 0.35 * tall - away) * 30, 0, 1)
    shell = np.maximum(wick, foot)
    heart = np.clip((0.55 * tall - away) * 24, 0, 1) * on_post
    lit = 0.25 + 0.75 * s.hero_light
    rgb *= (1 - 0.9 * shell)[:, None]
    rgb += c["blue"] * (shell * lit * (0.75 + 0.25 * flick))[:, None] + c["cyan"] * (heart * lit * 0.8)[:, None]
    rgb += c["white"] * (np.clip((0.22 * tall + 0.03 - away) * 24, 0, 1) * lit)[:, None]

"""A cold store. Heavy dark slabs hang from an overhead rail that runs round the cube, and shunt
past a blue-white strip light. You see the slabs as holes in the light: a kick jerks the rail on a
notch and they all swing, a snare bumps neighbours together. Before a drop they close up until the
light is shut out. The drop throws the rail into reverse and opens it wide, and the slabs crash
in pairs, raw red showing on every cut face, as thick as the bass is loud. In the second drop the
slabs are sawn through at the waist and the two halves run opposite ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Deaded", "artist": "Noisia", "bpm": 172, "seconds": 237}
SWATCHES = {"strip": "#c4e2ff", "frost": "#2c6cff", "steel": "#08111c", "raw": "#ff1408", "hot": "#ffb09a"}
PITCH = 8 / 6  # six slabs on a rail eight units long


def setup(cube):
    at = Place(cube)
    m = np.maximum(np.maximum(np.abs(at.x), np.abs(at.z)), 1e-3)
    x, z = at.x / m, at.z / m
    side = np.abs(x) > np.abs(z)
    # Along the rail: the front from left to right is -1 to 1, then right, back and left
    rail = np.where(side, np.where(x > 0, 2 - z, 6 + z), np.where(z > 0, x, 4 - x))
    return {"hero": Hero("bass", 50, 240), "score": Score(), "at": at, "rail": rail.astype(np.float32),
            "hang": (1 - at.up).astype(np.float32), "low": at.up < 0.5, "deep": (1 - at.z) / 2,
            "tube": (rail * 2).astype(int) % 16,
            "goal": 0.0, "pos": 0.0, "way": 1, "swing": 0.0, "speed": 0.0, "bump": 0.0, "hit": 0.0,
            "wide": 1.0, "reach": 0.2, "tall": 0.2, "red": 0.0, "surge": 0.0, "lamp": np.ones(16)}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, at, dt = s.ear, st["at"], f.dt
    if f.discontinuity:
        st.update(goal=st["pos"], swing=0.0, speed=0.0, bump=0.0, hit=0.0)
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    storm, drive = s.storm, s.drive
    split = s.drops >= 2 and storm > 0.4
    if s.drop:
        st["way"] = -st["way"]
        st["speed"] += 5.0 * st["way"]
        st["bump"] = st["hit"] = 1.0
        st["wide"] = 0.86
    elif storm > 0.5 and ear.beat and s.scene % 2 and ear.beats % 8 == 0:
        st["way"] = -st["way"]  # later in a drop the rail keeps changing its mind

    # The rail: a jerk a beat, and the slabs swing after it
    if ear.beat and drive > 0.35:
        notch = 0.42 + 0.40 * storm
        st["goal"] += st["way"] * notch
        st["speed"] -= st["way"] * (1.6 + 1.6 * storm)
        st["surge"] = 1.0
    st["goal"] += st["way"] * beats * (0.05 + 0.12 * storm)
    st["pos"] += (st["goal"] - st["pos"]) * (1 - np.exp(-beats / 0.16))
    w = 2 * np.pi / (2 * s.span)
    step = min(dt, 0.04)
    st["speed"] -= (w * w * st["swing"] + 0.9 * w * st["speed"]) * step
    st["swing"] = float(np.clip(st["swing"] + st["speed"] * step, -0.8, 0.8))
    st["surge"] *= np.exp(-beats / 0.5)
    if ear.snap and drive > 0.35:
        st["hit"] = 1.0
    st["hit"] *= np.exp(-beats / 0.30)
    ease("bump", 1.0 if st["hit"] > 0.45 else 0.0, 0.07, 0.35)

    # How much light there is: a lamp overhead, then the front, then the whole room
    squeeze = float(np.clip(1 - s.togo / 14, 0, 1)) if s.togo < 14 else 0.0
    act = min(1.0, s.opened / 32) if not s.drops else 1.0
    ease("reach", 1.1 if storm > 0.5 else 0.20 + 0.45 * drive * (0.4 + 0.6 * act), 0.4, 2.0)
    ease("tall", 1.1 if storm > 0.5 or s.opened > 16 or s.drops else 0.3, 0.6, 3.0)
    if not s.drop:
        shut = PITCH * 0.985
        base = 0.93 if storm > 0.5 else 0.96
        ease("wide", base + (shut - base) * squeeze**0.8, 0.4)
    wide = st["wide"]

    # The slabs. They bump in twos, or in threes in every other scene.
    many = 3 if storm > 0.5 and s.scene % 2 else 2
    gap, period = max(0.0, PITCH - wide), PITCH * many
    spot = np.where(st["low"], -st["pos"], st["pos"]) if split else st["pos"]
    q = st["rail"] - spot
    d = np.full(at.n, 9.0, np.float32)
    seam = np.full(at.n, 9.0, np.float32)
    for k in range(many):
        toward = (many - 1) / 2 - k  # which way its partner is
        centre = (k + 0.5) * PITCH + toward * gap * st["bump"]
        lean = (st["swing"] + toward * 0.22 * st["bump"]) * st["hang"]
        off = np.abs((q - centre - lean + period / 2) % period - period / 2)
        np.minimum(d, off - wide / 2, out=d)
        if k:  # where this one meets the last
            meet = k * PITCH + (toward + 0.5) * gap * st["bump"]
            np.minimum(seam, np.abs((q - meet + period / 2) % period - period / 2), out=seam)
    slab = np.clip(0.5 - d / 0.04, 0, 1)
    room = np.clip((st["reach"] - st["deep"]) * 14, 0, 1) * np.clip((st["tall"] - st["hang"]) * 14, 0, 1)

    # Old tubes: in the quiet parts one stutters now and then on a hat
    if ear.snap and drive < 0.5:
        st["lamp"][int(f.cube.rng.integers(16))] = 0.1
    st["lamp"] += (1 - st["lamp"]) * (1 - np.exp(-beats / 0.5))
    glow = (0.40 + 0.32 * storm + 0.28 * st["surge"] * drive) * alive * (1 - 0.30 * st["deep"])
    rgb += c["strip"] * ((1 - slab) * room * glow * st["lamp"][st["tube"]])[:, None]
    rgb += c["steel"] * (slab * room * alive)[:, None]

    # Something falls on the snare: the whole seam flares
    flare = st["hit"] * drive * np.clip((0.10 + 0.22 * st["hit"] - seam) / 0.04, 0, 1)
    tone = c["raw"] * storm + c["frost"] * (1 - storm)
    rgb *= (1 - np.clip(flare, 0, 1) * 0.8)[:, None]
    rgb += (tone + (c["hot"] - tone) * 0.4 * st["hit"]) * (flare * 1.1 * np.maximum(room, 0.3))[:, None]
    rgb *= s.light

    # The bass is the cut face of every slab: frost in a verse, raw red in the drop
    ease("red", h.level * (0.55 + 0.45 * h.pitch), 0.04, 0.22)
    thick = 0.04 + (0.09 + 0.07 * storm) * st["red"]
    cut = slab * np.clip((d + thick) / 0.03, 0, 1) * np.maximum(room, 0.25 * storm)
    rgb += tone * (cut * (0.35 + 0.95 * st["red"]) * alive * s.hero_light)[:, None]

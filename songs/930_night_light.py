"""A night-light in a nursery. A small cream lamp glows low in one corner and opens a slow door of dusk-blue light on
the walls, and through it pass big soft shadows: children holding hands, a horse, a boat. Every piano note swells the
lamp and pins a cream star on the top rim, high notes further round.

The drop: the lamp breathes out one shell of cream and goes dark, and where the shell has passed the shadows are off
the walls. Now they are the light. They walk on round the four sides by themselves, one step on each beat: a chain of
children, then rocking horses, then boats whose sails just reach the rim. The feet tread the floor rails, the bodies
are seen only as slices when they pass a post. In the second drop two processions walk through each other, and where
they overlap they are shadow again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Children", "artist": "Robert Miles", "bpm": 137.1, "seconds": 243}
SWATCHES = {"cream": "#ffe2a8", "dusk": "#2f55d8", "lilac": "#8a5cf0", "rose": "#e0609a", "ember": "#ff9a48"}
SIDE, TALL = 128, 128  # the pictures: 128 dots to one side of the cube, four sides to a strip


def pictures():
    """Three processions as black and white strips that join end to end, in two poses each."""
    row, col = np.mgrid[0:TALL, 0:4 * SIDE]
    v = (row + 0.5) / TALL
    out = np.zeros((3, 2, TALL, 4 * SIDE), bool)
    for pose in (0, 1):
        # children, half a side each, hand in hand; every other one is on the other foot
        w = (col + 0.5) / SIDE * 2
        who, p = np.floor(w).astype(int), (w % 1.0 - 0.5) / 2
        foot = (who + pose) % 2
        size = np.where(who % 3 == 1, 0.86, 1.0)
        q = v / size
        dress = (q > 0.24) & (q < 0.60) & (np.abs(p) < 0.085 + 0.36 * (0.60 - q))
        head = np.hypot(p, q - 0.71) < 0.095
        left = (np.abs(p + 0.075) < 0.055) & (q < 0.26) & (q > 0.17 * (foot == 0))
        right = (np.abs(p - 0.075) < 0.055) & (q < 0.26) & (q > 0.17 * (foot == 1))
        hands = np.abs(v - 0.44 - 0.10 * np.abs(p) * 4) < 0.045
        out[0, pose] = dress | head | left | right | hands
        # horses on rockers, two sides each
        p = (col + 0.5) / SIDE % 2.0 - 1.0
        tip = 0.13 * (1 if pose else -1)
        a, b = p, v - tip * p
        body = np.hypot(a / 0.42, (b - 0.52) / 0.15) < 1
        neck = (np.abs(a - 0.36 - 0.45 * (b - 0.62)) < 0.10) & (b > 0.5) & (b < 0.86)
        head = np.hypot((a - 0.56) / 0.17, (b - 0.83 + 0.35 * (a - 0.56)) / 0.075) < 1
        tail = (np.abs(a + 0.47 + 0.5 * (0.6 - b)) < 0.05) & (b > 0.3) & (b < 0.62)
        legs = (np.minimum(np.abs(a - 0.28 - 0.25 * (0.4 - b)), np.abs(a + 0.28 + 0.25 * (0.4 - b))) < 0.055) & (b > 0.08) & (b < 0.5)
        rocker = np.abs(b - 0.05 - 0.10 * (a / 0.6) ** 2) < 0.045
        out[1, pose] = body | neck | head | tail | legs | rocker & (np.abs(a) < 0.62)
        # boats, one and a third sides each, riding up and down
        p = (col + 0.5) / SIDE % (4 / 3) - 2 / 3
        b = v - (0.05 if pose else 0.0)
        hull = (b > 0.05) & (b < 0.24) & (np.abs(p) < 0.30 + 0.8 * (b - 0.05))
        mast = (np.abs(p) < 0.022) & (b > 0.2)
        main = (p > 0.05) & (p < 0.44 * (0.97 - b) / 0.65) & (b > 0.32)
        jib = (p < -0.05) & (-p < 0.32 * (0.84 - b) / 0.52) & (b > 0.32)
        out[2, pose] = hull | mast | main | jib
    return out


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    slant = np.select([side == 0, side == 1, side == 2], [z, -x, -z], x) / big
    u = ((side + 0.5 + slant / 2) % 4).astype(np.float32)
    lamp = np.asarray(cube.corner_xyz[1], np.float32)
    off = xyz - lamp
    away = np.linalg.norm(off, axis=1)
    level = np.hypot(off[:, 0], off[:, 2])
    # as the lamp sees the room: the bearing, 0-1 from one wall to the other, and how high on the wall
    bearing = np.clip(np.arctan2(off[:, 0], -off[:, 2]) / (np.pi / 2), -0.05, 1.05).astype(np.float32)
    height = np.clip((y - lamp[1]) / np.maximum(level, 1.3), 0, 0.999)
    up = np.clip(y / 2.66 + 0.5, 0, 0.999)
    rim = np.flatnonzero(up > 0.86)
    return {"hero": Hero("lead", 330, 1250), "score": Score(), "at": Place(cube), "u": u, "rim": rim, "u_rim": u[rim],
            "away": (away / 2.6).astype(np.float32), "bearing": bearing, "pics": pictures(),
            "row": (up * TALL).astype(int), "wall": (height * TALL).astype(int), "clock": 0.0, "steps": 0, "walked": 0.0,
            "stars": [], "glow": 0.0, "night": 1.0}


def ramp(v):
    return np.clip(v, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, u, away = s.ear, st["u"], st["away"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["stars"] = []
    st["clock"] += beats
    now = st["clock"]
    out_walking = s.drops > 0 and s.storm > 0.45
    st["night"] += ((0.0 if out_walking else 1.0) - st["night"]) * (1 - np.exp(-beats / (0.3 if out_walking else 2.0)))
    if ear.beat:
        st["steps"] += 1
    st["walked"] += (st["steps"] / 8 - st["walked"]) * (1 - np.exp(-beats / 0.22))
    pose = st["steps"] % 2

    # --- the lamp's door of light on the walls, and the shadows that cross it
    if st["night"] > 0.02:
        middle = 0.5 + 0.55 * np.sin(now * 2 * np.pi / 64 + 0.6)
        door = ramp((0.27 - np.abs(st["bearing"] - middle)) * 14)
        kind = int(now // 32) % 3
        where = ((st["bearing"] * 1.7 - now / 14) * SIDE).astype(int) % (4 * SIDE)
        dark = st["pics"][kind, int(now // 2) % 2][st["wall"], where]
        light = door * ~dark * ramp((away - 0.35) * 8) * (0.27 + 0.25 * st["glow"]) * st["night"]
        rgb += light[:, None] * (c["dusk"] + (c["lilac"] - c["dusk"]) * ramp(st["bearing"])[:, None] * 0.7)

    # --- out of the walls: the shadows are the light now
    if out_walking:
        shell = s.since * 1.9           # one breath out of the lamp
        awake = ramp((shell - away) * 14)
        second = s.drops % 2 == 0
        kind = (s.scene + (1 if second else 0)) % 3
        go = st["walked"]
        cell = ((u - go) * SIDE).astype(int) % (4 * SIDE)
        on = st["pics"][kind, pose][st["row"], cell]
        mix = (np.floor(cell / (SIDE / 2 if kind == 0 else SIDE * 2 if kind == 1 else SIDE * 4 / 3)) % 3).astype(int)
        shades = np.stack((c["dusk"] * 1.15, c["rose"], c["lilac"]))
        paint = shades[mix]
        if second:                      # and another procession comes the other way
            back = ((-u - go) * SIDE).astype(int) % (4 * SIDE)
            other = st["pics"][(kind + 1) % 3, 1 - pose][st["row"], back]
            paint = np.where((other & ~on)[:, None], c["ember"] * 0.85, paint)
            on = on ^ other
        rgb += (on * awake * (0.95 + 0.35 * ear.thump))[:, None] * paint
        if shell < 3.4:
            rgb += (ramp((0.13 - np.abs(away - shell)) * 20))[:, None] * c["cream"]
    rgb *= s.light

    # --- the hero: the piano. The lamp swells and a star is pinned on the rim
    loud = s.hero_light
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.9), 1.0 if h.note else 0.75 * h.level)
    lamp = ramp((0.20 + 0.14 * st["glow"] * st["night"] - away) * 30) * st["night"]
    rgb += (lamp * loud * (0.45 + 0.65 * st["glow"]))[:, None] * c["cream"]
    if h.note:
        st["stars"] = st["stars"][-5:] + [((now / 16 + 2.0 * h.pitch) % 4, 0.0)]
    st["stars"] = [(p, a + beats) for p, a in st["stars"] if a < 5]
    for place, age in st["stars"]:
        d = np.abs((st["u_rim"] - place + 2) % 4 - 2)
        star = ramp((0.05 + 0.13 * np.exp(-age / 0.4) - d) * 40) * np.exp(-age / 1.8) * loud * 1.15
        rgb[st["rim"]] = rgb[st["rim"]] * (1 - 0.8 * star.clip(0, 1))[:, None] + star[:, None] * c["cream"]

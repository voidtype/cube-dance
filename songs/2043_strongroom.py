"""An angle grinder on a strongroom door. A white toothed disc leans into one post at a time, and every bite
of the saw riff throws a flat yellow fan of sparks that only shows where it hits the frame; the fan swings
as the disc bogs down. The cut stays red-hot behind it. The drop goes clean through: a white slash tilts
across the whole cube and the top of the cut post slides off sideways along it to the next post. Later a
huge blade walks through the frame. The second drop is the door itself, a white sheet falling open off its
hinge with gold bars shining behind it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Satisfaction", "artist": "David Guetta, Benny Benassi", "bpm": 126.0, "seconds": 155}
SWATCHES = {"arc": "#f2f6ff", "spark": "#ffc400", "hot": "#ff2a00", "steel": "#2a55c0", "gold": "#ff9000"}
KNOBS = {"sparks": Knob(1.0, 0, 1.5), "blade": Knob(1.0, 0.5, 1.6)}
PADS = {"bite": Pad("hold", "spark")}

POSTS = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], np.float32) * 1.3   # x, z going round


def unit(*v):
    v = np.array(v, np.float32)
    return v / np.linalg.norm(v)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    at = Place(cube)
    near = [np.flatnonzero(np.abs(xyz[:, [0, 2]] - p).max(axis=1) < 0.36) for p in POSTS]
    return {"hero": Hero("stab", 180, 1600), "score": Score(), "xyz": xyz, "grain": at.grain, "near": near,
            "clock": 0.0, "late": False, "bite": 0.0, "post": 0, "deep": 0.0, "spin": 0.0, "bog": 0.0, "aim": 0.0,
            "stream": 0.0, "scar": np.zeros(4), "scar_y": np.zeros(4), "from": 0}


def blade(st, rgb, at, normal, radius, thick, tone, teeth=9):
    """A disc, lit where the frame cuts it, with notches that show it turning."""
    p = st["xyz"] - at
    off = p @ normal
    on = np.flatnonzero(np.abs(off) < thick)
    p, off = p[on], off[on]
    u = unit(*np.cross(normal, (0.31, 0.9, 0.2)))
    v = np.cross(normal, u)
    a, b = p @ u, p @ v
    r = np.hypot(a, b)
    turn = np.arctan2(b, a) / (2 * np.pi) * teeth + st["spin"]
    rgb[on] += ((r < radius) * (0.35 + 0.65 * (turn % 1.0 < 0.6)))[:, None] * tone


def fan(st, rgb, at, along, normal, spread, tone, ember):
    """Sparks thrown from ``at`` in one flat sheet, streaming outwards in hard dashes."""
    p = st["xyz"] - at
    out = p @ along
    flat = np.abs(p @ normal)
    on = np.flatnonzero((out > 0.35) & (flat < 0.07 + 0.09 * out))
    p, out = p[on], out[on]
    side = np.abs(p @ np.cross(normal, along)) / out
    dash = ((out * 2.6 - st["stream"] + 0.9 * st["grain"][on]) % 1.0) < 0.72
    lit = (side < spread) * dash
    cool = np.clip((out - 1.0) / 2.6, 0, 1)[:, None]
    rgb[on] += lit[:, None] * (tone * (1 - cool) + ember * cool)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span, xyz = s.ear, f.dt, s.span, st["xyz"]
    if f.discontinuity:
        st["scar"][:] = 0
        st["deep"] = 0.0
    if s.drop:     # the last act has its own drop, also when the song is mixed in halfway
        st["late"] = s.drops > 1 or bool(f.track and f.track.duration and (f.track.elapsed or 0) > 0.5 * f.track.duration)
    alive = min(1.0, 3 * f.energy)
    beats = 0.0 if f.freeze else dt / span
    st["clock"] += beats + ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * dt)
    clock = st["clock"]
    storm, calm = s.storm > 0.55, s.calm > 5
    if h.note or f.pad["bite"].pressed:
        st["bite"] = 1.0
    st["bite"] *= np.exp(-dt / ((0.8 if h.on or f.pad["bite"].held else 0.3) * span))
    bite = st["bite"]
    level = min(1.0, h.level)
    st["bog"] += (level - st["bog"]) * (1 - np.exp(-dt / (0.5 * span)))
    way = -1 if f.reverse else 1
    st["spin"] += way * beats * (2.4 - 1.6 * st["bog"])          # it labours when it digs in
    st["stream"] += beats * 3.2
    st["aim"] += (h.pitch - st["aim"]) * (1 - np.exp(-dt / (0.4 * span)))
    st["scar"] *= np.exp(-dt / (14 * span))
    arc, spark, hot, steel, gold = (c[k] for k in ("arc", "spark", "hot", "steel", "gold"))
    act = min(3, s.opened // 16)

    # Eight beats on each post, then lean into the next one
    turn = int(clock // 8)
    post = turn % 4
    part = clock / 8 - turn
    height = (0.55, -0.45, 0.15, -0.8)[turn // 4 % 4]
    x, z = POSTS[post]
    st["deep"] = part
    push = 0.55 - 0.62 * min(1.0, part * 1.25)
    st["scar"][post] = max(st["scar"][post], min(1.0, part * 2) * (0.35 + 0.65 * level))
    st["scar_y"][post] = height
    cut = np.array([x, height, z], np.float32)
    inward = unit(-x, 0, -z)
    lean = unit(0.55 * z / 1.3, 1.0, -0.55 * x / 1.3)

    # The red-hot cuts it leaves behind
    if not storm:
        for j, on in enumerate(st["near"]):
            heat = st["scar"][j]
            if heat > 0.03:
                gap = np.abs(xyz[on, 1] - st["scar_y"][j])
                rgb[on] += (np.clip((0.05 + 0.30 * heat - gap) * 14, 0, 1) * heat * alive)[:, None] * hot
        # Bolts of the door: short steel bars on the front square, thrown one more each act
        if not calm:
            front = xyz[:, 2] > 0.95
            for j in range(act + 1):
                a = (0.0, 0.75, -0.75, 0.4)[j]
                bars = (np.abs(np.abs(xyz[:, 0]) - 1.3) < 0.36) & (np.abs(xyz[:, 1] - a) < 0.11)
                rgb += ((bars & front) * (0.25 + 0.75 * ear.thump) * alive)[:, None] * steel
        else:
            # In the dark only the slag drips, slowly, down all four posts
            for j, on in enumerate(st["near"]):
                y = xyz[on, 1]
                drop = (0.5 * y + 0.5 * clock * 0.25 + 0.27 * j) % 1.0
                rgb[on] += ((y < st["scar_y"][j]) * np.clip(1 - drop / 0.16, 0, 1) * 0.75 * alive)[:, None] * hot
    else:
        kind = s.scene % 3
        beat, k = clock % 4, int(clock // 4)
        go = np.clip((s.since % 4 if s.since < 32 else beat) / 2.6, 0, 1)
        go = 1 - (1 - go) ** 3
        if st["late"] and s.since < 32:
            # The door comes down off its hinge, and there's the gold
            fall = np.clip(s.since / 6, 0, 1) ** 2.2 * np.pi / 2
            if s.since >= 6:
                fall -= 0.10 * abs(np.sin(np.pi * (s.since - 6))) * np.exp(-(s.since - 6) / 1.5)
            q = xyz - np.array([0, -1.3, 1.3], np.float32)
            n = np.array([0, np.sin(fall), np.cos(fall)], np.float32)
            up = np.array([0, np.cos(fall), -np.sin(fall)], np.float32)
            d, high = np.abs(q @ n), q @ up
            sheet = (d < 0.13) & (high > -0.2)
            shine = 0.9 if s.since < 6 else 0.25 + 0.35 * ear.thump
            rgb += (sheet * shine)[:, None] * arc
            open_ = np.clip(s.since / 6, 0, 1)
            stack = (xyz[:, 2] < -0.95) & ((xyz[:, 1] * 2.3 + 0.15) % 1.0 < 0.55)
            step = (int(s.since) % 8 + 1) / 8 if s.since > 6 else open_
            rgb += (stack * (xyz[:, 1] < -1.35 + 2.75 * step) * (0.55 + 0.45 * ear.thump))[:, None] * gold
        elif kind == 1:
            # A blade as tall as the room walks through, and turns round at each wall
            walk = np.abs((clock / 8) % 2 - 1) * 2 - 1
            n = unit(np.cos(0.35 * k), 0.35, np.sin(0.35 * k))
            blade(st, rgb, n * walk * 1.25, n, 2.1 * f.knob["blade"], 0.10 + 0.05 * bite, arc * 0.95, 14)
            behind = np.abs(xyz @ n - walk * 1.25) - 0.10
            rgb += (np.clip(1 - behind / 0.28, 0, 1) * (behind > 0) * (0.35 + 0.65 * ear.thump))[:, None] * hot
        else:
            # Clean through: everything over the slash belongs to the piece that slides
            j = (k if s.since >= 32 else int(s.since // 4)) % 4
            a, b = POSTS[j], POSTS[(j + 1) % 4]
            n = unit(-(b - a)[0] * 0.28 + 0.1, 1.0, -(b - a)[1] * 0.28)
            off = xyz @ n
            glow = np.abs(off)
            rgb += (np.clip((0.09 + 0.05 * bite - glow) * 30, 0, 1))[:, None] * (arc * 0.6 + spark * 0.4)
            rgb += (np.clip(1 - glow / 0.30, 0, 1) * 0.6 * (0.4 + 0.6 * ear.thump))[:, None] * hot
            here = a + (b - a) * go
            block = (np.abs(xyz[:, [0, 2]] - here).max(axis=1) < 0.42) & (off > 0.16)
            stump = (np.abs(xyz[:, [0, 2]] - a).max(axis=1) < 0.36) & (off < -0.16)
            rgb += (block * 1.0)[:, None] * (arc * 0.35 + steel * 0.9)
            rgb += (stump * 0.55)[:, None] * steel
            if kind == 2:      # the other way as well: an X
                m = unit(-n[0], n[1], -n[2])
                rgb += (np.abs(xyz @ m) < 0.08)[:, None] * (spark * (0.35 + 0.65 * bite))

    rgb *= s.light * (1 - 0.35 * h.shine * (not storm))
    # The hero: the disc on the post, and its sparks
    show = s.hero_light * alive
    if show > 0.02 and not storm:
        size = (0.75 + 0.25 * level) * f.knob["blade"]
        blade(st, rgb, cut - inward * push, lean, size, 0.07 + 0.03 * bite, arc * show * (0.35 + 0.65 * max(level, bite)))
        on = st["near"][post]
        gap = np.abs((xyz[on] - cut) @ lean)
        rgb[on] += (np.clip((0.04 + 0.13 * bite - gap) * 25, 0, 1) * show)[:, None] * arc
        power = show * bite * f.knob["sparks"]
        if power > 0.05:
            rise = 0.55 * (st["aim"] - 0.45) - 0.30 * height
            along = unit(inward[0], rise, inward[2])
            n = unit(*np.cross(along, np.cross((0, 1, 0), along) + 0.25 * np.array([0, 1, 0])))
            fan(st, rgb, cut, along, n, 1.15, spark * power, hot * power)
    elif storm:
        # In the drop sparks fly off the slash itself, one flat sheet a bite, from post to post
        j = (int(clock) * 3) % 4
        x, z = POSTS[j]
        rise = 0.5 * np.sin(clock * np.pi / 4)
        along = unit(-x, rise * 1.3, -z)
        n = unit(*np.cross(along, np.cross((0, 1, 0), along)))
        power = bite * f.knob["sparks"] * 0.9 * min(1.0, s.since)
        if power > 0.05:
            fan(st, rgb, np.array([x, 0, z], np.float32), along, n, 1.2, spark * power, hot * power)
    f.light("bite", spark, 0.3 + 0.7 * bite)

"""A blue room, a window, and somebody opening the blinds on a slow morning.

The sun comes in through venetian slats: a stack of tilted, hard-sided sheets of light, seen only
where the cube's frame cuts them. Each sung note tips the next slat open, white gold, and it slides
down the room as it closes. One cold corner holds a cup of coffee: every kick warms the cup and
sends a puff of steam curling up its post and away along the ceiling.

Intro: blinds shut, one crack of light, steam. Breakdown: the blue window outline and the steam
climb while thin threads of sun drift down. Drop: the cord is pulled. The slats clatter open from
the ceiling to the floor, then louvre: on every beat light and gap swap places as the sun rocks.
Second drop: a sun disc rolls through the room, cut to ribbons by the slats. Third: two windows,
apricot one way and rose the other, white hot only where the beams cross. A long chorus moves on through
the same three every eight bars.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "MORNING", "artist": "JEV", "bpm": 130, "seconds": 180}
SWATCHES = {"room": "#1238c8", "gold": "#ff9a1f", "sun": "#ffe9b0", "rose": "#ff3f38",
            "steam": "#a9c4ff", "cup": "#d8430c"}
KNOBS = {"slats": Knob(1.0, 0.5, 1.5), "steam": Knob(1.0, 0.0, 1.5)}
PADS = {"cord": Pad("fire", "sun"), "shut": Pad("hold", "room")}
SLATS = 5    # in the blind at once
PITCH = 0.66  # metres from one slat to the next


def setup(cube):
    # The cup stands in one bottom corner. Steam goes up its post, then out along two ceiling rails.
    home = int(np.argmin(cube.corner_xyz @ np.array([1.0, 1.0, -1.0])))
    foot = np.asarray(cube.corner_xyz[home])
    x, y, z = cube.xyz.T
    off_x, off_z = np.abs(x - foot[0]), np.abs(z - foot[2])
    rise = (y - foot[1]) / 2.6
    post = np.hypot(off_x, off_z) < 0.30
    roof = (rise > 0.9) & (np.minimum(off_x, off_z) < 0.25)
    path = np.where(post, rise, np.where(roof, 0.95 + np.maximum(off_x, off_z) / 2.6, 9.0))
    curl = np.where(post, np.arctan2(z - foot[2] * 0.97, x - foot[0] * 0.97), 2.4 * (off_x > off_z))
    gap = np.linalg.norm(cube.xyz - foot, axis=1)
    # The window is the side facing the cup: four edges, never filled
    window = x > x.max() - 0.06
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "path": path.astype(np.float32), "curl": curl.astype(np.float32), "cup": gap < 0.42,
            "window": window, "open": np.zeros(SLATS), "next": 0, "slide": 0.0, "swing": 0.0,
            "yaw": 0.0, "flip": 0.0, "flipped": 0.0, "puffs": [], "cord": 99.0, "roll": 0.0, "wide": 0.0}


def blind(xyz, yaw, tilt, slide):
    """Which slat each light is on, and how far it is from that slat's middle (0 to 0.5)."""
    lean = np.sin(tilt)
    way = np.array([np.cos(yaw) * lean, np.cos(tilt), np.sin(yaw) * lean]) / PITCH
    v = xyz @ way.astype(np.float32) + np.float32(slide % SLATS)
    slat = np.floor(v)
    return slat.astype(int) % SLATS, np.abs(v - slat - 0.5)


def cut(gap, width):
    """Hard-sided slats this wide, 0 shut to 1 touching."""
    return np.clip((width / 2 - gap) * 22 + 0.5, 0, 1) * (width > 0.02)


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.cube.xyz
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, way = s.ear, 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    if f.discontinuity:
        st["puffs"].clear()
        st["open"][:] = 0
        st["cord"], st["wide"] = 99.0, 0.0
    alive = min(1.0, 4 * f.energy)
    # Verses stay shut: only a real chorus opens the blinds
    storm = float(np.clip((s.storm - 0.45) / 0.35, 0, 1)) * (1 - f.pad["shut"].held)
    calm = 1 - s.drive

    def toward(name, goal, slow):
        st[name] += (goal - st[name]) * (1 - np.exp(-beats / slow))

    if s.drop or f.pad["cord"].pressed:
        st["cord"] = 0.0
    st["cord"] = min(99.0, st["cord"] + beats)
    act = (max(s.drops, 1) - 1 + s.scene) % 3  # louvres, the sun disc, two windows
    st["slide"] += way * beats * (0.10 + 0.12 * storm)
    st["roll"] += way * beats / 8
    if ear.beat:
        st["flipped"] = 1 - st["flipped"]
    toward("flip", st["flipped"] * 0.5, 0.10)
    toward("yaw", (s.scene % 4) * 0.5 * np.pi * (storm > 0.4), 1.5)
    toward("swing", 0.42 + storm * 0.34 * np.sin(np.pi * st["roll"]), 0.5)

    # --- the blue room: the window's outline, and it dims whenever the sun is in ----------
    blue = (0.05 + 0.33 * calm) * (1 - storm) * (1 - h.shine) * alive
    rgb += c["room"] * (st["window"] * blue)[:, None]

    # --- the coffee -----------------------------------------------------------------------
    if ear.beat and s.drive > 0.4 or not st["puffs"] or st["puffs"][-1] > 2.0:
        st["puffs"] = st["puffs"][-5:] + [0.0]
    st["puffs"] = [p + beats for p in st["puffs"]]
    rgb += c["cup"] * (st["cup"] * alive * (0.22 + 0.9 * ear.thump * s.drive))[:, None]
    path = st["path"]
    strand = np.zeros(f.cube.n, np.float32)
    for age in st["puffs"]:
        head = 0.30 * age
        if head < 2.1:
            strand = np.maximum(strand, np.clip(8 * (0.10 + 0.04 * age - np.abs(path - head)), 0, 1) * min(1.0, 1.6 - head / 1.32))
    twist = np.clip(2.5 * np.sin(st["curl"] - 9 * path + 1.6 * st["roll"] * np.pi) + 1.4, 0, 1)
    rgb += c["steam"] * (strand * twist * f.knob["steam"] * alive * (1.25 - 0.5 * storm))[:, None]

    # --- the sun through the blinds -------------------------------------------------------
    slat, gap = blind(xyz, st["yaw"], st["swing"], st["slide"])
    if calm > 0.02 and storm < 0.9:  # threads of light, shut blinds leak one in every three
        thread = cut(gap, 0.09 + 0.05 * h.level) * (slat % 2 == 0)
        rgb += c["gold"] * (thread * 0.6 * (1 - h.shine) * calm * (1 - storm) * alive)[:, None]
    if storm > 0.02:
        # The cord: slats clatter open one after another, ceiling to floor
        pulled = np.clip(2.6 * st["cord"] - (1 - (xyz[:, 1] + 1.3) / 2.6) * 6, 0, 1)
        push = 0.23 + 0.08 * ear.thump
        level = storm * alive * (0.8 + 0.3 * ear.thump)
        if act == 0:
            here, off = blind(xyz, st["yaw"], st["swing"], st["slide"] + st["flip"])
            lit = cut(off, push + 0.04)
            rgb += (c["gold"] + (c["rose"] - c["gold"]) * (here % 2)[:, None]) * (lit * pulled * level)[:, None]
        elif act == 1:
            # The disc rolls round the room, and the blinds slice it
            a = np.pi * st["roll"]
            p = turned(xyz, at=(1.15 * np.cos(a), 0.55 * np.sin(1.5 * a), 1.15 * np.sin(a)))
            d = ball(p, 1.25 + 0.12 * ear.thump)
            sliced = inside(d) * cut(blind(xyz, st["yaw"], 0.0, st["slide"] * 2)[1], 0.56)
            deep = np.clip(-d / 0.8, 0, 1)[:, None]
            rgb += (c["rose"] + (c["gold"] - c["rose"]) * deep) * (sliced * pulled * level * 1.15)[:, None]
            rgb += c["sun"] * (skin(d, 0.07) * pulled * level)[:, None]
        else:
            one = cut(blind(xyz, st["yaw"], 0.75, st["slide"] + st["flip"])[1], push)
            two = cut(blind(xyz, st["yaw"] + np.pi / 2, -0.75, st["slide"] * 1.5)[1], push)
            both = one * two
            rgb += (c["gold"] * (one * 0.55)[:, None] + c["rose"] * (two * 0.55)[:, None]
                    + c["sun"] * both[:, None]) * (pulled * level)[:, None]
        # the slat that is opening right now
        edge = (pulled > 0.02) & (pulled < 0.98)
        rgb += c["sun"] * (edge * storm)[:, None]

    rgb *= (1 - 0.55 * h.shine) * s.light

    # --- the voice: each note tips the next slat down open ----------------------------------
    st["open"] *= np.exp(-beats / (0.45 + 0.4 * storm))
    if h.note:
        st["next"] = (st["next"] - 1) % SLATS
        st["open"][st["next"]] = 1.0
    if h.on:
        now = st["open"][st["next"]]
        st["open"][st["next"]] = max(now, 0.55 + 0.35 * h.level)
    wide = st["open"][slat]
    beam = np.clip((wide * 0.27 * f.knob["slats"] - gap) * 22 + 0.4, 0, 1) * (wide > 0.15)
    hot = np.clip(wide * 1.5 - 0.4, 0, 1)[:, None]
    # It covers what is behind it, so the slat keeps its hard sides in the drop too
    rgb *= (1 - 0.8 * beam * s.hero_light)[:, None]
    rgb += (c["gold"] * 0.6 + (c["sun"] * 1.15 - c["gold"] * 0.6) * hot) * (beam * alive * s.hero_light)[:, None]
    f.light("cord", c["sun"], 0.3 + 0.7 * storm)

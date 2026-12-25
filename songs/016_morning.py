"""A blue room, a window, and somebody opening the blinds on a slow morning.

The sun comes in through venetian slats: a stack of tilted, hard-sided sheets of light, seen only
where the cube's frame cuts them. Each sung note tips one slat open in white gold, high notes near the
ceiling and low ones near the floor, and nothing else in the room is that white. One cold corner holds
a cup of coffee: every kick warms the cup and steam curls up its post and away along the ceiling.

Intro: blinds shut, a blue window, one crack of light, steam. Breakdowns: a blue line draws the window
round and round while specks of dust wander in the gloom; the last one draws a second, rose window.
Drop: the cord is pulled and solid sun fills the room below one slanting line, the shadow of the wall.
Then the slats clatter in from ceiling to floor, swap with their gaps on every beat, and the slanting
line climbs as the sun gets up. Second drop: the sun itself, huge and whole, then rolling and cut to
ribbons. Third: two sheets of sun cross, apricot and rose, white only where they meet. From the second
drop on somebody walks about in it, a tall shadow. A long chorus moves through all three.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, inside, skin, slab, turned

API = 1
SONG = {"title": "MORNING", "artist": "JEV", "bpm": 130, "seconds": 180}
SWATCHES = {"room": "#1238c8", "gold": "#ff9a1f", "sun": "#ffe9b0", "rose": "#ff3f38",
            "steam": "#a9c4ff", "cup": "#d8430c"}
KNOBS = {"slats": Knob(1.0, 0.5, 1.5), "steam": Knob(1.0, 0.0, 1.5)}
PADS = {"cord": Pad("fire", "sun"), "shut": Pad("hold", "room")}
SLATS = 8    # before they repeat, more than the room can hold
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
            "window": window, "other": z > z.max() - 0.06, "dust": Walkers(cube, 6),
            "blind": (x > x.max() - 0.42) | (z > z.max() - 0.42),
            "round": (np.arctan2(y, z) / (2 * np.pi)).astype(np.float32),
            "round2": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32),
            "fall": ((y.max() - y) / np.ptp(y)).astype(np.float32), "who": 0.0, "step": 0, "open": np.zeros(SLATS), "next": 0, "slide": 0.0, "swing": 0.0,
            "yaw": 0.0, "flip": 0.0, "flipped": 0.0, "puffs": [], "cord": 99.0, "roll": 0.0}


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
        st["cord"] = 99.0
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
        st["step"] += way
    toward("flip", st["flipped"] * 0.5, 0.10)
    toward("who", st["step"] // 2, 0.25)
    toward("yaw", (s.scene % 4) * 0.5 * np.pi * (storm > 0.4), 1.5)
    toward("swing", 0.42 + storm * 0.34 * np.sin(np.pi * st["roll"]), 0.5)

    # --- the blue room: before the first chorus the window just stands there. In a breakdown a line
    # draws it, and dust wanders about. It dims whenever the voice opens a slat -------------
    quiet = calm * (1 - storm) * alive
    blue = (0.05 + 0.33 * calm) * (1 - storm) * (1 - 0.7 * h.shine) * alive
    if blue > 0.01:
        if s.drops:
            drawn = (st["roll"] - st["round"]) % 1 < 0.4
            rgb += c["room"] * (st["window"] * drawn * blue * 2.4)[:, None]
            if s.drops > 1:
                drawn = (st["roll"] + st["round2"]) % 1 < 0.4
                rgb += c["rose"] * (st["other"] * drawn * blue * 1.7)[:, None]
        else:
            rgb += c["room"] * (st["window"] * blue)[:, None]
    if s.drops and quiet > 0.02 and way:
        st["dust"].move(beats * np.array([0.21, 0.13, 0.17, 0.25, 0.11, 0.19]))
    if s.drops and quiet > 0.02:
        rgb += c["gold"] * (st["dust"].light(0.15).max(axis=1) * quiet)[:, None]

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
    rgb += c["steam"] * (strand * twist * f.knob["steam"] * alive * (1.25 - 1.0 * storm))[:, None]

    # --- the sun through the blinds -------------------------------------------------------
    slat, gap = blind(xyz, st["yaw"], st["swing"], st["slide"])
    if not s.drops and quiet > 0.02:  # shut, but one of them leaks
        rgb += c["gold"] * (cut(gap, 0.10) * (slat == 2) * 0.8 * (1 - h.shine) * quiet)[:, None]
    if storm > 0.02:
        # Pulling the cord lets the sun in whole for a beat. Then the slats clatter in, ceiling to floor
        whole = np.clip(1 + 5 * (0.9 + 1.5 * st["fall"] - st["cord"]), 0, 1)
        level = storm * alive * (0.8 + 0.3 * ear.thump)
        level = level + (1.15 * alive - level) * whole
        white = whole[:, None]
        if act == 0:
            # Below the shadow of the wall, which climbs for eight bars as the sun gets up
            up = min(1.0, (ear.beats - s._began) % 32 / 30)
            deep = 1.3 - xyz[:, 0] * np.cos(st["yaw"]) - xyz[:, 2] * np.sin(st["yaw"])
            sunny = np.clip((1.25 - (1.05 - 0.6 * up) * deep - xyz[:, 1]) / 0.05 + 0.5, 0, 1)
            here, off = blind(xyz, st["yaw"], st["swing"], st["slide"] + st["flip"])
            lit = np.maximum(cut(off, 0.36 + 0.08 * ear.thump), whole) * sunny
            tint = c["gold"] + (c["rose"] - c["gold"]) * (here % 2)[:, None]
        elif act == 1:
            # The sun rolls round the room, and the blinds slice it
            a = np.pi * st["roll"]
            d = ball(turned(xyz, at=(1.05 * np.cos(a), 0.55 * np.sin(1.5 * a), 1.05 * np.sin(a))),
                     1.42 + 0.14 * ear.thump + 0.28 * float(np.clip(2 - st["cord"], 0, 1)))
            lit = inside(d) * np.maximum(cut(blind(xyz, st["yaw"], 0.0, st["slide"] * 2)[1], 0.60), whole)
            lit = np.maximum(lit, skin(d, 0.12))
            tint = c["rose"] + (c["gold"] - c["rose"]) * np.clip(-d / 0.8, 0, 1)[:, None]
        else:
            # Two sheets lean across each other. The rose one comes through the blinds
            a = np.pi * st["roll"] / 2
            lean = 0.95 + 0.25 * np.sin(2 * a)
            half = 0.34 + 0.08 * ear.thump + 0.06 * float(np.clip(2 - st["cord"], 0, 1))
            one = inside(slab(turned(xyz, yaw=0.4 + a, pitch=lean), half))
            two = inside(slab(turned(xyz, yaw=0.4 + np.pi / 2 + a, pitch=-lean), half))
            two = two * np.maximum(cut(gap, 0.6), whole)
            lit = np.maximum(one, two)
            tint = c["gold"] + (c["rose"] - c["gold"]) * (two * (1 - one))[:, None]
            white = np.maximum(white, (one * two)[:, None])
        if s.drops > 1:  # somebody is up: a tall shadow, one step every two beats
            a = st["who"] * np.pi / 4
            lit = lit * (1 - inside(box(turned(xyz, at=(1.2 * np.cos(a), -0.2, 1.2 * np.sin(a))), 0.42, 1.0, 0.42)))
        rgb += (tint + (c["sun"] - tint) * white) * (lit * level)[:, None]

    # The voice dims the room, but not the moment the cord is pulled
    rgb *= (1 - 0.35 * h.shine * float(np.clip(st["cord"] - 2, 0, 1))) * s.light

    if f.pad["shut"].held:
        # Shut: flat blue slats hang edge to edge over the window and the side next to it, a black seam
        # between each. The rest of the room goes dark; only the cup and the voice are left
        rgb *= np.where(st["cup"], 1.0, 0.12)[:, None]
        seam = np.abs((xyz[:, 1] / (PITCH / 2)) % 1 - 0.5) < 0.40
        rgb += (c["room"] * 0.95 - rgb) * (st["blind"] & seam)[:, None]

    # --- the voice: each note tips open the slat at its own height ----------------------------------
    st["open"] *= np.exp(-beats / (0.40 + 0.2 * storm))
    if h.note:
        high = 2.0 * np.clip(h.pitch, 0, 1) - 1.0
        pick = int(np.floor(high * np.cos(st["swing"]) / PITCH + st["slide"] % SLATS)) % SLATS
        # The same note again moves over by one, so it's still seen
        st["next"] = pick if pick != st["next"] else (pick + (1 if high < 0 else -1)) % SLATS
        st["open"] *= 0.45
        st["open"][st["next"]] = 1.0
    if h.on:
        now = st["open"][st["next"]]
        st["open"][st["next"]] = max(now, 0.55 + 0.35 * h.level)
    wide = st["open"][slat]
    beam = np.clip((wide * 0.20 * f.knob["slats"] - gap) * 22 + 0.4, 0, 1) * (wide > 0.15)
    hot = np.clip(wide * 1.5 - 0.4, 0, 1)[:, None]
    # It covers what is behind it, so the slat keeps its hard sides in the drop too
    rgb *= (1 - 0.8 * beam * s.hero_light)[:, None]
    alive *= min(1.0, 0.1 + s.light) if s.togo < 1 else 1.0  # truly dark just before the cord
    rgb += (c["gold"] * 0.6 + (c["sun"] * 1.15 - c["gold"] * 0.6) * hot) * (beam * alive * s.hero_light)[:, None]
    f.light("cord", c["sun"], 0.3 + 0.7 * storm)

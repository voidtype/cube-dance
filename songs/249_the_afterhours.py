"""Five in the morning, after the club. One tired neon tube is left overhead, and somebody has taken
the glitter ball down and laid it on the floor, where it is still turning on a crooked axis.

The tube hums the bassline: each note strikes it from both electrodes, and it catches in the middle if the
note is strong enough, then cools to violet. It starts as one edge, half dead. The ball sits in a floor corner,
throwing a few hard square tiles of lamplight up the frame at a slant, because it lies on its side.
In a breakdown the tube sulks and the tiles drift, and later a door opens and dawn comes in through its blinds,
turning the lamplight coral wherever the two cross.
First drop: the tube falls off the ceiling and bursts, a round coral blast runs out from the floor, its shards
skitter away, and the tube stays lying there. Second drop: the door is flung open, one solid cold wedge, and the
tube ends up propped in a corner. Third: the ball gets up off the floor and throws two great turning sheets of
light, lamp and exit-sign green, coral where they cross, with the tube back overhead.
Between them: a neon sign bending from edge to edge, the ball rolled round the floor by the kick, the
last dancer's shadow crossing the beams, and coral and exit-sign green tubes swapping places.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, slab, turned

API = 1
SONG = {"title": "The Afterhours - Extended Mix", "artist": "Kyle Watson", "bpm": 128.0, "seconds": 318}
SWATCHES = {"coral": "#ff2f4a", "gas": "#4a1cff", "lamp": "#ffd07a", "dawn": "#3f8fe0", "exit": "#08d860"}
KNOBS = {"tube": Knob(1.0, 0, 1.4), "ball": Knob(1.0, 0, 1.4)}
PADS = {"strike": Pad("fire", "coral"), "kick ball": Pad("fire", "lamp"), "door": Pad("hold", "dawn")}
FLOOR = (5, 1, 0, 4)  # the floor corners in the order the ball rolls round them
HOMES = ((3, 7), (1, 5), (1, 3), (3, 7))  # overhead, fallen, propped in the corner, hung up again


def setup(cube):
    corner = np.asarray(cube.corner_xyz)
    pairs = [(a, a ^ d) for a in range(8) for d in (4, 2, 1) if a < a ^ d]
    tiles = cube.rng.random((14, 24)).astype(np.float32)
    return {"hero": Hero("bass", 80, 260), "score": Score(), "at": Place(cube), "shards": Walkers(cube, 9),
            "corner": corner, "tubes": {p: [0.0, 0.0] for p in pairs}, "sign": [3, 7], "tiles": tiles,
            "spin": 0.0, "roll": 0.0, "goal": 0, "ball": 0.0, "door": 0.0, "lift": 0.0, "dance": 0.0, "swap": 0, "slats": 0.0,
            "xyz": np.array(cube.xyz, np.float32), "tired": 0,
            "square": np.square(cube.xyz).sum(1, keepdims=True).astype(np.float32)}


def beams(st, at, tilt, few):
    """Square tiles of light thrown by a mirror ball at ``at``, and its own glinting skin."""
    d = st["xyz"] - np.asarray(at, np.float32)
    far = np.sqrt((d * d).sum(1)) + 1e-4
    ct, sn = np.cos(tilt), np.sin(tilt)
    up = (ct * d[:, 1] + sn * d[:, 0]) / far
    side = ct * d[:, 0] - sn * d[:, 1]
    lat = (np.arcsin(np.clip(up, -1, 1)) / np.pi + 0.5) * 13.99
    lon = (np.arctan2(d[:, 2], side) / (2 * np.pi) + st["spin"]) % 1.0 * 23.999
    i, j = lat.astype(int), lon.astype(int)
    u, v = np.abs(lat - i - 0.5), np.abs(lon - j - 0.5)
    tile = st["tiles"][i, j]
    lit = (tile < few) * np.clip((0.36 - np.maximum(u, v)) * 14, 0, 1)
    skin = (far < 0.46) * np.clip((0.42 - np.maximum(u, v)) * 14, 0, 1) * (0.25 + 0.75 * (tile < 0.4))
    return lit * (far >= 0.46), skin


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        for one in st["tubes"].values():
            one[:] = 0.0, 0.0
        st.update(door=0.0, lift=0.0, sign=[3, 7])
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    storm, calm = s.storm > 0.5, s.drive < 0.5
    act = (s.scene + s.drops - 1) % 4 if storm and s.drops else -1
    fresh = s.since < 16
    home = HOMES[min(s.drops, 3)]
    door_drop, last_dance = s.drops == 2, s.drops >= 3

    def ease(name, to, slow):  # beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the ball: still turning, whatever happens ---------------------------------
    kicked = ear.beat and storm and act == 1 or f.pad["kick ball"].pressed or s.drop
    if kicked:
        st["goal"] += 1 if ear.beats % 2 == 0 or s.drop or f.pad["kick ball"].pressed else 0
    ease("ball", st["goal"], 0.45)
    ease("lift", float(last_dance and storm and (fresh or act == 2)), 1.6)
    st["spin"] += way * beats * (0.008 + 0.014 * storm + 0.03 * ear.thump * storm)
    leg = int(np.floor(st["ball"]))
    a, b = (st["corner"][FLOOR[(leg + j) % 4]] for j in (0, 1))
    at = (a + (b - a) * (st["ball"] - leg)) * 0.86
    at = at * (1 - st["lift"])  # up off the floor to where it used to hang
    few = 0.10 + 0.05 * calm + 0.10 * storm + 0.09 * (act == 2) + 0.09 * st["lift"]
    tiles, skin = beams(st, at, 0.6 * (1 - st["lift"]) + 0.15, few)
    power = (0.42 + 0.25 * calm + 0.3 * storm) * (1 + 0.5 * ear.thump * storm)
    if s.opened < 32 and not s.drops and not calm:
        power *= 0.6  # at first you only notice the ball itself
    if act in (0, 3) and not fresh:
        power *= 0.5
    # The last dancer: a body-wide shadow that crosses the beams, stepping on the beat
    ease("dance", ear.beats * 0.085, 0.35)
    if act == 2:
        angle = np.arctan2(g.z - at[2] / 1.3, g.x - at[0] / 1.3) / (2 * np.pi)
        gap = np.abs((angle - st["dance"] + 0.5) % 1.0 - 0.5)
        body = gap < 0.10
        tiles = tiles * ~body
        rim = (np.abs(gap - 0.115) < 0.012) * (g.y < 0.6)
        rgb += c["coral"] * (rim * 0.9)[:, None]
    rgb += c["lamp"] * (skin * (0.55 + 0.45 * ear.thump) * alive * k["ball"])[:, None]

    # Risen, it throws two sheets of light that turn against each other: coral where they cross
    if last_dance and storm and (s.since < 12 or act == 2):
        turn = st["spin"] * 9
        thick = 0.30 if s.since < 1 else 0.15
        one = inside(slab(turned(st["xyz"], yaw=turn, pitch=1.05, at=at), thick), 0.012)
        two = inside(slab(turned(st["xyz"], yaw=-0.7 * turn + 1.9, pitch=-0.75, at=at), thick), 0.012)
        both = one * two
        sheet = (c["lamp"] * (one - both)[:, None] + c["exit"] * (two - both)[:, None]
                 + c["coral"] * (1.4 * both)[:, None])
        tiles = tiles * (1 - np.maximum(one, two))
        rgb += sheet * ((1.15 if s.since < 12 else 0.6) * (0.55 + 0.45 * max(ear.thump, s.since < 1)))

    # --- the door: a wedge of dawn from one post --------------------------------------
    late = s.drops >= 1 and calm and s.calm > 8
    wide = 0.13 * min(1.0, (s.calm - 8) / 48) if late else 0.0
    if door_drop and storm and (fresh or act == 3):
        wide = (0.17 if fresh else 0.09) + 0.05 * h.level
    wide = max(wide, 0.2 * f.pad["door"].held)
    ease("door", wide, 0.5 if storm else 2.0)
    if st["door"] > 0.004:
        # The door stands behind one corner, so the light spreads as it crosses the floor
        turn = np.arctan2(g.z + 1.25, g.x + 1.25) - np.pi / 4
        edge = np.abs(turn + 0.75 - st["door"] * 3.2) - st["door"] * 3.2
        flung = door_drop and s.since < 4
        wedge = inside(np.maximum(edge, g.y - (0.95 if flung else 0.55)), 0.015)
        cross = np.minimum(tiles, wedge)
        # Through the blinds: hard bars of dawn walking away from the door. Flung open, it's one solid sheet
        st["slats"] = (st["slats"] + way * beats * (0.25 if storm else 0.125)) % 1.0
        if not flung:
            away = np.hypot(g.x + 1, g.z + 1) + g.y
            wedge = wedge * ((away * 2.2 - st["slats"]) % 1.0 < 0.42)
        rim = np.clip(1 - np.abs(edge) / 0.05, 0, 1) * (g.y < 0.55)
        rgb += c["dawn"] * (wedge * (1.25 if flung else 0.5 + 0.2 * storm) + 0.5 * rim)[:, None]
        rgb += c["coral"] * (cross * 0.9 * alive)[:, None]
        tiles = tiles - cross

    rgb += c["lamp"] * (tiles * power * alive * k["ball"])[:, None]

    # --- the first drop's blast, a hard round front running out from where the tube landed
    if s.drops == 1 and s.since < 5:
        far = np.sqrt(np.square(st["xyz"] - np.array([0, -1.2, 1.2], np.float32)).sum(1))
        front = 1.45 + 0.75 * max(0.0, s.since - 0.75)
        hole = front - (1.45 if s.since < 0.75 else 0.55 * np.exp(-0.3 * s.since))
        blast = inside(np.maximum(far - front, hole - far), 0.015)
        rgb *= (1 - blast)[:, None]
        rgb += c["coral"] * (blast * 1.4 * np.exp(-0.16 * s.since))[:, None]

    # --- the first drop's broken glass --------------------------------------------------
    if s.drop:
        st["shards"].start[:] = np.array([1, 5, 1, 5, 1, 5, 1, 5, 1])
        st["shards"].along[:] = 0.02
        st["shards"].axis[:] = np.arange(9) % 3
    if s.since < 14:
        st["shards"].move(beats * (0.75 + 0.06 * np.arange(9)) * np.exp(-s.since / 5))
        dots = st["shards"].at.astype(np.float32)
        near = (st["square"] + (dots * dots).sum(1) - 2 * st["xyz"] @ dots.T).min(axis=1)
        bits = np.clip(1.5 - 1.5 * np.sqrt(np.maximum(near, 0)) / 0.24, 0, 1)
        rgb += (c["exit"] if last_dance else c["coral"]) * (bits * np.clip((14 - s.since) / 5, 0, 1) * 1.3)[:, None]
    rgb *= (1 - 0.35 * h.shine * storm) * s.light

    # --- the tube, humming the bassline ---------------------------------------------------
    tubes = st["tubes"]
    if h.note or f.pad["strike"].pressed:
        st["tired"] += 1
        fill = 0.55 + 0.45 * h.pitch if storm else (0.42, 1.0, 0.3, 0.75)[st["tired"] % 4]  # it doesn't always catch
        if act == 0:  # the sign bends on to the next edge, never straight back
            old, now = st["sign"]
            ways = [now ^ d for d in (4, 2, 1) if now ^ d != old]
            st["sign"] = [now, ways[int(f.cube.rng.integers(2))]]
            hit = [tuple(sorted(st["sign"]))]
        elif act == 3:
            st["swap"] += 1
            hit = [((3, 7), (0, 4)), ((2, 6), (1, 5))][st["swap"] % 2]
        else:
            hit = [home]
        for p in hit:
            tubes[p][:] = 1.0, fill
    if s.drop:
        for one in tubes.values():
            one[0] = 0.0
        tubes[home][:] = 1.0, 1.0
    for p, one in tubes.items():
        live = one[0]
        one[0] *= np.exp(-beats / (1.7 if act == 0 else 0.9 if act == 3 else 1.3))
        idle = 0.16 * alive if p == home and act not in (0, 3) else 0.0
        if live < 0.03 and not idle:
            continue
        idx, along = f.cube.route(*p)
        end = np.minimum(along, 1 - along) * 2  # 0 at the electrodes, 1 in the middle
        reach = one[1] * (0.35 + 0.65 * min(1.0, live * 1.4))
        glass = np.clip((reach - end) * 30 + 0.5, 0, 1)
        hot = live ** 1.5 * (0.75 + 0.35 * h.level)
        tone = c["exit"] if act == 3 and p in ((0, 4), (1, 5)) else c["coral"]
        light = tone * (glass * hot * 1.35)[:, None] + c["lamp"] * (glass * hot ** 3 * 0.25)[:, None]
        light = light + c["gas"] * (glass * (1 - hot.clip(0, 1)) * live ** 0.5 * 0.55)[:, None]
        light = light + c["gas"] * ((end < 0.32) * idle * 2.5)[:, None]  # the electrodes never quite go out
        rgb[idx] = rgb[idx] * (1 - glass * min(1.0, 2 * live))[:, None] + light * (k["tube"] * s.hero_light)
    # In the last beat before a drop it comes loose and falls down the wall
    if s.togo < 1 and calm and not s.drops:
        high = 1 - 2 * (1 - s.togo) ** 2
        rgb += c["coral"] * ((np.abs(g.y - high) < 0.07) * (g.z > 0.8) * 1.2)[:, None]
    f.light("strike", c["coral"], 0.2 + 0.8 * h.level)

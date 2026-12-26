"""A pilgrim's staff walks round the cube. It is one tall amber stick, foot on the floor edge and head
on the top edge, and every sung note plants it one stride further on with a tap. Each tap leaves a
cairn, three stones with gaps between. In the breakdown there's only the staff, its stones and a few
cold stars. At the drop the cairns light in the order they were laid, and each one throws the staff's
shadow across the cube and long up the posts behind: one post from a corner cairn, two from a cairn
halfway along. Later the stones stack into towers, and in the second drop a second pilgrim walks opposite.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Journeyman Remix", "artist": "Brookes Brothers/Chrom3/Journeyman", "bpm": 128, "seconds": 344}
SWATCHES = {"amber": "#ff9a1c", "ember": "#e03a00", "flame": "#ffe2a0", "shadow": "#2a18ff", "dusk": "#d4105e"}
STATIONS = 8  # places to plant it: each corner, and halfway between


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Once round the square, 0 to 4, a whole number at each post
    side = np.where(np.abs(x) >= np.abs(z), np.where(x < 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [(z + 1) / 2, (x + 1) / 2, (1 - z) / 2, (1 - x) / 2])
    u = (side + along) % 4
    y = at.y
    floor, top = y < -0.86, y > 0.86
    spots, stones, shade, pools = [], [], [], []
    for k in range(STATIONS):
        w = k / 2
        leg, part = int(w), w % 1
        px, pz = [(-1, 2 * part - 1), (2 * part - 1, 1), (1, 1 - 2 * part), (1 - 2 * part, -1)][leg]
        spots.append((px, pz))
        gap = np.abs((u - w + 2) % 4 - 2)
        if k % 2 == 0:  # up the foot of the post
            pile = (gap < 0.09) * ((y < -0.86) * 1.0 + (np.abs(y + 0.66) < 0.075) + (np.abs(y + 0.44) < 0.045))
        else:
            pile = floor * ((gap < 0.07) * 1.0 + (np.abs(gap - 0.15) < 0.03) + (np.abs(gap - 0.235) < 0.016))
        stones.append(np.clip(pile, 0, 1).astype(np.float32))
        # The shadow: everything behind a stick in the middle, seen from this cairn
        dx, dz = x - px, z - pz
        turn = np.arctan2(dz * -px - dx * -pz, dx * -px + dz * -pz)
        lean = 0.0 if k % 2 == 0 else np.arctan(0.5)
        far = np.hypot(dx, dz) > 1.25 * np.hypot(px, pz)
        shade.append((far & (np.abs(np.abs(turn) - lean) < 0.085)).astype(np.float32))
        pools.append((np.sqrt(dx * dx + dz * dz + (y + 1) ** 2)).astype(np.float32))
    level = (y + 1) / 2
    return {
        "hero": Hero("voice", 260, 1300), "score": Score(), "u": u.astype(np.float32), "h": level.astype(np.float32),
        "floor": floor, "top": top, "post": at.post | at.corner, "gap4": np.abs((u + 0.5) % 1 - 0.5),
        "stones": np.array(stones), "shade": np.array(shade), "pools": np.array(pools),
        "star": (at.grain > 0.985) & (y > 0.2), "grain": at.grain,
        "foot": 0.0, "head": 0.0, "speed": 0.0, "goal": 0.0, "walked": 9.0, "tap": 0.0, "laid": [],
        "lit": np.zeros(STATIONS), "casts": [], "turn": 0, "half": 0.0, "tower": 0.0,
    }


def staff(g, foot, head, wide):
    """The stick, wherever the frame crosses it. Upright at a corner it's the whole post."""
    line = foot + (head - foot) * g["h"]
    off = np.abs((g["u"] - line + 2) % 4 - 2)
    return np.clip((wide - off) / 0.015, 0, 1)


def render(f, rgb):
    g, c = f.state, f.colour
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        g["laid"], g["casts"] = [], []
        g["lit"][:] = 0
    alive = min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    storm = s.storm

    # --- the walk ---------------------------------------------------------------
    g["walked"] += beats
    stride = h.note and g["walked"] > 0.9 or ear.beat and s.drive > 0.4 and g["walked"] > 1.9 or g["walked"] > 3.9
    if stride and alive > 0.2 and not f.freeze:
        g["walked"], g["tap"] = 0.0, 1.0
        g["goal"] += 0.5 * way
        k = int(round(g["goal"] * 2)) % STATIONS
        g["laid"] = [j for j in g["laid"] if j != k][-7:] + [k]
        g["lit"][k] = max(g["lit"][k], 0.7)
    # The foot is there on the note. The head swings after it and settles upright.
    g["foot"] += (g["goal"] - g["foot"]) * (1 - np.exp(-beats / 0.07))
    for _ in range(2):
        pull = 34 * (g["goal"] - g["head"]) - 6.5 * g["speed"]
        g["speed"] += pull * min(beats, 0.12) / 2
        g["head"] += g["speed"] * min(beats, 0.12) / 2
    if abs(g["goal"] - g["head"]) > 3:
        g["head"], g["speed"] = g["goal"], 0.0
    g["tap"] *= np.exp(-beats / 0.5)
    g["lit"] *= np.exp(-beats / 0.9)

    # --- the cairns light in the order they were laid ---------------------------
    order = g["laid"] or [0, 1, 2, 3, 4, 5, 6, 7]
    scene = (s.scene + (s.drops > 1) * 2) % 4
    g["half"] += beats
    pace = 0.45 if s.since < 4 else 0.9
    due = (ear.beat or s.since < 4 and g["half"] > 0.5) and g["half"] >= pace
    if s.drop:
        g["turn"], due = 0, True
        g["casts"] = []
    if due and storm > 0.35:
        g["half"] = 0.0
        if scene != 2 or g["turn"] % 2 == 0:
            k = order[g["turn"] % len(order)] if scene != 3 else (3 * g["turn"]) % STATIONS
            g["casts"] = g["casts"][-2:] + [[k, 0.0]]
            g["lit"][k] = 1.0
            if s.drops > 1 and scene != 1:
                g["lit"][(k + 4) % STATIONS] = 1.0
                g["casts"].append([(k + 4) % STATIONS, 0.0])
        g["turn"] += 1
    ink = np.zeros(f.cube.n, np.float32)
    rim = np.zeros(f.cube.n, np.float32)
    for one in g["casts"]:
        one[1] += beats
        front = 1.15 * min(1.0, one[1] / 0.42) ** 0.7
        hold = np.clip((1.5 - one[1]) / 0.6, 0, 1)
        if hold > 0:
            part = g["shade"][one[0]]
            ink = np.maximum(ink, part * (g["h"] < front) * hold)
            rim = np.maximum(rim, part * (np.abs(g["h"] - front) < 0.05) * (one[1] < 0.9))
    g["casts"] = [one for one in g["casts"] if one[1] < 1.5]
    if storm > 0.02:
        tone = c["shadow"] if s.drops < 2 else c["dusk"]
        rgb += tone * (ink * 1.15 * storm)[:, None]
        rgb += c["amber"] * (rim * storm)[:, None]
        # Each lit cairn is a fire on the floor, with a hard edge to its light
        glow = np.zeros(f.cube.n, np.float32)
        for k in np.flatnonzero(g["lit"] > 0.08):
            reach = 0.35 + 0.65 * g["lit"][k]
            glow = np.maximum(glow, (g["pools"][k] < reach) * g["lit"][k] * (1 - 0.6 * g["pools"][k] / reach))
        rgb += c["ember"] * (glow * storm * 1.1)[:, None]

    # Stones left behind. Faint until something wakes them.
    seen = np.zeros(STATIONS)
    for n, k in enumerate(reversed(g["laid"])):
        seen[k] = 0.42 - 0.03 * n
    if storm > 0.3:
        seen = np.maximum(seen, 0.35 * storm)
    pile = (seen * (0.6 + 0.4 * ear.thump * s.drive) + 0.9 * g["lit"]) @ g["stones"]
    rgb += (c["amber"] * alive) * pile[:, None]

    # Eight bars of towers: a stone on every post for each beat, down again when they're full
    towers = storm > 0.3 and scene == 2
    g["tower"] += (float(towers) - g["tower"]) * (1 - np.exp(-beats / 0.4))
    if g["tower"] > 0.02:
        n = (ear.beats - s._began) % 16
        tall = (n if n < 8 else 15 - n) + 1
        row = g["h"] * 8
        brick = g["post"] * (g["gap4"] < 0.09) * (row < tall) * (row % 1 < 0.62)
        newest = brick * (row > tall - 1)
        rgb += (c["ember"] * 0.75) * (brick * g["tower"])[:, None]
        rgb += c["flame"] * (newest * g["tower"] * (0.3 + 0.7 * ear.thump))[:, None]

    # Night: a few cold stars over the road
    calm = (1 - s.drive) * alive
    if calm > 0.05:
        wink = np.square(np.sin(f.t * (0.5 + 40 * (1 - g["grain"][g["star"]])) + 900 * g["grain"][g["star"]]))
        rgb[g["star"]] += c["shadow"] * (wink * calm)[:, None] + 0.25 * (wink * calm)[:, None]
    rgb *= s.light

    # --- the staff itself ----------------------------------------------------------
    sing = 0.6 + 0.3 * h.level + 0.55 * g["tap"]
    wide = 0.062 * f.size
    stick = staff(g, g["foot"], g["head"], wide)
    if s.drops > 1 or storm > 0.3 and scene == 1:  # the second pilgrim
        stick = np.maximum(stick, staff(g, g["foot"] + 2, g["head"] + 2, wide))
    tip = stick * (g["h"] > 0.86) * g["tap"]
    keep = 1 - stick
    rgb *= keep[:, None]
    rgb += (c["amber"] + (c["flame"] - c["amber"]) * g["tap"]) * (stick * sing * alive * s.hero_light)[:, None]
    rgb += c["flame"] * (tip * 0.5 * alive * s.hero_light)[:, None]

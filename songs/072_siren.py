"""A lighthouse on one corner of the cube, and something singing on the corner furthest from it.

The song (hero): every note leaves the siren's corner as a hard coral shell, and a held one
goes on sending them, so a phrase crosses the frame as a set of arcs with black between them. The light:
a cream blade turns about the lighthouse post, steady as a real lamp, and goes gold where it cuts
the song. The sea: a black swell, teal only where it breaks over the bottom rails, heaving on the kick.

Intro: the lamp sweeps an empty sea and her voice barely gets off the rocks. Breakdown: the lamp goes out and she sings alone over
a flat calm, and a cold blue echo comes back from the empty lighthouse. Before each drop the tide
draws out, down to one black beat. First drop: she bursts from the rocks, the song turns round and
pulls inward, and small boats run along the edges to her. Second drop: she has taken the lighthouse,
and the sea stands overhead and capsizes. Third: both corners open their mouths, two songs collide
between them, and from there on it's a duet, gold against coral.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "Siren", "artist": "Hugh Hardie/Pola & Bryson", "bpm": 132, "seconds": 312}
SWATCHES = {"coral": "#ff3a2e", "rose": "#ff4668", "lamp": "#ffe2a0", "gold": "#ffb52e",
            "sea": "#008f86", "deep": "#04306a"}
KNOBS = {"song": Knob(1.0, 0, 1.5), "lamp": Knob(1.0, 0, 1.5), "swell": Knob(1.0, 0, 2)}
PADS = {"call": Pad("fire", "coral"), "lamp out": Pad("hold", "lamp")}

STEP, LONG = 0.04, 128  # the song is remembered every 4 cm of its way out, for about 5 m
TAU = 2 * np.pi


def setup(cube):
    corner = np.asarray(cube.corner_xyz)
    pick = lambda x, y, z: corner[(corner * [x, y, z]).sum(axis=1).argmax()]
    rocks, tower = pick(1, -1, 1), pick(-1, 1, -1)
    ends = []
    for home in (rocks, tower):
        off = cube.xyz - home
        ends.append({
            "home": home, "far": np.linalg.norm(off, axis=1).astype(np.float32),
            # the bearing from this corner's post, 0 and 1 along its two sides
            "bearing": (np.arctan2(np.abs(off[:, 2]), np.abs(off[:, 0])) / (np.pi / 2)).astype(np.float32),
            "mast": np.hypot(off[:, 0], off[:, 2]) < 0.17,
            "room": np.linalg.norm(off, axis=1) < 0.42})
    # Boats: each has a way of three edges that ends at the siren, one set for each home
    ways = []
    for home in (rocks, tower):
        other = -home
        for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
            points = [other.copy()]
            for axis in order:
                step = points[-1].copy()
                step[axis] = home[axis]
                points.append(step)
            ways.append(points)
    odd = np.array([0.8, 0.36, 0.48])  # a slanted ruler, to find the few lights near a boat quickly
    return {"odd": odd, "side": (cube.xyz @ odd).astype(np.float32), "hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube), "ends": ends,
            "ways": np.array(ways).reshape(2, 6, 4, 3), "song": np.zeros(LONG, np.float32), "out": 0.0,
            "turn": 0.0, "swell": 0.0, "roll": 0.0, "heave": 0.0, "lamp": 1.0, "pull": 0.0, "sail": 0.0,
            "call": 99.0, "held": 9.0, "wide": 0.0, "loud": 0.0, "carry": 1.5}


def render(f, rgb):
    q, c, k, xyz = f.state, f.colour, f.knob, f.cube.xyz
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["song"][:] = 0
        q["call"] = 99.0
    alive = min(1.0, 4 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1

    def ease(name, to, up, down=None):  # times in beats
        q[name] += (to - q[name]) * (1 - np.exp(-beats / (up if to > q[name] else down or up)))

    swapped = s.drops > 0 and s.drops % 2 == 0
    siren, light = q["ends"][int(swapped)], q["ends"][int(not swapped)]
    scene = s.scene % 3 if s.storm > 0.4 else -1
    act = (s.drops - 1) % 3 if s.drops else 0  # she bursts out, the sea capsizes, the duet
    if scene >= 0:
        scene = ((0, 1, 2), (2, 1, 0), (1, 2, 0))[act][scene]
    calm = float(np.clip((s.calm - 2) / 4, 0, 1))
    # Before a drop the tide goes out: 1 is full sea, 0 is bare rock, and the last beat is black
    tide = float(np.clip((s.togo - 2) / 20, 0, 1)) if not s.drop else 1.0
    hush = 0.0 if s.togo < 1.3 and not s.drop else 1.0
    if s.drop or f.pad["call"].pressed:
        q["call"] = 0.0
        q["song"][:] = 0  # one breath of nothing, then her
    q["call"] += beats

    # --- the song, written down as it leaves her ------------------------------------
    # One shell for each note, wide for a low one and narrow for a high one. A note she holds
    # goes on sending them, a beat and a half apart, like a real siren.
    q["held"] += beats
    if h.note or h.on and q["held"] >= 1.5:
        if q["held"] > 0.6:
            q["held"], q["wide"] = 0.0, 0.26 - 0.12 * h.pitch
            q["loud"] = 1.0 if h.note else 0.7
    sung = q["loud"] if q["held"] < q["wide"] else 0.0
    q["out"] += beats * (0.9 if calm > 0.5 else 1.4 + 0.6 * s.storm) / STEP
    n = int(q["out"])
    q["out"] -= n
    if n:
        n = min(n, LONG)
        q["song"][n:] = q["song"][:-n].copy()
        q["song"][:n] = sung
    ease("pull", float(scene == 1), 0.6)
    far = siren["far"]
    if q["pull"] > 0.5:  # the undertow: the song is heard out there, and drawn in to her
        far = 4.6 - far
    # Far off at first: her voice only reaches a little way, and further as the beat settles in
    ease("carry", 5.0 if s.drops or calm > 0.5 and s.opened > 8 else 1.3 + 2.0 * min(1.0, s.opened / 32), 4.0)
    reaches = min(q["carry"], 1.1 + 3.9 * tide)
    turning = abs(2 * q["pull"] - 1)
    song = q["song"][np.clip(far / STEP - q["out"], 0, LONG - 1).astype(int)]
    song = song * np.clip((reaches - siren["far"]) / 0.05, 0, 1) * np.clip(1.15 - far / 5.5, 0, 1) * turning
    # The other voice: a late echo off the empty tower in a calm, a partner after the third drop
    duet = s.storm * float(act == 2 and s.drops > 0)
    answer = None
    if calm > 0.02 or duet > 0.05:
        there = light["far"] if duet > 0.05 or q["pull"] <= 0.5 else 4.6 - light["far"]
        late = 0.0 if duet > 0.05 else 1.3
        answer = q["song"][np.clip((there + late) / STEP - q["out"], 0, LONG - 1).astype(int)]
        answer = answer * np.clip(((2.75 if duet > 0.05 else 2.3) - light["far"]) / 0.05, 0, 1) * max(calm, duet)

    # --- the sea ---------------------------------------------------------------------
    q["swell"] += way * beats * 0.10 * k["swell"]
    if ear.beat:
        q["heave"] = 1.0
    q["heave"] *= np.exp(-beats / 0.5)
    capsized = scene == 2
    if capsized:
        q["roll"] += way * beats / 16
        p = turned(xyz, yaw=np.pi / 4, roll=TAU * q["roll"])
        top = p[:, 1]
        crest = skin(top, 0.13 + 0.10 * q["heave"])
        wake = skin(top + 0.42, 0.07) + skin(top + 0.75, 0.05)
        rgb += c["sea"] * (crest * (0.75 + 0.5 * q["heave"])).astype(np.float32)[:, None]
        rgb += c["deep"] * (wake * 0.9).astype(np.float32)[:, None]
    else:
        q["roll"] = 0.0
        tall = 0.12 + 0.16 * s.drive + 0.12 * s.storm
        wave = np.sin(2.2 * g.x + 1.4 * g.z - TAU * q["swell"]) + 0.6 * np.sin(3.1 * g.z - 1.7 * g.x - TAU * 1.6 * q["swell"])
        lean = 0.35 * s.storm * (xyz @ siren["home"]) / 3.4  # she tips the sea toward her
        level = -1.36 + tall * wave + 0.12 * q["heave"] * s.drive + lean * 0.4
        depth = level - xyz[:, 1]
        under = np.clip(depth / 0.03, 0, 1)
        rgb += c["sea"] * (under * np.clip(1 - depth / 0.35, 0, 1) * alive * (0.38 + 0.5 * q["heave"] * s.drive)).astype(np.float32)[:, None]

    # --- the lamp ----------------------------------------------------------------------
    ease("lamp", (1 - calm) * (1 - f.pad["lamp out"].held), 1.5, 3.0)
    q["turn"] += way * beats / 4  # it passes once a bar and is away for half of it
    bearing = (q["turn"] % 1.0) * 2 - 0.3
    lamp = q["lamp"] * k["lamp"] * alive * (1 - f.pad["lamp out"].held)
    wide = 0.055 + 0.035 * s.storm
    blade = np.clip((wide - np.abs(light["bearing"] - bearing)) / 0.015, 0, 1)
    tail = light["bearing"] - bearing  # what it has just left cools down behind it
    after = np.where(tail < 0, np.exp(tail / 0.05), 0) * 0.2
    away = ~light["mast"]
    beam = c["rose"] * 0.9 + c["coral"] * 0.1 if swapped else c["lamp"]
    quiet = 1 - 0.45 * h.shine
    rgb += beam * ((blade + after) * away * lamp * quiet).astype(np.float32)[:, None]
    facing = max(0.0, 1 - abs(bearing - 0.5) / 0.8)
    rgb += beam * (light["room"] * lamp * (0.12 + 0.75 * facing)).astype(np.float32)[:, None]

    if duet > 0.05:  # she has a light of her own now, turning while his is away
        hers = ((q["turn"] + 0.5) % 1.0) * 2 - 0.3
        blade_2 = np.clip((wide - np.abs(siren["bearing"] - hers)) / 0.015, 0, 1) * ~siren["mast"]
        rgb += c["coral"] * (blade_2 * duet * lamp * quiet).astype(np.float32)[:, None]

    # --- boats, on their way to the wrong side of the rocks -------------------------------
    if scene in (0, 1):
        q["sail"] += beats / 12
        ways = q["ways"][int(swapped)]
        for i in range(6 if scene else 3):
            u = (q["sail"] + i / (6 if scene else 3)) % 1.0
            u = 3 * u ** 1.5  # faster the nearer they get
            j = min(2, int(u))
            at = ways[i][j] + (ways[i][j + 1] - ways[i][j]) * (u - j)
            hull = np.flatnonzero(np.abs(q["side"] - at @ q["odd"]) < 0.15)
            gap = np.linalg.norm(xyz[hull] - at, axis=1)
            rgb[hull] += c["lamp"] * (np.clip((0.15 - gap) / 0.03, 0, 1) * (0.6 + 0.4 * q["heave"])).astype(np.float32)[:, None]

    rgb *= s.light * (0.3 + 0.7 * tide) * hush

    # --- the drop: she opens her mouth -----------------------------------------------------
    b = q["call"]
    if b < 7:
        near, over = siren["far"], light["far"]
        rgb *= min(1.0, b / 6) ** 2
        gone = np.exp(-max(0.0, b - 1.2) / 1.3)
        cool = max(0.0, 1 - b / 1.2)  # it opens lamp-white, and the white shrinks back into her throat

        def open_up(depth, reach, tone):  # a hard solid with a lamp-white heart
            body = np.clip((reach - depth) / 0.03, 0, 1).astype(np.float32)
            heart = np.clip((reach * cool - depth) / 0.03, 0, 1).astype(np.float32)
            rgb[:] += c[tone] * (1.1 * body * (1 - heart))[:, None] + c["lamp"] * (1.1 * heart)[:, None]

        def ring(depth, r):
            return np.clip((0.20 - np.abs(depth - r)) / 0.03, 0, 1).astype(np.float32)

        if act == 0:  # she bursts from her corner, all three edges, and two shells tear off it
            open_up(near, 2.68 * gone, "coral")
            for late, tone in ((0.0, "lamp"), (2.0, "gold")):
                if b >= late:
                    rgb += c[tone] * ring(near, 2.8 * min(1.0, 1 - late / 3) + (b - late) * 1.1)[:, None]
        elif act == 1:  # the sea stands overhead, then rolls right over and drains away
            roll = np.pi * float(np.clip((b - 0.8) / 2.6, 0, 1)) ** 1.5
            up = np.cos(roll) * xyz[:, 1] + np.sin(roll) * (xyz[:, 0] - xyz[:, 2]) * 0.71
            line = 0.45 + 0.35 * max(0.0, b - 3)
            open_up(1.4 - up, 1.4 - line, "coral")
            rgb += c["lamp"] * np.clip((0.09 - np.abs(up - line + 0.12)) / 0.02, 0, 1).astype(np.float32)[:, None]
            rgb += c["sea"] * np.clip((0.06 - np.abs(up - line + 0.55)) / 0.02, 0, 1).astype(np.float32)[:, None]
        else:  # two mouths, and what they sing collides halfway on the second beat
            open_up(near, 2.1 * np.exp(-max(0.0, b - 0.6) / 0.6), "coral")
            open_up(over, 2.1 * np.exp(-max(0.0, b - 0.6) / 0.6), "gold")
            r = 2.3 + 0.6 * b
            hers, his = ring(near, r), ring(over, r)
            rgb += c["coral"] * hers[:, None] + c["gold"] * his[:, None]
            rgb += c["lamp"] * (hers * his)[:, None]

    # --- lamp out: the flame is gone at once, and the dead tower stands cold blue in the dark ---
    if f.pad["lamp out"].held:
        rgb[light["mast"] | (light["far"] < 0.75)] = c["deep"] * 1.7

    # --- her, last ---------------------------------------------------------------------------
    glow = s.hero_light * k["song"] * hush
    cut = np.clip(blade * away * lamp * 1.2, 0, 1) * (song > 0.05)
    rgb *= (1 - 0.8 * np.clip(song * glow, 0, 1)).astype(np.float32)[:, None]
    warm = np.clip(siren["far"] / 4.5, 0, 1).astype(np.float32)[:, None]
    skin_tone = c["coral"] * (1 - warm) + c["rose"] * warm
    rgb += skin_tone * (song * 1.1 * glow).astype(np.float32)[:, None]
    if answer is not None:
        tone = c["gold"] if duet > 0.05 else c["deep"] * 0.8
        rgb += tone * (answer * (1 - song) * glow).astype(np.float32)[:, None]
        rgb += c["lamp"] * (answer * song * glow).astype(np.float32)[:, None]  # where they meet
    rgb += c["gold"] * (cut * 0.9 * glow).astype(np.float32)[:, None]
    # she sits on her own corner, and climbs the post with the tune
    reach = 0.30 + 0.9 * h.pitch
    body = np.clip((reach - np.abs(xyz[:, 1] - siren["home"][1])) / 0.03, 0, 1) * siren["mast"]
    rgb += (c["coral"] * 0.75 + c["gold"] * 0.25) * (body * (0.10 * alive + h.shine * (0.5 + 0.5 * h.level)) * glow).astype(np.float32)[:, None]
    f.light("call", c["coral"], 0.3 + 0.7 * h.level)

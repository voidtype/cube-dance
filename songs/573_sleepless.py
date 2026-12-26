"""Three in the morning, staring at the ceiling. Only the top ring is lit: one thin ice-blue line that lies
along the truss and rolls over on itself, round the beam, each time the voice turns. A dim lilac dot counts
the time round the ring. At the drop the bed falls away: the line plunges down all four posts and hangs just
above the floor as swollen lilac waves that breathe in between the kicks, with the voice as a white crest
running round them. Later the swell hangs from the ceiling instead, and at last from both, meeting on the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sleepless", "artist": "Flume/Jezzabell Doran", "bpm": 175, "seconds": 209}
SWATCHES = {"ice": "#6fcbff", "lilac": "#a964ff", "deep": "#3a1fae", "pale": "#e6f4ff"}
PI = np.pi


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    u = np.choose(side, [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2, 3 + (z + 1) / 2]).astype(np.float32)
    top = np.flatnonzero(cube.xyz[:, 1] > 0.96)
    out = np.maximum(np.abs(cube.xyz[top, 0]), np.abs(cube.xyz[top, 2])) - 1.15
    posts = [np.flatnonzero((g.quarter == q) & (np.abs(x) > 0.7) & (np.abs(z) > 0.7)) for q in range(4)]
    return {"hero": Hero("voice"), "score": Score(), "at": g, "u": u, "top": top, "posts": posts,
            "turn": np.arctan2(cube.xyz[top, 1] - 1.15, out).astype(np.float32),
            "roll": 0.0, "head": 0.0, "tail": 0.0, "toss": 0.0, "lie": 0.3, "way": 1, "tick": 0.0, "count": 0,
            "falls": [], "crests": [], "sea": 0.0, "bar": -1, "deep": 0.0}


def wrap(a, size):
    return (a + size / 2) % size - size / 2


def sleeper(s, f, rgb, bright, clock):
    """The line in bed: one strip of the beam at a time, twisted between its head and its feet."""
    c, idx, u = f.colour, s["top"], s["u"][s["top"]]
    du = wrap(u - s["lie"], 4.0)
    along = np.clip(du / 2.9 + 0.5, 0, 1)
    angle = s["head"] + (s["tail"] - s["head"]) * along + 0.45 * np.sin(5 * along + s["toss"])
    # a back and a front, half a turn apart, so there's always one to see
    line = np.abs(wrap(s["turn"] - angle, PI)) < 0.43
    body = np.abs(du) < 1.45
    rgb[idx] += c["ice"] * (line * body * bright)[:, None] + c["deep"] * (line * ~body * 0.6 * min(1.0, bright))[:, None]
    face = np.abs(wrap(u - s["lie"] + 1.45 - 0.09, 4.0)) < 0.09  # the head, wide awake
    rgb[idx] += c["pale"] * (face * line * bright)[:, None]
    dot = np.abs(wrap(u - (s["count"] % 16) / 4 - 0.125, 4.0)) < 0.05
    rgb[idx] += c["lilac"] * (dot * clock)[:, None]


def swell(s, f, rgb, height, lift, bright, crest):
    """Waves as contour lines, stacked under a clear crest. ``height`` is 0 at the bed they hang from."""
    c, u = f.colour, s["u"]
    near = np.flatnonzero(height < 0.62)
    u, height = u[near], height[near]
    w = 0.21 + 0.11 * np.sin(PI * u + s["sea"]) + 0.07 * np.sin(1.5 * PI * u - 1.7 * s["sea"])
    for age, at, size in s["crests"]:
        gap = np.abs(np.abs(wrap(u - at, 4.0)) - age * 0.8)
        w = w + 0.26 * size * np.clip(1 - gap / 0.42, 0, 1) * np.clip(2.5 - age, 0, 1)
    depth = w * lift - height
    under = depth > 0
    lines = (depth / 0.085) % 1.0 < 0.5
    fade = np.clip(1 - depth / 0.36, 0.25, 1)
    rgb[near] += c["lilac"] * (under * lines * fade * bright)[:, None] + c["deep"] * (under * ~lines * 0.45 * bright)[:, None]
    edge = np.abs(depth) < 0.022
    rgb[near] += (c["ice"] * (0.8 * bright) + c["pale"] * crest) * edge[:, None]


def render(f, rgb):
    s, c = f.state, f.colour
    h, g = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["falls"], s["crests"] = [], []
    alive = min(1.0, 3 * f.energy)
    s["tick"] = 1.0 if ear.beat else s["tick"] * np.exp(-beats / 0.45)
    s["count"] += ear.beat
    storm = sc.storm if sc.since < 900 else 0.0
    if h.note:  # turn over, one way and then back a bit further
        s["way"] = -s["way"]
        s["roll"] += s["way"] * (PI * (0.55 + 0.5 * h.pitch)) + 0.35
        s["lie"] += 0.22 * s["way"] + 0.05
        s["crests"] = s["crests"][-3:] + [[0.0, (s["count"] * 0.75) % 4, 0.7 + 0.3 * h.level]]
    s["crests"] = [[a + beats, u, z] for a, u, z in s["crests"] if a < 2.5]
    s["head"] += (s["roll"] - s["head"]) * (1 - np.exp(-beats / 0.35))
    s["tail"] += (s["roll"] - s["tail"]) * (1 - np.exp(-beats / 1.5))  # the feet follow late, so it twists
    s["toss"] += beats * 0.35
    s["sea"] += beats * 0.30

    if sc.drop:
        s["falls"] = [[0.25, q, 1.15] for q in range(4)]
        s["bar"] = 0
    act = (sc.scene + sc.drops - 1) % 4
    if storm > 0.6:
        bar = int(sc.since // 4)
        if bar != s["bar"]:  # sinking again, one post at a time
            s["bar"] = bar
            s["falls"].append([0.0, (bar * 3) % 4, 0.8])
            if act == 1:
                s["falls"].append([0.0, (bar * 3 + 2) % 4, 0.8])
    s["falls"] = [[a + beats, q, z] for a, q, z in s["falls"] if a < 3]

    # --- in bed, on the ceiling
    bed = (1 - storm) if sc.since > 8 else 0.0
    if bed > 0.02:
        near = max(0.0, 1 - sc.togo / 8)  # awake: before a drop the line shivers brighter while the rest goes
        sleeper(s, f, rgb, alive * bed * (0.50 + 0.55 * h.level + 0.2 * near) * sc.hero_light, 0.8 * alive * bed * sc.light * (0.5 + 0.5 * s["tick"]))
    # --- the fall: hard bars of light dropping down the posts, stretched by the speed
    for age, q, size in s["falls"]:
        idx = s["posts"][q]
        y = g.up[idx]
        front = 1.0 - 0.30 * age - 0.42 * age**2
        tail = min(1.0, front + 0.16 + 0.42 * age)
        on = (y > front) & (y < tail)
        lead = (y > front) & (y < front + 0.07)
        gone = np.clip((3 - age) / 1.2, 0, 1)
        rgb[idx] += c["ice"] * (on * size * gone * (0.45 + 0.75 * np.clip(1 - (y - front) / 0.4, 0, 1)))[:, None]
        rgb[idx] += c["pale"] * (lead * size * gone)[:, None]
    # --- the swell
    if storm > 0.02:
        arrive = np.clip((sc.since - 0.4) / 1.4, 0, 1)
        lift = storm * arrive * (0.80 + 0.55 * (1 - s["tick"]) * (0.5 + 0.5 * ear.rumble) + 0.35 * np.exp(-max(0.0, sc.since - 1.4) / 3))
        lit = alive * storm * arrive * 1.25
        crest = (0.35 + 1.0 * h.level) * arrive
        if act in (0, 1, 3):
            swell(s, f, rgb, g.up, lift, lit, crest)
        if act in (2, 3):
            swell(s, f, rgb, 1 - g.up, lift * (1.35 if act == 2 else 1.1), lit, crest)
        if act == 2:  # and the line lies on the floor under it, looking up
            low = g.up < 0.045
            du = wrap(s["u"] - s["lie"], 4.0)
            rgb += c["ice"] * (low * (np.abs(du) < 0.9) * lit * 0.8)[:, None]
        if act == 1:  # what's left of the line keeps climbing back to bed
            climb = (sc.since % 8) / 8
            for q in (0, 2):
                idx = s["posts"][q]
                rgb[idx] += c["pale"] * ((np.abs(g.up[idx] - 0.3 - 0.7 * climb) < 0.035) * lit)[:, None]
    if storm > 0.6:
        rgb *= max(sc.light, 0.25)

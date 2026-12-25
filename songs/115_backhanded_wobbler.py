"""A lime jelly on a plate, backhanded from behind. The bass is the wobble: each growl enters at the
back square and is carried forwards through the block by a delay, so the jelly's domed slices fatten, bunch
up and lean from back to front, the top swaying further than the bottom because it's stuck to a plate.

The hand: a white-hot bar swipes across the back square on each snare and leaves a raspberry print.
Intro: one edge of jelly, then a diagonal pair, twitching when poked. Breakdown: the jelly comes off
its plate and floats as one soft bubble, only its skin showing where it cuts the frame, with a raspberry
pip circling in it that turns white where it touches the skin. Every growl also shakes loose one bead, which
runs along an edge from back to front.
Each drop is a slap from a new side, and the whole jelly splats, solid and hard-edged, against
the far one before it springs back: 1 forwards onto the front square, 2 torn down the middle into a lime
half thrown up and a raspberry half thrown down, 3 flattened onto the plate from above, 4 forwards again, in quarters.
The scenes swap between slices, a bubble squashing flat and fat, two tongues
on opposite edges, one shooting out as the other draws back, and,
from the third drop, two slabs of jelly see-sawing through each other, white where they cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Backhanded Wobbler", "artist": "Waeys", "bpm": 174, "seconds": 237}
SWATCHES = {"lime": "#76ff00", "deep": "#00a81c", "print": "#ff0848", "hand": "#fff0d8", "cold": "#2a22ff"}
KEEP = 160  # frames of wobble remembered


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    rail = (np.abs(x) > 0.82) & (np.abs(y) > 0.82)  # the four edges that run from back to front
    # two tongues: along the top right edge and down its front post, and the same turned about the middle
    top, front, rear = rail & (x > 0) & (y > 0), (z > 0.82) & (x > 0.82), (z < -0.82) & (x < -0.82)
    low = rail & (x < 0) & (y < 0)
    tongue = np.full(cube.n, 9.0)
    tongue[front], tongue[rear] = 2 - p.up[front], 1 + p.up[rear]
    tongue[top], tongue[low] = (z[top] + 1) / 2, (1 - z[low]) / 2
    return {"tongue": tongue, "hero": Hero("bass", 45, 260), "score": Score(), "at": p, "xyz": cube.xyz.astype(np.float32),
            "d": (z + 1) / 2, "sway": 0.25 + 0.75 * p.up, "back": z < -0.82, "rail": rail,
            "pair": rail & (x * y > 0), "one": rail & (x > 0) & (y > 0),
            "clock": 0.0, "pos": 0.0, "vel": 0.0, "when": np.arange(-KEEP, 0) * 0.05,
            "wob": np.zeros(KEEP), "loud": np.zeros(KEEP), "open": np.zeros(KEEP),
            "side": (x > 0) * 1 + (y > 0) * 2, "bead": np.full(6, 99.0), "lane": np.zeros(6, int), "beads": 0,
            "hush": 0.0, "swipe": 9.0, "way": 1, "mark": 0.0, "float": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["wob"][:] = q["loud"][:] = 0
        q["pos"] = q["vel"] = q["mark"] = 0.0
        q["swipe"], q["hush"] = 9.0, 0.0
        q["bead"][:] = 99.0
    alive = min(1.0, 7 * f.energy)
    x, y, d = g.x, g.y, q["d"]

    # --- the wobble: a spring at the back, shoved by the bass, remembered for the rest of the block
    if h.note:
        q["vel"] += 3.2
    if s.drop:
        q["vel"] += 7.0
    steps = max(1, int(np.ceil(beats / 0.03)))
    for _ in range(steps):
        push = 14 * (h.level - 0.45) * alive
        q["vel"] += (push - 26 * q["pos"] - 2.4 * q["vel"]) * beats / steps
        q["pos"] += q["vel"] * beats / steps
    q["pos"] = float(np.clip(q["pos"], -1.2, 1.2))
    q["clock"] += beats
    if beats > 0:
        for name, v in (("when", q["clock"]), ("wob", q["pos"]), ("loud", h.level * alive), ("open", h.pitch)):
            q[name][:-1] = q[name][1:]
            q[name][-1] = v

    halves = s.drops >= 2
    quarters = halves and s.drops % 4 == 0
    berry = x * y < 0 if quarters else x > 0  # which part is raspberry once it's torn
    late = 1.4 * d + 0.15 * g.up
    if halves:
        late = late + 0.5 * berry  # the raspberry gets it half a beat later
    then = q["clock"] - late
    wob = np.interp(then, q["when"], q["wob"])
    loud = np.interp(then, q["when"], q["loud"])
    opened = np.interp(then, q["when"], q["open"])
    if halves:
        wob = np.where(berry, -wob, wob)

    scene = int(s.scene) % 4 if s.storm > 0.3 else 0
    scene = ((0, 1, 2, 1), (0, 2, 1, 0), (3, 0, 1, 2), (0, 3, 2, 3))[max(0, s.drops - 1) % 4][scene]
    if s.drops == 0:
        scene = 0
    calm = float(np.clip((0.55 - s.drive) * 3, 0, 1)) if s.opened >= 8 else 0.0
    playing = 1 - calm

    # --- the jelly
    slam = np.exp(-s.since / 2.5) * np.cos(np.pi * s.since / 2) if s.since < 16 else 0.0
    seesaw = both = None
    act = 3 if s.drops or s.storm > 0.6 else min(3, s.opened // 32)
    body = np.zeros(f.cube.n, np.float32)
    if playing > 0.01:
        if scene == 1:  # a bubble that squashes flat and swells sideways, keeping its volume
            flat = np.exp(-0.42 * wob - 0.5 * slam)
            r = 1.72
            gap = np.sqrt((q["xyz"][:, 0]**2 + q["xyz"][:, 1]**2) * flat + (q["xyz"][:, 2] - 0.25 * q["pos"])**2 / flat**2) - r
            body = skin(gap, 0.05 + 0.07 * loud)
        elif scene == 3:  # two slabs of jelly see-sawing through each other
            tip, thick, turn = 0.55 + 0.55 * q["pos"], 0.13 + 0.13 * h.level * alive, q["clock"] / 20
            seesaw = inside(slab(turned(q["xyz"], turn, 0.0, tip, (0, 0.25, 0)), thick))
            other = inside(slab(turned(q["xyz"], turn + 1.2, 0.0, -tip, (0, -0.15, 0)), thick))
            both = seesaw * other
            body = np.maximum(seesaw, other)
        elif scene == 2:  # two tongues of jelly on opposite edges: as one shoots out the other draws back
            out = np.clip(1.05 + 1.2 * q["pos"] * np.where(x > 0, 1, -1), 0.3, 1.95)
            u = q["tongue"]
            body = inside(u - out) * ((u - 0.5 * q["pos"]) * 4 % 1.0 > 0.22)  # sliced, and the cuts slide
            body = np.maximum(body, inside(np.abs(u - out) - 0.05))
        else:
            count, throw = 4, 0.24
            place = d - throw * wob * q["sway"] - (0.20 + 0.16 * wob) * (2 - x * x - y * y) - 0.55 * slam * d * q["sway"]
            tooth = np.abs((place * count) % 1.0 - 0.5) * 2 / count  # 0 in the middle of a slice
            body = inside(tooth - (0.018 + 0.036 * loud) * (4 / count), 0.02)
        if act < 3:
            body = body * (q["one"] if act == 0 else q["pair"] if act == 1 else q["rail"])
    bare = 0.70 if act < 3 else 0.40 if scene == 2 else 0.10  # a lone edge is lit even between pokes
    heat = np.clip(loud * (0.35 + 0.9 * opened) + (0.3 if act < 3 else 0.0), 0, 1)
    light = body * playing * alive * (bare + 0.95 * loud)
    tone = c["deep"] + (c["lime"] - c["deep"]) * np.clip(1.6 * heat, 0, 1)[:, None]
    if halves:
        tone = np.where((berry if seesaw is None else seesaw < 0.5)[:, None], c["print"], tone)
    rgb += tone * light[:, None]
    if both is not None:
        rgb += (c["hand"] - rgb) * (both * playing * alive)[:, None]

    # --- the floating bubble of the breakdown, skin only
    q["float"] += beats
    if calm > 0.01:
        t = q["float"]
        drift = np.array([0.45 * np.sin(t / 7), 0.35 * np.sin(t / 5), 0.45 * np.cos(t / 9)], np.float32)
        soft = 1 + 0.10 * np.sin(t / 2.5) + 0.12 * q["pos"]
        o = q["xyz"] - drift
        gap = np.sqrt((o[:, 0]**2 + o[:, 1]**2) / soft + o[:, 2]**2 * soft**2) - 1.75
        rgb += c["cold"] * (skin(gap, 0.10) * calm * alive * 0.8)[:, None]
        rgb += c["lime"] * (skin(gap - 0.10, 0.06) * calm * alive * (0.35 + 0.5 * h.level))[:, None]
        way = 0.5 * t
        pip = o - np.array([1.15 * np.cos(way), 0.75 * np.sin(way * 0.6), 1.15 * np.sin(way)], np.float32)
        pip = inside(np.sqrt(np.square(pip).sum(axis=1)) - 0.62 - 0.12 * h.level) * calm * alive
        touch = pip * (np.abs(gap) < 0.10)
        rgb *= (1 - pip)[:, None]
        rgb += c["print"] * (pip - touch)[:, None] + c["hand"] * touch[:, None]
        # the hand draws itself on the back as the build rises
        rgb += c["print"] * (q["back"] * (np.abs(x) > 1 - ear.lift) * ear.lift * calm * alive * 0.8)[:, None]

    # --- one bead for each growl, on the edges the jelly is using
    q["bead"] += beats
    if h.note and f.energy > 0.03:
        i = q["beads"] % 6
        q["bead"][i], q["beads"] = 0.0, q["beads"] + 1
        q["lane"][i] = (3, 0, 1, 2)[0 if act == 0 else q["beads"] % 2 if act == 1 else q["beads"] % 4]
    for age, lane in zip(q["bead"], q["lane"]):
        if age < 1.8 and s.since > 2:
            gap = np.where(q["rail"] & (q["side"] == lane), np.abs(d - age / 1.6), 9.0)
            rgb *= (gap > 0.13)[:, None]  # it cuts its own dark gap in the slices
            rgb += c["hand"] * ((gap < 0.05) * alive * (0.9 if playing > 0.5 else 0.6))[:, None]
    rgb *= s.light

    # --- hold still, dark, for the last beats before the slap when the deck says it's coming
    q["hush"] = 0.0 if s.drop or s.since < 20 else 2.0 if s.togo < 1.3 else max(0.0, q["hush"] - beats)
    if q["hush"] > 0 or s.togo < 3 and s.since > 20:
        rgb *= 0.0 if q["hush"] > 0 else float(np.clip((s.togo - 1.3) / 1.7, 0, 1))

    # --- the hand
    if ear.snap and q["swipe"] > 0.7 and s.drive > 0.4 and q["hush"] <= 0 and s.since > 2 or s.drop:
        q["swipe"], q["way"], q["mark"] = 0.0, -q["way"], 1.0
    q["swipe"] += beats
    q["mark"] *= np.exp(-beats / 0.55)
    if q["swipe"] < 3 and q["hush"] <= 0:
        reach = -1.25 + 2.5 * q["swipe"] / 0.45  # crosses in under half a beat
        lane = x * q["way"] + 0.25 * y
        palm = q["back"] * (np.abs(lane - reach) < 0.20)
        stung = q["back"] * (lane < reach) * (lane > -0.1) * q["mark"]  # printed where the hand ends up
        rgb *= (1 - 0.8 * q["back"] * q["mark"])[:, None]
        rgb += (c["print"] * (0.75 * stung)[:, None] + c["hand"] * (1.0 * palm)[:, None]) * (alive * s.hero_light)
    if s.since < 2.6:
        splat(rgb, q, s, c, alive, berry)


def splat(rgb, q, s, c, alive, berry):
    """The first beats of a drop: a solid block of jelly thrown against the side away from the slap."""
    g, t, kind = q["at"], s.since, (s.drops - 1) % 4
    u = (q["d"], np.abs(g.x), 1 - g.up, q["d"])[kind]  # 0 where it's hit, 1 where it lands
    ahead = 0.42 + 1.7 * t
    behind = 0.60 * min(1.0, max(0.0, t - 0.15) / 0.4) + 0.5 * max(0.0, t - 1.6)
    if t > 0.55:
        behind += 0.09 * np.sin(np.pi * 2 * (t - 0.55)) * np.exp(-t)  # it quivers
    block = (u < ahead) & (u >= behind)
    if kind == 1:  # torn halves: one thrown up, one thrown down
        block &= np.where(berry, g.y < 0.25, g.y > -0.25)
    tone = np.broadcast_to(c["lime"], rgb.shape)
    if kind == 2:  # a raspberry pancake with a lime skin on top
        tone = np.where((u < behind + 0.07)[:, None], c["lime"], c["print"])
    elif kind:
        tone = np.where(berry[:, None], c["print"], c["lime"])
    rgb *= ((u < (t - 1.5) / 0.9) & ~block)[:, None]  # the slices come back behind it
    rgb += tone * (block * alive)[:, None]
    shock = (np.abs(u - ahead) < 0.06) | (q["back"] & (np.abs(g.x) < 0.5) & (t < 0.3) & (kind in (0, 3)))
    rgb += (c["hand"] - rgb) * (shock * alive)[:, None]

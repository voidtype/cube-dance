"""The meeting of the waters near Manaus. In the quiet parts two rivers creep in along the floor from opposite
sides, one coffee black with red glints and one sandy gold, reach the front corner and climb its post side by
side on the same edge without mixing. The line between them frays into curls on the drums. At the drop they stop
being polite: a crest runs up all four posts and they roll over and under each other like a rope, and pink river
dolphins break out of the churn. Every eight bars the water finds another bed: the rope, gold on the roof over
black on the floor, one fast river through the front corner, then two ropes wound opposite ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brazil", "artist": "A.M.C", "bpm": 174, "seconds": 226}
SWATCHES = {"sand": "#ffb347", "coffee": "#5a1606", "glint": "#ff2408", "dolphin": "#ff4fa3", "foam": "#fff1d8"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    mid = 1.15
    ax, az = np.abs(x) - mid, np.abs(z) - mid
    axis = np.abs(cube.xyz).argmin(axis=1)
    post = axis == 1
    floor, roof = ~post & (y < 0), ~post & (y > 0)
    # Which way each light faces round its own truss: 0 is the side the gold keeps to
    sx, sz = np.sign(x) * ax, np.sign(z) * az
    out = np.where(axis == 0, az, ax)
    face = np.where(post, np.arctan2(sx + sz, sx - sz), np.arctan2(out, np.sign(y) * (np.abs(y) - mid)))
    # Metres along the course: in over the floor to the front corner, up a post, away over the roof
    away = (1.3 - x) + (1.3 - z)
    s = np.where(floor, -away, np.where(roof, 2.6 + away, y + 1.3)).astype(np.float32)
    front = post & (x > 0) & (z > 0)
    left = floor & (z > 0.9)            # the black river's bed
    right = floor & (x > 0.9) & ~left   # the gold one's
    left |= floor & (x < -0.9) & ~left & ~right
    right |= floor & ~left & ~right
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "y": y, "x": x, "z": z, "face": face.astype(np.float32),
        "s": s, "lane": at.lane.astype(np.float32), "post": post, "floor": floor, "roof": roof, "front": front,
        "left": left, "right": right, "which": ((x > 0) * 2 + ((x > 0) != (z > 0))).astype(int),
        "way": np.where((x > 0) == (z > 0), 1.0, -1.0).astype(np.float32),
        "ring": (at.around * 4).astype(np.float32), "flow": 0.0, "roll": 0.0, "fray": 0.0, "curl": 0.0,
        "pod": [], "next": 0, "wait": 0.0, "met": 0.0, "loud": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, along, lane = s.ear, st["s"], st["lane"]
    if f.discontinuity:
        st["pod"].clear()
        st.update(met=0.0, loud=False)
    step = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    wild = s.storm if s.drops else 0.4 * s.storm
    loud = wild > (0.25 if st["loud"] else 0.45)
    if st["loud"] and not loud:
        st["met"] = 1.0  # the flood goes down and leaves the two of them in their bed
    st["loud"] = loud

    st["flow"] += way * step * (0.16 + 0.55 * wild + 0.25 * ear.rumble)
    if ear.snap:
        st["fray"] = 1.0
    st["fray"] *= np.exp(-step / 0.9)
    st["curl"] += step * (0.3 + 1.2 * st["fray"])
    st["roll"] += way * step * wild * (0.45 + 0.9 * ear.thump)

    # --- where the water is -------------------------------------------------------
    second = s.drops >= 2
    bed = (s.scene + second) % 4 if s.since > 16 or not second else 0
    twist = 0.0
    if not loud:
        # The two rivers come in from the far corner, meet, and go on up together
        whole = s.calm + s.togo if s.togo < 90 else 64.0
        part = min(1.0, s.calm / max(whole - 6, 8)) if s.drive < 0.5 else 1.0
        st["met"] += (part - st["met"]) * (1 - np.exp(-step / 2))
        reach = -4.3 + 6.7 * st["met"]
        water = (along < reach) & (st["floor"] | st["front"])
        crest = water & (along > reach - 0.12)
    else:
        surge = 3.4 * s.since  # the crest that runs up from the floor as they collide
        if bed == 0:
            water, twist = st["post"], 3.1
        elif bed == 1:
            water = ~st["post"]
        elif bed == 2:
            water = st["front"] | (along < 0) & (along > -2.7) | st["roof"] & (along < 5.3)
        else:
            water, twist = st["post"] & (st["way"] > 0) | st["roof"] & (along > 5.0), 4.2
        water = water & (along < surge)
        crest = (np.abs(along - surge) < 0.22) if surge < 8 else np.zeros_like(water)

    # --- which river: they share an edge, and never a light ---------------------------
    fray = st["fray"] * (0.5 + 0.5 * wild)
    bend = fray * 1.1 * np.sin(5.5 * along - 3.0 * st["curl"]) + 0.12 * np.sin(2.3 * along + st["curl"])
    turn = st["face"] + bend
    if twist:
        turn = turn - twist * along * (st["way"] if bed == 3 or second else 1.0) + 2.2 * st["roll"]
    side = np.cos(turn)
    if loud and bed == 1:
        gold = st["roof"]
    elif loud:
        gold = side > 0
    else:
        gold = np.where(along < 0, st["right"], side > 0)
    ripple = (along * 0.95 - st["flow"] + 0.30 * lane) % 1.0
    gleam = np.clip((0.62 - ripple) * 9, 0, 1) * (0.55 + 0.45 * np.clip(1 - 2.2 * ripple, 0, 1))
    spark = (along * 0.55 - 0.8 * st["flow"] + lane) % 1.0 < 0.10 + 0.10 * ear.thump
    push = 0.60 + 0.40 * ear.thump * wild + 0.25 * h.level * (1 - wild)
    sand = water * gold * (gleam + 0.05) * push
    black = water & ~gold
    rgb += c["sand"] * sand[:, None]
    rgb += c["coffee"] * (black * (0.34 + 0.30 * ear.rumble))[:, None]
    rgb += c["glint"] * ((black & spark) * (0.55 + 0.5 * ear.thump))[:, None]
    # Foam: the seam lights up where it curls, and the crest carries it
    seam = water * np.clip(1 - np.abs(side) / 0.22, 0, 1) * fray * 0.8 if not (loud and bed == 1) else 0.0
    rgb += c["foam"] * (seam + crest * (1.1 if loud else 0.45 + 0.6 * h.level))[:, None]
    rgb *= alive * s.light

    # --- the dolphins ----------------------------------------------------------------
    st["wait"] -= step
    if loud and s.since > 1.5 and st["wait"] <= 0 and (h.note or ear.snap):
        st["wait"] = 0.9
        n = st["next"] = (st["next"] + (1 if f.cube.rng.random() < 0.7 else 2)) % 4
        high = 1.5 + 0.7 * h.pitch
        st["pod"].append([0.0, n, high])
        if second:
            st["pod"].append([-0.35, (n + 2) % 4, high * 0.8])
    for one in st["pod"]:
        one[0] += step
    st["pod"] = [p for p in st["pod"] if p[0] < 2.0][-6:]
    if st["pod"]:
        back, snout = np.zeros_like(along), np.zeros_like(along)
        for age, n, high in st["pod"]:
            if age <= 0:
                continue
            if bed == 1 or bed == 2:  # swimming: a back that shows and sinks along an edge of the roof
                gap = (st["ring"] - n - 1.1 * age + 2) % 4 - 2
                level = 1.14 + 0.20 * np.sin(np.pi * age)
                body = st["roof"] * (np.abs(gap) < 0.17) * (np.abs(st["y"] - level) < 0.15)
                nose = body * (gap > 0.09)
            else:  # leaping: up out of the churn on a post, over, and back in
                t = age / 2
                top = -1.3 + high * 4 * t * (1 - t)
                gap = top - st["y"]
                body = st["post"] * (st["which"] == n) * (gap > 0) * (gap < 0.62)
                nose = body * (gap < 0.14 if t < 0.5 else gap > 0.48)
            np.maximum(back, body, out=back)
            np.maximum(snout, nose, out=snout)
        rgb *= (1 - 0.92 * back)[:, None]
        rgb += c["dolphin"] * (back * 1.15 * alive * s.hero_light)[:, None]
        rgb += c["foam"] * (snout * 0.8 * alive * s.hero_light)[:, None]

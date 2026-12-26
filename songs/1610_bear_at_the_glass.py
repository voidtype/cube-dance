"""A bear on the far side of frosted glass. The front is a pane of lilac ice, and a vast shape shoulders across
it, seen only as the place where the frost goes dark. Its nose melts an amber patch that breathes with the
bass, and its feet land along the sill. When the drums run it swats at the pane. At the drop the paw comes
through: four parallel grooves rip down the whole front at once with green northern light pouring in, one
way and then the other. Later the arms come down the posts, and the seven stars of the Bear wheel overhead.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "11. Emperor - Ursa", "artist": "", "bpm": 172.0, "seconds": 301}
SWATCHES = {"frost": "#a893ff", "amber": "#ff7a08", "aurora": "#22ff8c", "star": "#f2ffe4", "pelt": "#7a2600"}
# How far round the front, clockwise with 1 to a side, each of the seven stars sits, and its size
STARS = np.array([0.10, 0.55, 0.95, 1.45, 1.95, 2.55, 3.30], np.float32)
SIZE = np.array([0.15, 0.11, 0.13, 0.10, 0.13, 0.11, 0.17], np.float32)


def setup(cube):
    g = Place(cube)
    front = g.z > 0.70
    ax, ay = np.abs(g.x), np.abs(g.y)
    round_ = np.select([(g.y >= ax), (g.x > ay), (g.y <= -ax)],
                       [(g.x + 1) / 2, 1 + (1 - g.y) / 2, 2 + (1 - g.x) / 2], 3 + (g.y + 1) / 2)
    return {
        "hero": Hero("bass"), "score": Score(), "at": g, "front": front, "ax": ax,
        "post": (ax > 0.70) & (np.abs(g.z) > 0.70), "rail": ay > 0.70, "round": round_.astype(np.float32),
        "near": np.where(front, 1.0, 0.55).astype(np.float32),
        "ice": (0.55 + 0.45 * np.sin(9 * g.lane * 6.28 + 5 * g.x + 7 * g.y)).astype(np.float32),
        "cut": {way: (0.92 * g.x + way * 0.40 * g.y).astype(np.float32) for way in (1, -1)},
        "walk": -1.0, "way": 1.0, "stand": 0.0, "nose": 0.0, "steps": [], "foot": 0, "rips": [], "side": 1,
        "gap": 9.0, "arms": np.zeros(2), "ages": np.array([9.0, 9.0]), "wheel": 0.0, "stamp": 0.0, "beats": 0,
        "crack": 0.0, "lane": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    step = dt / s.span
    alive = min(1.0, 3 * f.energy)
    x, y, front, post, rail, near = g.x, g.y, st["front"], st["post"], st["rail"], st["near"]
    if f.discontinuity:
        st["rips"].clear(), st["steps"].clear()
    st["gap"] += step
    st["stamp"] *= np.exp(-step / 0.40)
    st["crack"] *= np.exp(-step / 0.50)
    if s.drop:
        st["beats"] = 0
    elif ear.beat:
        st["beats"] += 1
    beats = st["beats"]
    running = s.drive > 0.55
    chorus = s.storm > 0.5
    scene = (s.scene % 4 if s.since < 900 else beats // 32 % 4) if chorus else -1

    # --- what the drums do ---------------------------------------------------------------
    if ear.kick:
        st["stamp"] = 1.0
        st["foot"] += 1
    hit = s.drop or running and ear.snap and st["gap"] > 0.9
    if hit:
        st["gap"], st["side"] = 0.0, -st["side"]
        st["crack"], st["lane"] = 1.0, float(f.cube.rng.random())
        if scene != 1 or s.drop:
            st["rips"] = [r for r in st["rips"] if r[0] < 1.8][-1:] + [[0.0, st["side"]]]
            if scene == 3:  # both paws at once
                st["rips"].append([0.0, -st["side"]])
    st["ages"] += step
    if scene == 1 and ear.kick and st["ages"][0] > 0.9:
        st["ages"][0] = 0.0
    if scene == 1 and hit:
        st["ages"][1] = 0.0

    if not chorus:
        # --- the pane, and the shape behind it -----------------------------------------------
        st["walk"] += st["way"] * step * (0.055 + 0.05 * s.drive) * (1 - 0.7 * st["stand"])
        if abs(st["walk"]) > 1.25:
            st["way"], st["walk"] = -np.sign(st["walk"]), 1.25 * np.sign(st["walk"])
        calm = float(np.clip((s.calm - 12) / 12, 0, 1))
        st["stand"] += (calm - st["stand"]) * (1 - np.exp(-step / 4))
        here, up, way = st["walk"], st["stand"], st["way"]
        roll = 0.07 * np.sin(np.pi * st["walk"] * 9)
        wide, tall = 0.62 - 0.20 * up, 0.75 + 0.60 * up
        body = np.square((x - here) / wide) + np.square((y + 0.55 - 0.45 * up - roll) / tall)
        head_x, head_y = here + way * (0.62 - 0.40 * up), -0.35 + 1.10 * up + roll
        head = np.square((x - head_x) / 0.34) + np.square((y - head_y) / 0.36)
        clear = np.clip(np.minimum(body, head) * 5 - 4.5, 0, 1)  # 0 behind the bear
        frost = front * (0.22 + 0.26 * st["ice"]) * (1 - 0.48 * running)
        rgb += c["frost"] * (frost * clear * (1 + 0.5 * st["crack"]) * alive)[:, None]
        rgb += c["pelt"] * (front * (1 - clear) * (0.06 + 0.40 * h.level * running) * alive)[:, None]
        # Over the roof goes its back, a long low shadow with a rim of ice
        rim = ~front & (y > 0.70) & (np.abs(x - here) > wide) & (g.z > -0.72)
        rgb += c["frost"] * (rim * 0.10 * alive)[:, None]
        # feet on the sill, one side then the other
        if running or st["stamp"] > 0.02:
            foot = here + (0.36 if st["foot"] % 2 else -0.36)
            print_ = (y < -0.70) & (np.abs(x - foot) < 0.24) & (g.z > -0.2)
            leg = front & post & (y < -0.9 + 1.2 * st["stamp"]) & ((x > 0) == (st["foot"] % 2 == 1))
            rgb += c["amber"] * ((print_ | leg) * st["stamp"] * alive * (0.35 + 0.55 * s.drive))[:, None]
        # the nose: the nearest bit of frame melts into a round patch, breathing with the bass
        st["nose"] += (h.level - st["nose"]) * (1 - np.exp(-step / 0.15))
        nose_x = float(np.clip(head_x, -0.88, 0.88))
        nose_y = float(np.clip(head_y, -0.75, 0.86)) if abs(nose_x) > 0.70 else (0.86 if up > 0.5 else -0.86)
        away = np.hypot(x - nose_x, y - nose_y)
        size = 0.16 + 0.26 * st["nose"]
        patch = front & (away < size)
        melt = front & (away < size + 0.12)
        rgb[melt] *= 0.08
        rgb += c["amber"] * (patch * (0.40 + 0.60 * st["nose"]) * alive * s.hero_light)[:, None]
    else:
        # --- the glass is broken: cold stars through the holes, and the bear's own weight below -----
        star = (g.grain > 0.955) * (0.35 + 0.35 * np.sin(1.3 * f.t + 60 * g.grain))
        rgb += c["frost"] * (star * alive)[:, None]
        growl = h.level
        if scene in (0, 3):  # shoulders heaving up the posts
            high = -0.95 + 0.95 * max(st["stamp"] * 0.8, 0.8 * growl)
            rgb += c["amber"] * (post * (y < high) * near * (0.50 + 0.50 * st["stamp"]))[:, None]
            low = front & (y < -0.72) & (st["ax"] < 0.72)
            rgb += c["amber"] * (low * 0.75 * st["stamp"])[:, None]
        elif scene == 1:  # two arms: left on the kick, right on the snare, four claws down each post
            for k, sign in enumerate((-1, 1)):
                age = st["ages"][k]
                tip = 1.05 - 2.6 * age
                arm = post & (x * sign > 0)
                paw = arm & (np.abs(y - max(tip, -0.80)) < 0.17)
                fur = arm & (y > tip)
                rgb += c["aurora"] * (fur * near * (0.22 + 0.65 * np.exp(-age / 0.9)))[:, None]
                rgb += c["star"] * (paw * near * np.exp(-max(age - 0.7, 0) / 0.5))[:, None]
                drag = front & rail & (x * sign > 0) & (st["ax"] < 0.70) & (np.sign(y) == (1 if age < 0.4 else -1))
                rgb += c["amber"] * (drag * (0.30 + 0.45 * growl) * np.exp(-age / 1.3))[:, None]
        if scene == 2:  # the Plough, wheeling a notch a beat round the front
            goal = beats * 0.25
            st["wheel"] += (goal - st["wheel"]) * (1 - np.exp(-step / 0.12))
            at = (st["round"][:, None] - STARS - st["wheel"] + 2) % 4 - 2
            blob = (np.abs(at) < SIZE * (0.50 + 0.35 * growl)).any(axis=1)
            line = ((st["round"] - st["wheel"]) % 4 < 0.60 + 1.2 * growl)
            rgb += c["amber"] * (line & ~blob)[:, None] * (near * (0.30 + 0.35 * st["stamp"]))[:, None]
            rgb += c["star"] * (blob * near)[:, None]

    # --- the paw --------------------------------------------------------------------------------
    power = 1.0 if chorus else 0.62
    if scene == 2:
        power = 0.55
    for rip in st["rips"]:
        rip[0] += step
        age, way = rip
        q = st["cut"][way]
        half = 0.120 if chorus else 0.065
        groove = np.abs((q + 0.88) % 0.44 - 0.22) < half
        groove &= np.abs(q) < 0.88
        if not chorus:
            groove &= front
        tip = 1.05 - 3.6 * age
        opened = groove & (y > tip)
        hot = groove & (np.abs(y - tip) < 0.22)
        held = float(np.clip((4.6 - age) * 2, 0, 1)) if chorus else 0.6  # a cut stays open until the next
        glow = 0.40 * held + 0.60 * np.exp(-age / 0.9)
        rgb *= (1 - 0.9 * opened * min(1.0, glow * 1.5) * front)[:, None]
        rgb += c["aurora"] * (opened * near * glow * power)[:, None]
        rgb += c["star"] * ((hot | opened & (age < 0.45)) * near * power * 0.7)[:, None]
    st["rips"] = [r for r in st["rips"] if r[0] < (4.6 if chorus else 1.6)]
    rgb *= s.light

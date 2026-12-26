"""A boy doing up his tie for somebody who'll never notice. Black-and-cream striped ties hang down the front
posts, and a fat scarlet knot is tugged up them a stiff jerk at a time on the snare, slips, and is tugged up
again while feet stamp along the floor. Each chop of guitar is a hot pink glance hopping along the top rail,
and now and then an ear lights on a top corner. The drop yanks the knots to the ceiling, the ends of the ties
whip out sideways along the rails on every kick, and both ears burn on every stamp of the guitar."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No You Girls", "artist": "Franz Ferdinand", "bpm": 104.77, "seconds": 221}
SWATCHES = {"cream": "#ffe6b8", "scarlet": "#ff1404", "pink": "#ff1c8c", "ink": "#1c1626"}
TOP, FLOOR = 0.36, -0.80


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax = np.abs(x)
    hi, lo, near = y > 0.70, y < -0.70, z > 0.70
    post = (ax > 0.70) & (np.abs(z) > 0.70)
    rail = ~post
    return {
        "hero": Hero("stab", 350, 1900), "score": Score(), "x": x, "y": y, "ax": ax, "left": x < 0,
        "post": post.astype(np.float32), "front_post": post & near,
        "row": hi & near, "toes": lo & near, "high": hi, "low": lo, "rail": rail,
        # how far along a rail from the knot's post: across the front and the back, or down the sides
        "out": np.where(np.abs(z) > 0.70, 1 - ax, (1 - z) / 2).astype(np.float32),
        "slant": (y + 0.9 * (ax - 0.9) + 0.9 * (z - 0.9)).astype(np.float32),
        "ear": np.where(at.gaps[:, 3] < at.gaps[:, 7], at.gaps[:, 3], at.gaps[:, 7]).astype(np.float32),
        "deep": np.where(near, 1.0, np.where(z > -0.70, 0.6, 0.30)).astype(np.float32),
        "knot": np.array([FLOOR, FLOOR]), "goal": np.array([FLOOR + 0.2, FLOOR + 0.4]), "tugs": 0,
        "slip": 0.0, "slide": 0.0, "whip": 9.0, "kick": 0.0, "burn": 0.0, "stamp": 9.0, "foot": 0,
        "glance": 0, "seen": 9.0, "look": 9.0, "who": 0, "busy": 0.0, "snaps": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    ease = lambda t: 1 - np.exp(-beats / t)
    if f.discontinuity:
        st["whip"] = st["stamp"] = st["seen"] = st["look"] = 9.0
    st["busy"] += (s.drive - st["busy"]) * ease(0.7)
    busy = st["busy"]
    chorus = float(np.clip((s.storm - 0.60) / 0.25, 0, 1)) if s.drops else 0.0
    build = float(np.clip(1.2 - s.togo / 8, 0, 1)) if s.togo < 9 else 0.0
    for name in ("whip", "stamp", "seen", "look", "snaps"):
        st[name] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    x, y, left = st["x"], st["y"], st["left"]

    # --- the knot: tugged up a jerk at a time, and it slips
    if ear.snap and st["snaps"] > 0.7 or st["snaps"] > 4:
        st["snaps"] = 0.0
        st["tugs"] += 1
        n = st["tugs"]
        st["goal"] = np.array([FLOOR + 0.20 + 0.21 * (n % 6), FLOOR + 0.20 + 0.21 * ((n + 3) % 6)])
        st["stamp"], st["foot"] = 0.0, 1 - st["foot"]
    if s.drop:
        st["whip"], st["burn"], st["look"] = 0.0, 1.0, 0.0
    goal = st["goal"] + (TOP - st["goal"]) * max(chorus, 0.8 * build)
    st["knot"] += (goal - st["knot"]) * np.where(goal > st["knot"], ease(0.07), ease(0.30))
    knot = np.where(left, st["knot"][0], st["knot"][1])

    # --- the ties: diagonal stripes on the posts, pulled through as the bass plays
    st["slide"] += beats * (0.10 + 0.55 * ear.rumble * busy + 0.5 * chorus)
    stripe = np.clip((np.abs((st["slant"] * 2.4 - st["slide"]) % 1.0 - 0.5) - 0.27) * 22, 0, 1)
    hang = np.where(y < knot, 1.0, 0.16 + 0.5 * chorus)
    cloth = (0.42 + 0.28 * busy + 0.30 * st["kick"] * busy) * (1 - 0.85 * build)
    rgb += c["cream"] * (st["post"] * stripe * hang * cloth * st["deep"] * alive)[:, None]
    rgb += c["ink"] * (st["post"] * (1 - stripe) * hang * st["deep"] * 0.5 * alive * (1 - build))[:, None]

    # --- the whip: loose ends crack out along the rails on the kick
    if ear.beat and chorus > 0.3 and st["whip"] > 0.8:
        st["whip"] = 0.0
    if chorus > 0.02:
        w = st["whip"]
        reach = 1.15 * min(1.0, w / 0.28) * float(np.exp(-max(0.0, w - 0.45) / 0.75))
        on = np.clip((reach - st["out"]) * 14, 0, 1)
        lines = np.clip((np.abs((st["out"] * 4.0 - 1.5 * st["slide"]) % 1.0 - 0.5) - 0.22) * 22, 0, 1)
        tip = np.clip(1.4 - np.abs(st["out"] - reach) / 0.09, 0, 1)
        floor_too = st["low"] * (0.9 if (s.scene + s.drops) % 2 == 0 else 0.0)
        where = st["rail"] * (st["high"] + floor_too) * st["deep"] * chorus * alive
        rgb += c["cream"] * (where * on * lines * 0.85)[:, None]
        rgb += c["scarlet"] * (where * tip * np.exp(-w / 0.8))[:, None]

    # --- feet: left, right, along the floor
    step = np.exp(-st["stamp"] / 0.45) * busy * (1 - 0.8 * build)
    if step > 0.02:
        side = left if st["foot"] else ~left
        shoe = st["toes"] * side * np.clip((st["ax"] - 0.12) * 20, 0, 1)
        rgb += c["cream"] * (shoe * step * 0.9 * alive)[:, None]

    # --- she looks over: glances hop along the top rail with each chop, and an ear lights
    if h.note:
        st["glance"], st["seen"], st["burn"] = st["glance"] + 1, 0.0, 1.0
        if st["look"] > 14:
            st["look"], st["who"] = 0.0, 1 - st["who"]
    st["burn"] = max(st["burn"] * np.exp(-beats / 0.5), 0.45 * h.level * chorus)
    rgb *= (1 - 0.3 * st["burn"] * chorus) * s.light
    hop = 0.62 - 1.24 * abs((st["glance"] % 8) / 4 - 1)
    wink = st["row"] * np.clip((0.17 - np.abs(x - hop)) * 25, 0, 1) * np.exp(-st["seen"] / 0.7)
    rgb += c["pink"] * (wink * alive * (1 - 0.8 * chorus) * (1 - 0.8 * build) * s.hero_light)[:, None]
    lobe = np.clip((0.17 + 0.06 * st["burn"] * chorus - st["ear"]) * 25, 0, 1)
    peek = np.clip(3 - st["look"], 0, 1) * (left if st["who"] else ~left) * 0.8 * (1 - build)
    hot = np.maximum(peek * (1 - chorus), chorus * (0.28 + 0.9 * st["burn"]))
    ears = lobe * hot * alive * s.hero_light
    rgb *= (1 - np.clip(ears * 1.5, 0, 1))[:, None]
    rgb += c["pink"] * ears[:, None]

    # --- the scarlet knot, over everything, swelling with the kick once it's at the ceiling
    fat = 0.17 + 0.16 * chorus * st["kick"] + 0.03 * st["kick"] * busy
    tied = np.clip((fat - np.abs(y - knot)) * 25, 0, 1) * st["post"] * (1 - np.clip(ears * 1.5, 0, 1))
    tied = tied * np.where(st["front_post"], 1.0, 0.35 * st["deep"]) * alive * max(s.hero_light, 0.25)
    rgb *= (1 - np.where(st["front_post"], tied, 0))[:, None]
    rgb += c["scarlet"] * (tied * (0.8 + 0.3 * st["kick"]))[:, None]

    if s.since < 2.5:  # the yank: scarlet streaks behind the knots on their way up
        streak = st["front_post"] * np.clip((y - (-1.1 + 1.0 * s.since)) * 8, 0, 1) * np.exp(-s.since / 0.8)
        rgb += c["scarlet"] * (streak * 0.9)[:, None]
    np.clip(rgb, 0, 1, out=rgb)

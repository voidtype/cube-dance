"""A horn section of toucans in a bottle-green jungle. Four black birds sit on the corners with ridiculous orange
bills, one half lying along the rail and the other clapped shut against it. On a horn stab the lower half drops
down the post and the whole mouth is scarlet. In the verses left and right answer each other, and in the chorus
all four blare at once.

Between stabs they lob a purple fig from bill to bill, one flight a beat, clack. The kick pushes lime shoots out
from the middle of the rails and the snare turns the leaves over to their yellow side.
Drop: the grunt from below. Something big shoves up through the posts, all the birds hop, turn over in mid-air and
land on the other end of their post, blaring the other way. Every eight bars it shoves again and they land in a
new line-up: all high, all low, or one side up and one side down.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jungle Boogie", "artist": "Kool & The Gang", "bpm": 106.15, "seconds": 183}
SWATCHES = {"bottle": "#00753a", "lime": "#7dff14", "bill": "#ff7a00", "tip": "#ffd21a", "scarlet": "#ff0618",
            "fig": "#a012ff", "eye": "#38c8ff"}

# Where the left and right birds sit, 1 on the top corner and -1 on the bottom one
LINES = [(1, 1), (-1, -1), (1, -1), (-1, 1)]


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = (np.ascontiguousarray(v) for v in p.T)
    axis = np.zeros(cube.n, int)
    for run in cube.runs:
        axis[run] = np.ptp(p[run], axis=0).argmax()
    lean = np.where(axis == 1, y + 0.35 * np.abs(np.abs(x) - 1.3) + 0.35 * np.abs(np.abs(z) - 1.3), 0)
    return {"hero": Hero("stab", 330, 1500), "score": Score(fade=False), "p": p, "x": x, "y": y, "z": z,
            "side": (x > 0).astype(int), "in": 1.3 - np.abs(x), "post": axis == 1, "deep": axis == 2, "lean": lean,
            "flat": axis == 0, "nearer": np.where(z > 1.0, 1.0, 0.55).astype(np.float32),
            "sit": np.array([1.0, 1.0]), "line": 0, "open": np.zeros(2), "turn": 0, "fig": 9.0, "from": 0,
            "clack": np.zeros(2), "grunt": 9.0, "scene": 0, "shoot": 0.0, "leaf": 0.0, "sway": 0.0, "hop": 9.0}


def put(rgb, colour, amount):
    """Add a colour where there is any of it."""
    i = np.flatnonzero(amount)
    rgb[i] += (colour * amount[i, None]).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(line=0, scene=0, grunt=9.0, hop=9.0, fig=9.0)
        st["sit"][:] = 1.0
    ride = float(np.clip((s.drive - 0.3) / 0.3, 0, 1))
    wild = s.storm > 0.6
    near = st["nearer"]

    # --- the grunt, and the hop it gives them ---
    st["grunt"] += beats
    scene = ear.beats // 32
    if s.drop or scene != st["scene"] and ear.beat and s.since > 8:
        st["grunt"] = 0.0
        st["line"] = 1 if s.drop and st["line"] != 1 else (st["line"] + 1) % 4
        st["scene"] = scene
    elif scene != st["scene"] and s.since <= 8:
        st["scene"] = scene
    goal = np.array(LINES[st["line"]], float)
    if st["grunt"] > 0.35:
        st["sit"] += np.clip(goal - st["sit"], -1, 1) * (1 - np.exp(-beats / 0.16))
    seat = st["sit"]
    landed = np.abs(seat - goal) < 0.12

    # --- who blares ---
    if h.note:
        st["turn"] += 1
        if wild:
            st["open"][:] = 1.0
        else:
            st["open"][st["turn"] // 2 % 2] = 1.0
    if wild and ear.beat:  # in the chorus nobody quite shuts up
        st["open"][:] = np.maximum(st["open"], 0.75)
    st["open"] *= np.exp(-beats / 0.6)
    st["clack"] *= np.exp(-beats / 0.18)
    st["fig"] += beats * (1.0 if ride > 0.5 else 0.5)
    if st["fig"] >= 1.0 and (ear.beat or st["fig"] > 1.6) and alive > 0.1:
        st["from"] = 1 - st["from"]
        st["clack"][st["from"]] = 1.0
        st["fig"] = 0.0

    # --- the jungle: leaves on the posts and the rails that run away, hard-cut and swaying ---
    if ear.beat:
        st["shoot"] = 1.0
    if ear.snap:
        st["leaf"] = 1.0
    st["shoot"] *= np.exp(-beats / 0.5)
    st["leaf"] *= np.exp(-beats / 0.35)
    st["sway"] += beats * (0.06 + 0.10 * ride)
    sway = 0.10 * np.sin(2 * np.pi * st["sway"])
    shake = 0.10 * np.sin(40 * st["grunt"]) * np.exp(-st["grunt"] / 0.5)
    fronds = ((st["lean"] + sway + shake) / 0.44 % 1.0 < 0.20 + (0.10 + 0.08 * wild) * ear.rumble * ride) * st["post"]
    fronds = fronds + ((z + sway) / 0.52 % 1.0 < 0.30) * st["deep"] * 0.8
    green = fronds * (0.40 + 0.35 * ride * ear.rumble) * alive * near
    turned = min(1.0, st["leaf"] * ride)
    put(rgb, c["bottle"] * (1 - turned) + (0.5 * c["lime"] + 0.4 * c["tip"]) * turned, green)

    # --- lime shoots from the middle of the rails, one push a kick ---
    reach = 0.16 + (0.36 + 0.46 * wild) * st["shoot"] * ride
    mid = np.abs(x)
    stem = st["flat"] * (mid < reach) * ((mid / 0.20 % 1.0 < 0.7) | (mid > reach - 0.12))
    put(rgb, c["lime"], stem * (0.30 + 0.6 * st["shoot"] * ride) * alive * near)

    # --- something big comes up from below ---
    if st["grunt"] < 1.3:
        top = -1.4 + 3.4 * st["grunt"]
        bulge = (y < top) * (y > top - 0.9) * np.clip(2.6 - 2 * st["grunt"], 0, 1)
        rgb[bulge > 0] = 0
        put(rgb, 0.9 * c["lime"] + 0.1 * c["bottle"], bulge * 1.0 * alive * near)

    if s.togo < 1 and s.since > 20:  # one held breath before the grunt
        rgb *= 0.15

    # --- the birds ---
    k = st["side"]
    base = 1.3 * seat[k]
    updown = np.where(seat[k] >= 0, 1.0, -1.0)
    down = (base - y) * updown          # how far from the seat towards the other end of the post
    along = st["in"]
    size = 0.90 + 0.30 * wild
    if s.togo < 1 and s.since > 20:
        st["open"][:] = 0
    gape = np.clip(1.5 * st["open"], 0, 1)[k]
    length = size * (1 + 0.10 * st["open"][k])
    upper = (np.abs(y - base) < 0.36) * (along < length) * ~st["deep"]
    lower = st["post"] | (along < 0.3) & ~st["deep"]
    drop_ = lower * (down < size * gape) * (down > -0.17) * (gape > 0.1)
    room = (np.abs(y - base) < 0.40) * (along < length + 0.14) | (drop_ > 0) | st["post"] & (down < 0.45) & (down > -0.3)
    rgb[room] = 0      # black birds: nothing grows in front of them
    loud = alive * near * (0.45 + 0.35 * wild) * (1 + (0.9 - 0.65 * wild) * np.maximum(gape, st["clack"][k]))
    tip = along > length - 0.26
    band = (along > length - 0.36) & ~tip
    put(rgb, c["bill"], upper * ~tip * ~band * loud)
    put(rgb, c["tip"], upper * tip * loud)
    # the mouth: scarlet from the hinge, with the orange lower half swung away at the end of it
    lip = down > size * gape - 0.34
    put(rgb, c["scarlet"], drop_ * ~lip * ~upper * loud * 1.1)
    put(rgb, c["bill"], drop_ * lip * ~upper * loud)
    tongue = upper * (along < length * 0.55 * gape) * (gape > 0.3)
    rgb[tongue] = 0
    put(rgb, c["scarlet"], tongue * loud * 1.1)
    eye = st["deep"] * (np.abs(y - base) < 0.17) * (np.abs(np.abs(z) - 0.92) < 0.09)
    put(rgb, c["eye"], eye * alive * landed[k] * 0.9)

    # --- the fig, lobbed round the front from one bill to the other ---
    if landed.all() and st["fig"] < 1.0:
        left, right = (1.0 if goal[0] > 0 else 0.0), (2.0 if goal[1] > 0 else 3.0)
        if goal[0] < 0 and goal[1] < 0:
            right = -1.0
        way = st["fig"] if st["from"] == 0 else 1 - st["fig"]
        deep = np.square(z - 1.3)
        for lag, big in ((0.0, 0.23), (0.10, 0.15), (0.19, 0.10)):
            t = way - lag * (1 if st["from"] == 0 else -1)
            if not 0 <= t <= 1:
                continue
            u = (left + (right - left) * t) % 4
            e, r = int(u), 2.6 * (u % 1.0) - 1.3
            at = ((-1.3, r), (r, 1.3), (1.3, -r), (-r, -1.3))[e]
            d = np.square(x - at[0]) + np.square(y - at[1]) + deep
            rgb[d < (big + 0.09) ** 2] = 0
            put(rgb, c["fig"] + 0.06, (d < big**2) * alive * (1.0 if lag == 0 else 0.6))

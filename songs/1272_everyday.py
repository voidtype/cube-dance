"""Breakfast in a chrome toaster, every day. Until the drop the bread is only a low, dim block in the bottom
third of the frame, with a dull red element bar or two above it, a chrome lever dot ticking down the right
front post and steam (the clear tones of the tune) climbing off it.

Then one dark beat, and the pop: two solid golden slices shoot up the front posts, meet over the front top
rail, hang there jumping with the kick, and fling across each other and down the far side, while the element
under them burns solid red. Eight beats later they go again. Each drop has its own breakfast: plain gold, then
strawberry jam down both posts, then blueberry, then one post of each. Between drops the slices only hop.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Everyday", "artist": "Netsky", "bpm": 173.72, "seconds": 318}
SWATCHES = {"bread": "#ffa040", "gold": "#ff9c14", "crust": "#a02800", "wire": "#ff1800", "chrome": "#cfe6ff",
            "jam": "#ff0050", "blueberry": "#4a30ff"}
TOPPINGS = (("gold", "gold"), ("jam", "jam"), ("blueberry", "blueberry"), ("blueberry", "jam"))  # left post, right post
ROUND = 8.0   # beats from one pop to the next
HALF = 1.86   # half a slice, in metres along the frame


def setup(cube):
    at = Place(cube)
    x, y = cube.xyz[:, 0], cube.xyz[:, 1]
    faces = []
    for sign, power in ((1, 1.0), (-1, 0.5)):
        i = np.flatnonzero(at.z * sign > 0.72)
        X, Y = x[i], y[i]
        post = (np.abs(X) > 0.94) & ((Y < 0.94) | (np.abs(X) > np.abs(Y)))
        # Metres from the foot of the left post, up it, over the top and down the right one: 0 to 7.8
        way = np.where(post, np.where(X < 0, Y + 1.3, 6.5 - Y), 3.9 + X)
        rail = (Y < -0.94) & (np.abs(X) < 0.94)
        faces.append({"i": i, "way": np.stack((way, 7.8 - way)).astype(np.float32), "post": post & ~rail, "rail": rail,
                      "arch": ~rail, "up": at.up[i].astype(np.float32), "x": X, "right": X > 0, "power": power,
                      # three wide element bars on each post, above the bread
                      "bar": np.where(post & (at.up[i] > 0.40) & (((at.up[i] - 0.40) * 5) % 1.0 < 0.62),
                                      np.floor((at.up[i] - 0.40) * 5), -1).astype(int)})
    return {"faces": faces, "hero": Hero("lead", 450, 1500), "score": Score(), "clock": 0.0, "kick": 0.0,
            "snare": 0.0, "notch": 0, "dot": 0.95, "click": 9.0, "heat": 0.0, "full": 0.0, "hop": 9.0, "leg": 0, "n": 0,
            "puffs": np.full(6, 9.0), "side": np.zeros(6), "puff": 0, "song": None, "starts": ()}


def marked(f, s, st):
    """Beats to the next chorus and since the last, which one that was, and whether it's still going."""
    song = f.track if f.track and f.track.phrase else None
    if song:
        parts = song.phrases
        if st["song"] != (song.id, len(parts)):
            st["song"] = (song.id, len(parts))
            st["starts"] = [b.time for a, b in zip(parts, parts[1:]) if b.kind == "chorus" != a.kind]
        starts, here = st["starts"], song.elapsed
        if starts:
            n = sum(t <= here for t in starts)
            return ((starts[n] - here) / s.span if n < len(starts) else 99.0,
                    (here - starts[n - 1]) / s.span if n else 999.0, n, song.phrase.kind == "chorus")
    return s.togo, s.since, s.drops, s.storm > 0.5


def ease(q):
    q = min(1.0, max(0.0, q))
    return 1 - (1 - q) ** 3


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, float(s.drive)
    togo, since, nth, chorus = marked(f, s, st)
    if f.discontinuity:
        st["puffs"][:] = 9
        st["hop"] = st["click"] = 9.0
    alive = min(1.0, 4 * float(f.energy))
    st["clock"] += beats
    for k in ("puffs", "hop", "click"):
        st[k] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap and st["snare"] < 0.2 else st["snare"] * np.exp(-beats / 0.45)
    if nth != st["n"]:
        st["n"] = nth
    elif s.drop and since > 4:           # the weight is back but it isn't the drop: a click and a cloud of steam
        st["click"] = 0.0
        st["puffs"][:4], st["side"][:4] = (0.0, 0.0, -0.5, -0.5), (-1, 1, -1, 1)
    popping = nth > 0 and (chorus or since < 32) and drive > 0.3
    again = nth > 0 and not popping      # loud bits after a drop: the slices hop one at a time
    # It all sinks and dulls before a pop, and the last beat is black
    hush = float(np.clip((togo - 1) / 9, 0, 1)) if togo < 10 else 1.0
    dark = 0.0 if togo < 1 else 1.0
    st["heat"] += (0.3 + 0.4 * drive + 0.3 * ear.rumble * drive - st["heat"]) * (1 - np.exp(-beats / 1.5))
    st["full"] += (popping - st["full"]) * (1 - np.exp(-beats / (0.06 if popping else 1.0)))
    full, kick = st["full"], st["kick"] * drive
    light = 1.0 if since < 4 else float(s.light)
    if ear.beat and int(ear.beats) % 2 == 0:
        st["hop"], st["leg"] = 0.0, 1 - st["leg"]
    names = TOPPINGS[(max(nth, 1) - 1) % 4]

    for k, face in enumerate(st["faces"]):
        i, up, power = face["i"], face["up"], face["power"] * alive
        out = np.zeros((len(i), 3), np.float32)
        # --- the element: wide bars up the posts, one after the other, dull red until the pop
        step = (face["bar"] + 3 - int(st["clock"] * (1 if drive > 0.5 else 0.25)) % 3) % 3 == 0
        warm = (face["bar"] >= 0) * (0.13 + 0.30 * step * (1 + 0.5 * st["snare"])) * st["heat"] * hush
        out += c["wire"] * (warm * (1 - full))[:, None]
        # --- the bread waiting in its slot: the bottom third, dim, with two wide grill marks
        if full < 0.95:
            line = 0.27 - 0.14 * (1 - hush) + 0.05 * kick
            grill = np.abs(np.abs(face["x"]) - 0.50) < 0.16
            low = (up < line) & ~grill
            crust = up > line - 0.06
            glow = (0.20 + 0.13 * kick + 0.10 * st["heat"]) * (0.35 + 0.65 * hush) * (1 - full)
            out[low] = 0
            out += np.where(crust[:, None], c["crust"], c["bread"]) * (low * glow)[:, None]
        if again and drive > 0.4:        # one slice at a time jumps half way up its post
            p = st["hop"]
            top = 0.27 + 0.42 * max(0.0, 4 * p / 2 * (1 - p / 2)) if p < 2 else 0.27
            on = face["post"] & (face["right"] == bool(st["leg"])) & (up < top) & (up > top - 0.34)
            out[on] = np.where((up[on] > top - 0.07)[:, None], c[names[st["leg"]]], c["gold"]) * (0.62 * hush * drive)
        # --- the pop
        if full > 0.02:
            p = (since + 4.0 * k) % ROUND if since >= 8 or not k else since  # the back takes turns with the front
            if p < 4.5:
                middle = -HALF + (2 * HALF + 0.09) * ease(p / 0.9) - 0.16 * st["kick"] * (p > 1)
            else:
                middle = HALF + 0.09 + 7.9 * min(1.0, (p - 4.5) / 1.8) ** 1.6
            slot = 0.55 + 0.45 * st["kick"] + 0.3 * (p > 6)
            out += c["wire"] * (face["rail"] * slot * full)[:, None]
            coat = np.zeros(len(i), bool)
            for j in (0, 1):
                q = face["way"][j] - middle
                on = face["arch"] & (np.abs(q) < HALF)
                mark = np.abs(np.abs(q) - 0.85) < 0.13             # two wide grill marks, black
                end = np.abs(q) > HALF - 0.14
                coat |= on & ~end & ~mark
                out[on] = np.where(end[on][:, None], c["crust"], 0.0) * full
            tone = np.tile(c["gold"], (len(i), 1))
            run = 1.0 - 1.1 * ease((since - 0.2) / 1.5)            # the topping runs down from the top
            sauced = face["post"] & (up > run)
            tone[sauced] = np.where(face["right"][sauced][:, None], c[names[1]], c[names[0]])
            out += tone * (coat * (0.80 + 0.25 * st["kick"]) * full)[:, None]
        rgb[i] += out * (power * light * dark)

    # --- steam: the clear tones of the tune, climbing the front and in along the top ---
    if h.note:
        i = st["puff"] % 6
        st["puffs"][i], st["side"][i] = 0.0, (-1, 1)[st["puff"] % 2]
        st["puff"] += 1
    face = st["faces"][0]
    steam = np.zeros(len(face["i"]), np.float32)
    for age, side in zip(st["puffs"], st["side"]):
        if 0 <= age < 3.2 and side:
            q = face["way"][0 if side < 0 else 1] - (1.1 + 0.85 * age)
            steam = np.maximum(steam, face["arch"] * (np.abs(q) < 0.13 + 0.05 * age) * np.exp(-age / 1.8))
    steam *= alive * float(max(s.hero_light, since < 4)) * dark * (0.75 - 0.25 * full)
    rgb[face["i"]] *= (1 - np.minimum(1, 1.2 * steam))[:, None]
    rgb[face["i"]] += c["chrome"] * steam[:, None]

    # --- the lever: a tick a beat down the right front post, and slammed down by a click ---
    if ear.beat or drive < 0.5 and int(st["clock"] / 2) != int((st["clock"] - beats) / 2):
        st["notch"] = (st["notch"] + 1) % 8
    goal = 0.93 - 0.075 * st["notch"] if togo > 9 else 0.40 + 0.05 * togo
    if st["click"] < 4:
        goal = 0.36 if st["click"] < 1.5 else 0.93
    st["dot"] += (goal - st["dot"]) * (1 - np.exp(-beats / 0.10))
    big = 0.045 + 0.05 * (st["click"] < 4)
    knob = (np.abs(face["up"] - st["dot"]) < big) & face["post"] & face["right"]
    rgb[face["i"][knob]] = c["chrome"] * (alive * dark * (0.85 - 0.85 * full) + 0.0) + rgb[face["i"][knob]] * full

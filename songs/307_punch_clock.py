"""A factory punch clock, day four of seven. Three posts are already stamped, a column of small red notches on
each. On the fourth, the near one, a cream card drops into the slot on every kick and the snare bites a red
notch out of it before it falls away. Above and below, a steel blue clock hand ticks round, one jerk a beat,
and a punched paper tape along the floor moves on a hole for each note of the tune.

Every eight bars the shift changes: two posts taking turns, cards shot along the rails, crossed pairs. When the
weight comes back, four long cards slam down together and one hole is punched clean through them, post after
post, starting with the fourth, while red scraps fly out along the frame. In the quiet it's the night watch:
the hand glides and one card sinks slowly to the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hugh Hardie - 7 Tunes in 7 Days - 04 - Day 4 - Cnk", "artist": "", "bpm": 174.0, "seconds": 223}
SWATCHES = {"card": "#fff0cc", "red": "#ff0c18", "steel": "#2a8cff"}
SHIFTS = (((1,),), ((1,), (0,)), ((4, 5), (6, 7)), ((1, 3), (0, 2)))  # which slots work, in turns
ROUND = (1, 0, 3, 2)  # the order the big hole goes through the posts
LONG = 0.36


def setup(cube):
    x, y, z = np.clip(cube.xyz01, 0, 1).T
    left, right, back, near, low, top = x < 0.14, x > 0.86, z < 0.14, z > 0.86, y < 0.14, y > 0.86
    post = (left | right) & (back | near)
    slots = [(left & near, 1 - y), (right & near, 1 - y), (right & back, 1 - y), (left & back, 1 - y),
             (low & near, x), (top & right, 1 - z), (top & near, x), (low & right, z)]
    slots = [(np.flatnonzero(m), q[m].astype(np.float32)) for m, q in slots]
    tape = low
    round_ = np.select([near, right, back], [x, 2 - z, 3 - x], 3 + z)  # round the floor square, 0 to 4
    hole = [(np.abs(y - 0.5) + np.abs(x - a) + np.abs(z - b)).astype(np.float32)
            for a, b in ((0, 1), (1, 1), (1, 0), (0, 0))]
    stamps = post & (((y - 0.17) / 0.083) % 1.0 < 0.30) & ~low & ~top
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "slots": slots, "y": y, "post": post,
            "tape": tape, "round": round_.astype(np.float32), "hole": hole, "stamps": stamps,
            "row": np.floor((y - 0.17) / 0.083).astype(int), "rails": low | top,
            "angle": (np.arctan2(x - 0.5, z - 0.5) / (2 * np.pi)).astype(np.float32),
            "cards": {}, "drums": 0.0, "at_work": False, "count": 0, "beat": 0, "turn": 0, "done": 0, "fed": 0.0, "feed": 0.0, "hand": 0.0, "to": 0.0,
            "slam": 99.0, "rest": 0.0, "night": 0.0, "sink": 0.0, "clunk": 0.0}


def card(f, rgb, slot, start, light, bite):
    """A card from start on, along its slot, with a red notch bitten out of the middle."""
    where, q = slot
    on = (q > start) & (q < start + LONG)
    rgb[where[on]] = f.colour["card"] * light
    if bite > 0.01:
        mid = np.abs(q - start - LONG / 2)
        rgb[where[mid < 0.075]] = 0
        rgb[where[mid < 0.05]] = f.colour["red"] * bite


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cards"], st["slam"], st["beat"], st["rest"], st["done"] = {}, 99.0, 0, 0.0, 0
    alive = min(1.0, 4 * f.energy)
    y, post = st["y"], st["post"]
    # At work while there are drums, even thin ones. A bridge without its low end is the night shift.
    st["drums"] = min(3.0, st["drums"] * np.exp(-beats / 4) + 0.7 * (ear.kick or ear.snap))
    song = f.track.phrase if f.track else None
    resting = s.drive < 0.45 and (song is None or song.kind == "bridge")
    working = st["drums"] > (0.35 if st["at_work"] else 1.0) and alive > 0.2 and not resting
    st["at_work"] = working

    # The weight coming back after a rest is a big punch too, whatever the deck calls it
    st["count"] = 0 if f.discontinuity else st["count"] + int(ear.beat)
    back = working and st["rest"] > 10 and (ear.beat or ear.kick) and st["count"] > 48 and s.togo > 16 and st["slam"] > 16
    st["rest"] = st["rest"] + beats if not working else 0.0 if ear.beat or ear.kick else st["rest"]
    st["slam"] += beats
    if s.drop or back:
        st["slam"], st["beat"], st["cards"], st["done"] = 0.0, 0, {}, 0
    elif ear.beat and working:
        st["beat"] += 1
    slam = st["slam"]
    st["night"] += (float(not working) - st["night"]) * (1 - np.exp(-beats / 1.5))
    night = st["night"]

    # --- the days already stamped
    fourth = 0.0 if s.drops == 0 else 1.0
    seen = st["stamps"].copy()
    near = np.zeros_like(seen)
    near[st["slots"][1][0]] = True
    if not fourth:
        seen &= ~near | (st["row"] < st["done"])
    rgb[seen] += c["red"] * (0.20 * alive * (1 - 0.6 * night))

    # --- the clock hand: a blade from the middle of the cube that jerks on, and rocks back a little
    if ear.beat and working:
        st["to"] = np.floor(st["to"] * 16 + 1.01) / 16
    elif not working:
        st["to"] += beats / 32
    st["hand"] += (st["to"] - st["hand"]) * (1 - np.exp(-beats / 0.06))
    gap = np.abs((st["angle"] - st["hand"] + 0.5) % 1.0 - 0.5)
    hand = (gap < 0.020) & st["rails"]
    tail = (np.abs(gap - 0.5) < 0.010) & st["rails"]
    rgb[hand] += c["steel"] * (0.95 * alive)
    rgb[tail] += c["steel"] * (0.5 * alive)

    # --- the lever: a steel bar down the near corner's rails that clunks on the snare
    st["clunk"] = 1.0 if ear.snap else st["clunk"] * np.exp(-beats / 0.25)
    if working and slam > 4:
        where, q = st["slots"][5]
        lever = (q < 0.30 * st["clunk"])
        rgb[where[lever]] = c["steel"] * (0.8 * alive)

    # --- cards
    plan = SHIFTS[(st["beat"] // 32 + (3 if fourth else 0)) % 4]
    if working and slam > 3.5:
        if ear.kick or ear.beat and not st["cards"]:
            group = plan[st["turn"] % len(plan)]
            if all(k not in st["cards"] or st["cards"][k][1] is not None for k in group):
                st["turn"] += 1
                for k in group:
                    st["cards"][k] = [0.0, None]
        if ear.snap:
            for k, one in st["cards"].items():
                if one[1] is None and one[0] > 0.2:
                    one[1] = 0.0
                    if k == 1:
                        st["done"] = st["done"] % 8 + 1
    keep = {}
    for k, one in st["cards"].items():
        one[0] += beats
        if one[1] is None and one[0] > 3:  # no snare came, so the clock bites by itself
            one[1] = 0.0
        d = min(1.0, one[0] / 0.4) ** 2
        start = -LONG + d * (0.32 + LONG)
        bite, light = 0.0, 0.62 + 0.38 * np.exp(-one[0] / 0.4)
        if one[1] is not None:
            one[1] += beats
            bite = 1.0
            if one[1] > 0.6:
                start += 2.2 * (one[1] - 0.6) ** 2 + 0.5 * (one[1] - 0.6)
        if start < 1:
            keep[k] = one
            card(f, rgb, st["slots"][k], start, light * alive, bite)
    st["cards"] = keep

    # --- the night watch: one card, sinking
    st["sink"] = (st["sink"] + beats / 20) % 1.0 if night > 0.3 else 0.0
    if night > 0.05:
        card(f, rgb, st["slots"][1 if not fourth else 0], -LONG + st["sink"] * (1 + LONG), 0.45 * night * alive, 0.0)
    rgb *= s.light

    # --- the big punch
    if slam < 7:
        fall = min(1.0, slam / 0.22)
        out = float(np.clip((slam - 4.5) / 1.6, 0, 1)) ** 2  # then the four cards drop out through the floor
        long_ = post & (y > 1 - fall) & (y < 1.02 - out * 1.05)
        rgb[long_] = c["card"] * (0.80 + 0.20 * np.exp(-slam / 0.5))
        for i, p in enumerate(ROUND):
            t = slam - 0.3 - 0.5 * i
            if t < 0:
                continue
            far = st["hole"][p]
            rgb[(far < 0.115) & post] = 0
            rgb[(far < 0.17) & (far >= 0.115) & post & (y < 1.02 - out * 1.05)] = c["red"]
            front = 0.17 + 1.3 * t
            if t < 1.5:  # scraps, thrown out along the frame
                scraps = (np.abs(far - front) < 0.05) | (np.abs(far - front * 0.72) < 0.03)
                rgb[scraps & (far > 0.17)] = c["red"]

    # --- the tape: cream with holes in it, one hole further for each note
    if h.note:
        st["feed"] += 0.125
    st["fed"] += (st["feed"] - st["fed"]) * (1 - np.exp(-beats / 0.07))
    u = st["round"] - st["fed"]
    paper = st["tape"] & (u * 4 % 1.0 < 0.55) & (u % 2.0 < 1.25)
    if slam > 3.5 and working and 4 in plan[0]:  # the cards need the near rails
        paper = paper & (st["round"] > 2)
    busy = 0.10 + 0.90 * h.level * (0.4 + 0.6 * h.shine)
    rgb[paper] = np.maximum(rgb[paper], c["card"] * (busy * alive * s.hero_light * (0.75 if working else 0.55)))
    np.clip(rgb, 0, 1, out=rgb)

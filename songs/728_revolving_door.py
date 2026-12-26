"""A revolving door on a smart street. Four tall panes of pale glass turn about the middle of the cube, and
between them walk the guests: a drab grey block goes in on the left and comes out on the right in
tangerine sequins. Kicks light the brass threshold, claps light the lamps over the door. On the drop the
door spins the other way at double speed with every compartment full, and each string stab flings a stripe of gold
up all four posts, where the stripes pile up. Later the door goes round in hard clicks, one a beat, then splits at the waist so
top and bottom turn against each other, which is how the last drop starts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lola's Theme - Radio Edit", "artist": "The Shapeshifters", "bpm": 124.0, "seconds": 207}
SWATCHES = {"sequin": "#ff4a00", "drab": "#5b6674", "gold": "#ffb000", "glass": "#a8dcff"}


def setup(cube):
    at = Place(cube)
    x, y, z, up = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z, at.up))
    post = (np.abs(x) > .74) & (np.abs(z) > .74)
    stand = np.flatnonzero(post)
    who = (np.where(z > 0, 0, 2) + (x > 0)).astype(int)
    return {"stand": stand, "stand_up": up[stand], "stand_who": who[stand], "hero": Hero("stab", 450, 2000), "score": Score(), "x": x, "z": z, "up": up,
            "angle": (np.arctan2(z, x) / (np.pi / 2)).astype(np.float32), "grain": at.grain,
            "sill": (up < .13) & ~post, "lamps": (up > .87) & ~post,
            "along": np.where(np.abs(z) > np.abs(x), x, z).astype(np.float32),
            "ph": 0.0, "turn": 0.0, "tick": 0.0, "gold": [], "since": 9.0, "next": 0, "kick": 0.0, "snap": 0.0,
            "full": 0.0, "glint": 0.0, "speed": 0.0}


def put(rgb, colour, amount):
    rgb += np.asarray(amount, np.float32)[:, None] * colour


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear = s.ear
    db = f.dt / s.span
    if f.discontinuity:
        q["gold"].clear()
    if s.drop:
        q["ph"] = 0.0
        q["gold"].clear()
    q["ph"] += db
    if ear.beat:
        q["ph"] += .5 * (round(q["ph"]) - q["ph"])
    n = int(q["ph"] + .08)
    alive = min(1.0, 3 * f.energy)
    hush = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 else 0.0
    drive = s.drive * (1 - hush)
    party = s.since < 32 or s.storm > .7
    q["kick"] = 1.0 if ear.beat else q["kick"] * np.exp(-db / .4)
    q["snap"] = 1.0 if ear.snap else q["snap"] * np.exp(-db / .5)
    kick, snap = q["kick"] * drive, q["snap"] * drive

    # --- how the door turns. One unit is a quarter turn, which brings the next pane round
    way = ("spin", "click", "split")[(n // 32 + (2 if s.drops >= 3 else 0)) % 3] if party else "stroll"
    pace = -.5 if way in ("spin", "split") else 0.0 if way == "click" else .25
    if s.drive < .4:
        way, pace = "drift", .06
    pace *= 1 - .7 * hush
    q["speed"] += (pace - q["speed"]) * (1 - np.exp(-db / .25))
    if way == "click":  # it stops dead between clicks
        if ear.beat:
            q["tick"] -= .5
        q["speed"] = 0.0
    move = q["tick"] * (1 - np.exp(-db / .12))
    q["tick"] -= move
    q["turn"] = (q["turn"] + db * q["speed"] + move) % 4
    up, x, z = q["up"], q["x"], q["z"]
    if way == "split":
        spot = q["angle"] - np.where(up > .5, q["turn"], -q["turn"])
    else:
        spot = q["angle"] - q["turn"]
    spot = spot % 4
    room = spot % 1  # 0 and 1 are at the panes

    # --- the guests. Every other compartment is taken, and all of them once it's a party
    q["full"] += (float(party) - q["full"]) * (1 - np.exp(-db / (.3 if party else 2)))
    half = (.23 + .03 * kick) * (1 - .65 * hush) * (.55 + .45 * drive if way == "drift" else 1)
    guest = np.abs(room - .5) < half * np.where(spot.astype(int) % 2 == 0, 1.0, q["full"] * .8)
    smart = (x > 0) | (party & (z > 0))
    q["glint"] = (q["glint"] + db * (.22 + .25 * ear.air)) % 1
    twinkle = (q["grain"] * 5 + q["glint"]) % 1
    sequin = np.where(twinkle < .12, 1.6, np.where(twinkle < .6, .85, .04))
    put(rgb, c["sequin"], guest * smart * sequin * (.75 + .25 * kick))
    put(rgb, c["gold"], guest * smart * (twinkle < .12) * .6)
    cloth = (up * 13 + x * 3) % 1 < .5
    put(rgb, c["drab"], guest * ~smart * cloth * .75)

    # --- threshold and lamps
    if drive > .05:
        plate = np.abs(q["along"]) < .2 + .4 * kick
        put(rgb, c["gold"], q["sill"] * (up < .07) * plate * kick * .8)
        lamp = ((q["along"] + 1) * 4 + .5 * (n % 2)) % 1 < .4
        put(rgb, c["gold"], q["lamps"] * (z > .8) * lamp * snap)

    # --- the glass
    width = .045 + .035 * ear.rumble * s.drive
    pane = (room < width) | (room > 1 - width)
    rgb[pane] *= .1
    put(rgb, c["glass"], pane * (.55 + .3 * ear.rumble) * (1 - .4 * hush))
    rgb *= s.light

    # --- the strings: gold flung up the posts, one stripe above another
    q["since"] += db
    if h.note and q["since"] > .22:
        q["since"] = 0.0
        q["next"] += 1
        posts = (0, 1, 2, 3) if party else ((0,), (1,), (0, 3), (1, 2))[q["next"] % 4]
        q["gold"] = q["gold"][-5:] + [[0.0, .14 + .15 * (q["next"] % 6), posts]]
    live = []
    stand, tall = q["stand"], q["stand_up"]
    bars, hot = np.zeros(len(stand), np.float32), np.zeros(len(stand), np.float32)
    for g in q["gold"]:
        g[0] += db
        if g[0] < 3.2:
            live.append(g)
            y = g[1] * (1 - np.exp(-g[0] / .12))
            tail = (tall < y + .055) & (tall > y - .055 - .5 * np.exp(-g[0] / .15))
            which = np.zeros(4, bool)
            which[list(g[2])] = True
            here = tail & which[q["stand_who"]]
            fade = np.clip(1.25 - g[0] / 2.6, 0, 1) * (1 - .5 * hush) * s.hero_light
            bars = np.maximum(bars, here * fade)
            hot = np.maximum(hot, here * .5 * np.exp(-g[0] / .3) * s.hero_light)
    q["gold"] = live
    if live:
        rgb[stand] = (rgb[stand] * np.where(bars > 0, .15, 1)[:, None] + bars[:, None] * c["gold"] + hot[:, None] * c["glass"])
    rgb *= alive
    np.minimum(rgb, 1, out=rgb)

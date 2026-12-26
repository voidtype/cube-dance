"""Ten fingers on a wall. Each piano chord presses three short ivory bars into the top edge, placed by
how high it sounds, and each bar drops a slim gold shadow that lands on the floor beneath and stays, so the
riff writes itself round the foot of the cube. Under it the kick knocks
red felt hammers up the two front posts. At the drop the hands jump an octave and all the shadows
stand up: each chord throws gold pillars up three of the posts, at three heights, with ivory tips. Then the
piano turns over and they hang from the ceiling, and the second drop plays both hands against each other.
In the long breakdown the light sinks, and the shadows on the floor stretch slowly up the four posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pjanoo - Radio Edit", "artist": "Eric Prydz", "bpm": 126, "seconds": 158}
SWATCHES = {"ivory": "#fff0d2", "gold": "#ff9a00", "felt": "#a80018"}
KEYS = 10


def setup(cube):
    x, y, z = cube.xyz.T
    side = np.argmax(np.stack((z, x, -z, -x)), axis=0)
    along = np.stack((x, -z, -x, z))[side, np.arange(cube.n)]
    lap = (side + 0.5 + along / 2.62) % 2 * KEYS / 2  # ten keys over two edges, and again on the far side
    post = (x > 0) * 1 + (z > 0) * 2
    post = np.array([0, 1, 3, 2])[post]  # going round
    return {"hero": Hero("stab", 300, 1800), "tune": Hero("lead", 330, 1250), "score": Score(), "at": Place(cube),
            "key": np.floor(lap).astype(int) % KEYS, "in": lap % 1, "up": ((y / 1.31 + 1) / 2).astype(np.float32),
            "column": (np.abs(x) > 1.0) & (np.abs(z) > 1.0), "post": post, "top": y > 1.02, "floor": y < -1.02,
            "press": np.zeros(KEYS), "fall": np.full(KEYS, 9.0), "stay": np.zeros(KEYS), "last": 0,
            "age": np.full(4, 9.0), "tall": np.zeros(4), "stand": 0.0, "swap": 0.0, "n": 0, "wait": 9.0, "dusk": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    tune = st["tune"].hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    up, key, inn = st["up"], st["key"], st["in"]
    if f.discontinuity:
        st["stay"][:] = 0
        st["fall"][:] = st["age"][:] = 9.0
        st["stand"], st["wait"], st["dusk"] = 0.0, 9.0, 0.0

    storm = s.storm > 0.5
    st["stand"] += (float(storm) - st["stand"]) * (1 - np.exp(-beats / (0.05 if storm else 1.0)))
    stand = st["stand"]

    # --- a chord: three fingers go down -------------------------------------------------
    st["press"] *= np.exp(-beats / (0.45 + 0.5 * h.on))
    st["fall"] += beats
    st["age"] += beats
    st["stay"] *= np.exp(-beats / (5.0 if storm else 16.0))
    st["wait"] += beats
    # In the thick of the mix single chords can't be told apart, so there the hands come down with the beat
    if alive > 0.1 and (h.note and st["wait"] > 0.35 or ear.beat and st["wait"] > (0.8 if s.drive > 0.5 else 1.6)):
        st["wait"] = 0.0
        low = int(np.clip(tune.pitch * KEYS, 0, KEYS - 1))
        if low == st["last"]:
            low = (low + 1) % KEYS
        st["last"], st["n"] = low, st["n"] + 1
        chord = np.array([low, low + 3, low + 7 - st["n"] % 2]) % KEYS
        st["press"][:] *= 0.25
        st["press"][chord] = 1.0
        st["fall"][chord] = 0.0
        # and in the drop, three pillars. The post left out moves on with every chord.
        posts = (st["n"] + np.arange(3)) % 4
        st["age"][posts] = 0.0
        st["tall"][posts] = 0.38 + 0.6 * np.sort(chord)[[0, 2, 1]] / (KEYS - 1)
    if s.drop:
        st["age"][:], st["tall"][:] = 0.0, 1.0

    # --- the shadows: they fall, land on a floor key and stay ------------------------------
    down = np.clip(st["fall"] / 0.9, 0, 1.4) ** 2  # a beat to reach the floor, faster and faster
    landed = (st["fall"] > 0.86) & (st["fall"] < 8)
    st["stay"] = np.where(landed & (st["fall"] - beats <= 0.86), 1.0, st["stay"])
    turned = storm and s.scene % 2 == 1  # the piano upside down
    where = 1 - up if turned else up
    top, floor = (st["floor"], st["top"]) if turned else (st["top"], st["floor"])
    slim = (inn > 0.20) & (inn < 0.80)
    d = down[key]
    drip = (np.abs(where - (1 - d)) < 0.07) * slim * (st["fall"][key] < 0.95) * ~top
    fresh = np.clip(1 - (st["fall"] - 0.86) / 0.5, 0, 1) * landed
    rest = floor * slim * np.maximum(0.60 * st["stay"], fresh)[key]
    quiet = 1 - stand
    rgb += c["gold"] * ((drip * 0.9 + rest) * alive * (0.50 + 0.50 * quiet))[:, None]
    # Dusk: with the beat gone, the shadows creep up the posts, in the ten slats of the keys
    st["dusk"] += (min(1.0, s.calm / 64) - st["dusk"]) * (1 - np.exp(-beats / (4.0 if s.calm else 0.5)))
    if st["dusk"] > 0.03:
        far = st["dusk"] * (0.55 + 0.35 * st["stay"][(st["post"] * 3) % KEYS])
        slat = st["column"] * (up < far) * ((up * 10) % 1.0 < 0.72)
        rgb += c["gold"] * (slat * (0.30 + 0.45 * (far - up < 0.1)) * quiet * alive)[:, None]
    # Felt: a thin red hammer line between the keys, on the kick
    felt = top * (np.abs(inn - 0.02) < 0.06) * ear.thump * s.drive
    rgb += c["felt"] * (felt * 0.8 * alive)[:, None]

    # The hammers behind the front posts, struck by the kick until the pillars take over
    knock = st["column"] * (st["post"] >= 2)
    high = 0.30 + 0.32 * ear.thump
    slat = knock * (up > 0.10) * (up < high) * ((up * 20) % 1.0 < 0.66)
    rgb += c["felt"] * (slat * (0.45 + 0.55 * ear.thump + 0.4 * (high - up < 0.07)) * min(1.0, 1.4 * s.drive) * quiet * alive)[:, None]

    # --- the pillars ----------------------------------------------------------------------
    if stand > 0.02:
        age = st["age"]
        rise = 1 - np.exp(-age / 0.07)
        sink = np.exp(-np.maximum(age - 0.8, 0) / 2.6)
        high = st["tall"] * rise * sink
        glow = 0.50 + 0.50 * np.exp(-age / 0.7)
        p = st["post"]
        if s.drops >= 2:  # both hands: neighbours come from opposite ends
            place = np.where((p + s.scene) % 2 == 0, up, 1 - up)
        else:
            place = where
        reach = high[p] - place
        body = st["column"] * (reach > 0) * (high[p] > 0.06)
        tip = st["column"] * (np.abs(reach) < 0.045) * (high[p] > 0.06)
        # hollow lower down, so the head of each pillar leads
        shade = np.clip(1 - reach * 0.9, 0.36, 1)
        rgb += c["gold"] * (body * shade * glow[p] * stand * alive * 1.1)[:, None]
        rgb *= s.light
        rgb += c["ivory"] * (tip * glow[p] * stand * alive * 1.1 * s.light)[:, None]
    else:
        rgb *= s.light

    # --- the ten fingers, always on top. In the drop they play in octaves. -------------------
    press = st["press"]
    if stand > 0.5:
        press = np.maximum(press, 0.7 * np.roll(press, 5))
    bar = top * (inn > 0.12) * (inn < 0.88) * press[key]
    rgb *= 1 - 0.8 * np.minimum(bar, 1)[:, None]
    rgb += c["ivory"] * (bar * alive * s.hero_light * 1.15)[:, None]

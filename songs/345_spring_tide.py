"""The moon hauling the sea.

A silver moon, only a crescent at first, slides slowly round the top of the cube. A bulge of deep blue
water follows it from post to post, always a little late, always leaning up to reach. Each sung note
drops a rose-coloured ring from the moon into the sea. The drop is the spring tide: the water stands up,
touches the moon, and turns silver from the top down. Later there are two tides at once, a moon that
leaves its rail and rolls right round the frame, and a sea that slops from side to side. The second
drop turns the world over: the sea hangs from the ceiling and the moon runs along the floor.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Midnight Love", "artist": "Dimension", "bpm": 174.0, "seconds": 299}
SWATCHES = {"silver": "#e2ecff", "deep": "#0626e8", "crest": "#20b4ff", "rose": "#ff4f8f"}
KNOBS = {"tide": Knob(1.0, 0.3, 1.3), "moon": Knob(1.0, 0.4, 1.4)}


def rail(turn):
    """A point on the square of side 2.6, and the way it's going. One turn is once round."""
    u = turn % 1.0 * 4
    k, a = int(u) % 4, (u % 1.0) * 2.6 - 1.3
    spot = ((a, 1.3), (1.3, -a), (-a, -1.3), (-1.3, a))[k]
    way = ((1, 0), (0, -1), (-1, 0), (0, 1))[k]
    return np.array(spot), np.array(way, float)


def setup(cube):
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube),
            "x": cube.xyz[:, 0].astype(np.float32), "y": cube.xyz[:, 1].astype(np.float32),
            "z": cube.xyz[:, 2].astype(np.float32), "moon": 0.10, "sea": 0.02, "full": 0.0, "since": 999.0,
            "flip": 1.0, "rings": [], "swells": [], "level": -1.05, "reach": 0.5, "two": 0.0, "roll": 0.0,
            "slop": 0.0, "hush": 0.0, "slow": 0.0, "voice": 0.0, "scene": 0, "count": 0, "glint": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear(), st["swells"].clear()
        st.update(since=999.0, count=0, flip=1.0, hush=0.0, slow=0.0)
    alive = min(1.0, 3 * f.energy)
    st["since"] += beats

    # The chorus floods. So does a beat that lands hard after the low end has been away.
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.audio.level * 0.3
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-f.dt / 6.0))
    if ear.rumble < 0.45:
        st["hush"] += beats
    surge = s.drops > 0 and s.since > 24 and st["since"] > 24 and st["hush"] > 6 and (ear.beat or ear.kick) \
        and ear.rumble > 0.55 and loud > 1.15 * st["slow"]
    if ear.rumble > 0.55:
        st["hush"] = 0.0 if surge else max(0.0, st["hush"] - 2 * beats)
    if s.drop or surge:
        st["since"] = 0.0
        st["count"] += 1
        if s.drop:
            late = f.track is not None and (f.track.progress or 0) > 0.5  # mixed in after the first one
            st["flip"] = -1.0 if s.drops % 2 == 0 or late else 1.0
        st["rings"].clear(), st["swells"].clear()
        st["sea"] = st["moon"]
    t = st["since"]
    power = max(s.drive, 1.0 if t < 16 else 0.0)
    flooded = power if st["count"] else 0.0
    scene = (int(t // 32) + st["count"] - 1) % 4 if st["count"] and flooded > 0.4 else -1
    if t < 32 and st["count"]:
        scene = 0

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- where the moon is ---
    st["moon"] = (st["moon"] + beats * (0.012 + 0.020 * power + 0.022 * flooded)) % 1.0
    lag = (st["moon"] - st["sea"] + 0.5) % 1.0 - 0.5
    st["sea"] = (st["sea"] + lag * (1 - np.exp(-beats / (3.0 if flooded < 0.4 else 1.2)))) % 1.0
    ease("two", scene == 1, 2.0)
    ease("roll", scene == 2, 3.0)
    ease("slop", scene == 3, 3.0)
    ease("full", 1.0 if flooded > 0.4 else 0.25 + 0.35 * s.drive, 6.0 if t > 2 else 0.3)
    y = st["y"] * st["flip"]
    x, z = st["x"], st["z"]
    (mx, mz), way = rail(st["moon"])
    my = 1.12
    if st["roll"] > 0.02:  # it leaves the top and rolls down one side and up the other
        (rx, ry), rway = rail(st["moon"] * 2)
        k = st["roll"]
        mx, my, mz = mx + (rx - mx) * k, my + (ry - my) * k, mz + (1.25 - mz) * k
    ease("voice", h.level * (1.0 if h.on else 0.4), 0.15)
    mx, my, mz = float(mx), float(my), float(mz)
    size = float(0.50 + 0.10 * flooded + 0.10 * st["voice"])
    away = np.sqrt(np.square(x - mx) + np.square(y - my) + np.square(z - mz))
    disc = np.clip((size - away) * 25, 0, 1)
    cut = float(0.35 + 1.1 * st["full"])  # the shadow slides off it as the tide grows
    shade = np.sqrt(np.square(x - mx - float(way[0]) * cut * size) + np.square(y - my - 0.25 * cut * size)
                    + np.square(z - mz - float(way[1]) * cut * size))
    moonlit = disc * np.clip((shade - size * 0.92) * 20, 0.06 + 0.94 * max(0.0, st["full"] - 0.85) / 0.15, 1)

    # --- the sea ---
    ease("level", -1.12 + 0.22 * s.drive + 0.18 * ear.lift + (0.15 if scene == 0 else 0.0) - 0.15 * (scene == 2),
         4.0 if t > 1 else 0.2)
    ease("reach", 0.45 + 0.35 * s.drive + 0.5 * ear.lift + (1.15 if scene == 0 else 0.55 if scene == 1 else 0.0)
         - 0.4 * (scene == 2), 3.0 if t > 1 else 0.25)
    (wx, wz), _ = rail(st["sea"])
    wx, wz = float(wx), float(wz)
    near2 = np.square(x - wx) + np.square(z - wz)
    lean = np.exp(-near2 / 1.1)
    if st["two"] > 0.02:
        lean = lean + float(st["two"]) * np.exp(-(np.square(x + wx) + np.square(z + wz)) / 1.1)
    top = float(st["level"]) + float(st["reach"] * f.knob["tide"] * (1 - 0.8 * st["slop"])) * lean
    if st["slop"] > 0.02:  # the whole basin tips over and back once in four beats
        tip = float(np.sin(np.pi / 2 * (ear.beats + f.audio.beat)))
        top = top + float(st["slop"]) * (0.35 + 0.62 * tip * (0.8 * x + 0.6 * z))
    if ear.kick and power > 0.4:
        st["swells"] = st["swells"][-2:] + [0.0]
    if st["swells"]:
        ring = np.sqrt(near2)
        st["swells"] = [q + beats for q in st["swells"] if q < 3]
        for q in st["swells"]:
            top = top + float(0.26 * np.exp(-q / 1.3)) * np.exp(-np.square((ring - 1.5 * q) / 0.35))
    depth = top - y
    st["glint"] += beats * 0.25
    wet = np.clip(depth * 25, 0, 1)
    ripple = np.sin(3.1 * (x - z) + 5.0 * depth + float(6.283 * st["glint"]))
    body = wet * (0.60 * np.exp(-np.maximum(depth, 0) / 0.20) + 0.06 + 0.40 * (ripple > 0.86))
    crest = wet * np.clip((0.13 - depth) * 25, 0, 1)
    foam = crest * (g.grain > 0.55) * ear.crack * power

    # Spring tide: silver runs down through the water from where it touched
    turned = 0.0
    if t < 22:
        turned = np.clip((float(2.6 * max(0.0, t - 0.35)) - away) * 5, 0, 1) * float(np.clip((22 - t) / 8, 0, 1))
        front = np.exp(-np.square((float(2.6 * (t - 0.35)) - away) / 0.16)) * wet * (t < 3)
        column = wet * lean * float(np.exp(-t / 5.0))
        body = body * (1 + 0.4 * turned) + 0.75 * column
        crest = crest + front
    power_in = float(alive * (0.55 + 0.45 * power) * (1 + 0.25 * ear.rumble * power))
    on = np.flatnonzero(wet)
    blue, white, edge = body * (1 - turned), body * turned * 0.75 + foam * 0.7 + crest * turned * 0.7, crest * (1 - 0.6 * turned)
    paint = np.stack((blue[on], white[on], 0.85 * edge[on]), 1).astype(np.float32) * power_in
    rgb[on] += paint @ np.stack((c["deep"], c["silver"], c["crest"]))
    rgb *= s.light * (1 - 0.35 * h.shine * (t > 4))

    # --- the voice: rose rings fall from the moon to the water ---
    if h.note and alive > 0.2:
        st["rings"] = st["rings"][-2:] + [[0.0, mx, my, mz, h.pitch]]
    for r in st["rings"]:
        r[0] += beats
        gone = 1.15 * r[0]
        fall = np.sqrt(np.square(x - r[1]) + np.square(y - r[2]) + np.square(z - r[3])) - float(size + gone)
        band = np.clip((0.075 + float(0.04 * r[4]) - np.abs(fall)) * 30, 0, 1) * (depth < 0.02)
        lit = np.flatnonzero(band)
        rgb[lit] += c["rose"] * (band[lit] * float(np.exp(-r[0] / 1.6) * alive * s.hero_light))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 3.2]
    bright = (0.62 + 0.45 * st["voice"] + 0.35 * np.exp(-t / 2)) * f.knob["moon"] * alive * s.hero_light
    lit = np.flatnonzero(disc)
    rgb[lit] *= (1 - disc[lit])[:, None]
    rgb[lit] += c["silver"] * (moonlit[lit] * float(bright))[:, None]

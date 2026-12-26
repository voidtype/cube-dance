"""Tailgater. The front of the cube is a small car's rear-view mirror at night. An amber dot weaves along the
bottom rail, cold street light streams past down the sides, and in the top rail two white lamps glare a step
closer every bar while a black shadow eats the blue behind them. The bass is the lorry's engine: it rattles
the grille between the lamps and shoves the dot about, and the snare flashes the high beams.
At the drop the dot brakes and ducks into a corner, the lamps tear down both posts and past, and two red tail
lights shrink away into the dark, again and again, then the lorry side-swipes straight across the front.
At the second drop the small cars come back in a gang, and it's the red lights that run.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bullying (Original Mix) [Critical Music]", "artist": "Was A Be, Waeys", "bpm": 174, "seconds": 240}
SWATCHES = {"street": "#1440c8", "lamp": "#f2f6ff", "amber": "#ff8a00", "tail": "#ff0a12"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T / 1.3
    face = np.flatnonzero(z > 0.73)
    fx, fy = x[face], y[face]
    # Down each half of the mirror: 0 mid-top, 1 top corner, 3 bottom corner, 4 mid-bottom
    post = np.abs(fx) > 0.73
    way = np.where(post & (np.abs(fy) <= np.abs(fx)), 2 - fy, np.where(fy > 0, np.abs(fx), 4 - np.abs(fx)))
    rest = np.flatnonzero((z <= 0.73) & (np.abs(x) > 0.73))
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": at, "face": face,
            "x": fx.astype(np.float32), "y": fy.astype(np.float32), "way": way.astype(np.float32),
            "post": post, "low": fy < -0.73, "high": fy > 0.73, "rest": rest,
            "deep": z[rest].astype(np.float32), "roof": y[rest] > 0,
            "clock": 0.0, "near": 0.0, "car": 0.0, "aim": 0.3, "side": 1, "brake": 0.0, "beam": 0.0,
            "road": 0.0, "raged": False}


def spot(gap, size):
    """A hard-sided blob."""
    return np.clip((size - np.abs(gap)) / 0.05 + 0.5, 0, 1)


def grille(way, reach):
    """Chrome teeth between the lamps."""
    return ((way * 9) % 1 < 0.42) & (way < reach)


def mirror(st, c, out, phase, growl, gang, flip):
    """One overtaking, eight beats long: closing in, past, and away."""
    way = 4 - st["way"] if flip else st["way"]
    if phase < 4:  # closing in, faster and faster
        p = phase / 4
        q, size = 0.2 + 1.05 * p ** 1.5, 0.12 + 0.4 * p ** 1.5
        pair, col = spot(way - q, size * (1 + 0.35 * st["beam"])), c["lamp"]
        if gang:
            pair = np.maximum(pair, spot(way - q - 0.62 * (0.3 + p), size * 0.6))
            pair = np.maximum(pair, spot(way - q - 1.15 * (0.3 + p), size * 0.45))
            col = c["amber"]
        out += pair[:, None] * col
        out += (grille(way, q - size) * (0.3 + 0.7 * growl))[:, None] * col
    elif phase < 5:  # past: a long glare torn down both posts
        p = phase - 4
        head = 2.2 + 3.4 * p
        out += ((way < head) & (way > head - 2.4 + 0.6 * p) & (way > 0.6))[:, None] * (c["amber"] if gang else c["lamp"])
    else:  # and away
        p = (phase - 5) / 3
        q, size = 0.12 + 2.0 * (1 - p) ** 1.6, 0.09 + 0.55 * (1 - p) ** 1.5
        out += spot(way - q, size)[:, None] * c["tail"]
        out += (grille(way, q - size) * (0.15 + 0.7 * growl))[:, None] * c["tail"]


def swipe(st, c, out, phase, growl, gang):
    """The lorry goes by side-on: white nose, a black body with marker lights, red tail."""
    way = 1 if phase % 8 < 4 else -1
    nose = (-1.5 + 1.15 * (phase % 4)) * way
    x = st["x"]
    back = (nose - x) * way  # how far behind the nose
    body = (back > 0.12) & (back < 1.35)
    out *= 1 - body[:, None]
    out += spot(back, 0.24 + 0.08 * st["beam"])[:, None] * (c["amber"] if gang else c["lamp"])
    out += spot(back - 1.5, 0.2)[:, None] * c["tail"]
    mark = body & (st["high"] | st["low"]) & ((back * 5) % 1 < 0.3)
    out += (mark * (0.3 + 0.7 * growl))[:, None] * (c["amber"] if not gang else c["tail"])
    return body


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st.update(clock=0.0, near=0.0, car=0.0, brake=0.0, beam=0.0, raged=False)
    beats = f.dt / s.span
    storm = s.storm > 0.6
    if s.drop or storm != st["raged"]:
        st["clock"] = 4.0 if storm else 0.0  # the drop is the moment it goes past
    st["raged"] = storm
    st["clock"] += beats
    clock = st["clock"]
    alive = min(1.0, 4 * f.energy)
    growl = h.level * alive
    st["beam"] = 1.0 if s.ear.snap and st["beam"] < 0.3 else st["beam"] * np.exp(-beats / 0.35)
    st["road"] += beats * (0.5 + 0.5 * s.drive)
    gang = storm and s.drops > 1 and s.drops % 2 == 0

    out = np.zeros((len(st["face"]), 3), np.float32)
    x, way = st["x"], st["way"]
    act = int(clock // 32) % 3 if storm else 0
    phase = clock % 8
    if s.drop:
        st["brake"], st["side"] = 1.0, -st["side"]

    # How close the lorry is. It steps up each bar, and the deck tells when it's really coming.
    if storm:
        near = phase / 4 if phase < 4 else 1.0 if phase < 5 else 0.0
    elif s.togo < 33:
        near = 1 - np.floor(s.togo / 4) * 4 / 36
    else:
        near = 0.75 * min(1.0, (int(clock // 4) % 8) / 7)
    st["near"] += (near - st["near"]) * (1 - np.exp(-beats / (0.12 if storm else 0.45)))
    near = st["near"]

    # Street lights slide past down the sides and drop down the two front posts
    dash = (st["deep"] * 1.2 - st["road"] * 0.5) % 1 < 0.34 + 0.10 * storm
    seen = st["deep"] > -1.1 + 2.2 * near  # the shadow eats them from behind
    rgb[st["rest"]] = (dash * seen * alive * np.where(st["roof"], 0.75, 0.50) * (0.7 + 0.3 * s.ear.thump))[:, None] * c["street"]
    if storm and act != 1 and phase >= 4:  # the lorry's own lights rush off down both sides
        gone = 1.5 - 2.0 * (phase - 4)
        rgb[st["rest"]] += spot(st["deep"] - gone, 0.60)[:, None] * (c["amber"] if gang else c["lamp"])
        rgb[st["rest"]] += (spot(st["deep"] - gone - 1.0, 0.3) * 0.9)[:, None] * c["tail"]
    fall = ((way - st["road"] * 0.5) % 1 < 0.32) & st["post"] & (way > 0.8 + 1.8 * near)
    if act != 1:
        out += (fall * 0.8 * alive)[:, None] * c["street"]

    # The small car: nervous, shoved by every growl
    if h.note:
        st["aim"] = -np.sign(st["aim"]) * (0.2 + 0.45 * h.pitch + 0.2 * near)
    hide = storm and act != 1 and 3.4 < phase < 5.6
    if storm and act != 1 and phase < beats:
        st["side"] = -st["side"]
    aim = 1.25 * st["side"] if hide else st["aim"] * (0.6 if not storm else 1.0)
    st["car"] += (aim - st["car"]) * (1 - np.exp(-beats / (0.18 if storm else 0.6)))
    st["brake"] = 1.0 if hide and phase < 4 else st["brake"] * np.exp(-beats / 0.6)
    floor = st["high"] if act == 2 else st["low"]
    car = floor * spot(x - st["car"], 0.15)
    if hide:  # tucked into the corner, a little way up the post
        car = np.maximum(car, st["post"] * (x * st["side"] > 0) * (np.abs(st["y"]) > 0.55) * (st["y"] * (1 if act == 2 else -1) > 0))
    glow = floor * np.clip(1 - np.abs(x - st["car"]) / 0.5, 0, 1) ** 2 * 0.35
    paint = c["amber"] + (c["tail"] - c["amber"]) * (1.0 if gang else min(1.0, st["brake"]))
    little = np.maximum(car, glow)[:, None] * paint * max(0.35, alive)

    if not storm:
        out *= s.light
        rgb *= s.light
        out += little * s.light
        q, size = 0.14 + 0.95 * near ** 1.4, 0.06 + 0.2 * near * near
        lit = (0.35 + 0.65 * near) * (0.75 + 0.25 * st["beam"]) * alive * s.hero_light
        out += (spot(way - q, size * (1 + 0.3 * st["beam"])) * lit)[:, None] * c["lamp"]
        out += (grille(way, q - size) * 0.45 * growl * near * s.hero_light)[:, None] * c["lamp"]
    elif act == 1:
        out += little
        swipe(st, c, out, phase, growl, gang)
    else:
        out += little
        mirror(st, c, out, phase, growl, gang, act == 2)
        # High beams catch the crossed lacing in the corners
        cross = (np.abs(x) > 0.8) & (st["low"] if act == 2 else st["high"])
        if phase < 4:
            out += (cross * 0.55 * st["beam"])[:, None] * (c["amber"] if gang else c["lamp"])
    rgb[st["face"]] = out
    np.clip(rgb, 0, 1, out=rgb)

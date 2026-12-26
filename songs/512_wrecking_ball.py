"""Tear You Down. The cube is a block of flats at night, six storeys of amber windows. One black iron ball on a yellow
cable swings through the front of it, bites the storeys it passes and leaves plaster dust hanging where they were.

At the drop the cable is cut. The ball goes white hot and falls down one front tower after the other, straight through
every floor, and each tower is stacked up again storey by storey while the other comes down. Each landing throws dust
along the ground. The singer heats the ball, and each new word switches on one whole storey. In the second drop the
flats are blue, the ball is molten orange, and it swings through the towers as well as down them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tear You Down - Original Mix", "artist": "Brookes Brothers", "bpm": 174, "seconds": 352}
SWATCHES = {"amber": "#ff9a1e", "lamp": "#ff5a08", "night": "#1450ff", "dusk": "#5a28ff", "iron": "#7fa0c8",
            "cable": "#ffd800", "white": "#fff0d8", "molten": "#ff4a00", "plaster": "#d8e0f0"}
FLOORS = 6


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    level = (y + 1) / 2 * FLOORS
    floor = np.clip(np.floor(level), 0, FLOORS - 1).astype(int)
    pane = np.abs(level - floor - 0.5) < 0.31
    rail = (np.abs(x) < 0.8) | (np.abs(z) < 0.8)  # along the rails the windows stand side by side
    along = np.where(np.abs(x) < 0.8, x, z)
    pane = np.where(rail, np.abs((along * 3.5) % 1 - 0.5) < 0.32, pane)
    room = floor * 97 + np.floor(along * 3.5 + 9).astype(int) * 13 + (x > 0) * 7 + (z > 0) * 31
    home = cube.rng.random(1024).astype(np.float32)[room % 1024]
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "y": y, "floor": floor, "pane": pane.astype(np.float32),
            "home": home, "tint": {}, "grain": at.grain, "fx": x * np.where(z >= 0, 1, -1).astype(np.float32),  # the back is the front turned round
            "deep2": np.square(np.abs(z) - 0.92), "front": np.where(z > 0, 1.0, 0.6).astype(np.float32),
            "gone": np.zeros(cube.n, np.float32), "dust": np.zeros(cube.n, np.float32),
            "tall": np.full(2, 1.1, np.float32), "t": 0.0, "fall": -1, "reach": 2.9, "lit": np.zeros(FLOORS, np.float32), "cloud": [9.0, 9.0],
            "floor_flash": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    y, fx, floor, pane, deep2 = st["y"], st["fx"], st["floor"], st["pane"], st["deep2"]
    alive = float(min(1.0, 3 * f.energy))
    if f.discontinuity:
        st["gone"][:] = 0
        st["dust"][:] = 0
        st["tall"][:] = 1.1
        st["cloud"] = [9.0, 9.0]
        st["fall"] = -1
    st["t"] += 0 if f.freeze else beats
    if ear.beat:
        st["t"] += 0.4 * (round(st["t"]) - st["t"])
    if s.drop:
        st["t"], st["fall"] = 0.0, -1
        st["gone"][:] = 0
        st["tall"][:] = 1.1
    t = st["t"]
    big = s.drops > 0 and s.storm > 0.6
    second = s.drops >= 2
    scene = s.scene % 4
    # The first beats of a word light one storey, higher notes higher up
    st["lit"] *= np.exp(-beats / 0.9)
    if h.note:
        st["lit"][int(np.clip(h.pitch * FLOORS, 0, FLOORS - 1))] = 1.0
    st["dust"] *= np.exp(-beats / 2.2)
    warm = c["night"] if second else c["amber"]
    deep = c["dusk"] if second else c["lamp"]
    hot = c["molten"] if second else c["white"]
    # Somebody is home behind about half the windows, others every eight bars, more of them on the crowd's side
    home = (st["home"] + 0.37 * scene) % 1
    pane = pane * (home > np.where(st["front"] == 1, 0.32, 0.66))
    if (second, scene) not in st["tint"]:
        st["tint"] = {(second, scene): (deep + (warm - deep) * home[:, None]).astype(np.float32)}
    tint = st["tint"][second, scene]
    level = float(h.level)
    falling = big and not (second and scene == 1) and scene != 3
    glow = float(0.55 + 0.4 * ear.thump if big else 0.32 + 0.12 * s.drive + 0.22 * ear.thump * s.drive)

    if falling:
        # --- cut loose: down one tower, then the other ---------------------------------------------
        every = (2, 1, 2)[scene]
        n = int(np.floor(t / every))
        p = t / every - n
        both = scene == 2
        side = n % 2
        if n != st["fall"]:
            if st["fall"] >= 0:
                for k in (0, 1) if both else (1 - side,):
                    st["cloud"][k] = 0.0
            st["fall"] = n
        by = float(1.75 - 2.9 * p ** 1.6)
        for k in (0, 1):
            if both or k == side:
                st["tall"][k] = min(st["tall"][k], by)
            else:
                st["tall"][k] = min(1.1, st["tall"][k] + 2.6 * beats / every)
        if both and p < 0.35:
            st["tall"][:] = np.minimum(1.1, st["tall"] + 7 * beats / every)
        tops = np.ceil((st["tall"] + 1) / 2 * FLOORS - 0.5)[(fx > 0).astype(int)]
        up = floor < tops
        edge = floor == tops - 1
        shine = pane * up * glow * (0.55 + 0.45 * home)
        rgb += tint * shine[:, None]
        stands = pane * up
        rgb += hot * (stands * edge * 0.4)[:, None]
        rgb += c["plaster"] * (stands * st["lit"][floor] * float(0.75 * s.hero_light))[:, None]
        for k in (0, 1) if both else (side,):
            d = np.sqrt(np.square(fx - (0.9 if k else -0.9)) + np.square(y - by) + deep2)
            rgb[d < 0.62] = 0
            rgb[d < 0.46] = hot * (0.85 + 0.25 * level)
            # The streak it leaves in the air
            tail = (d >= 0.46) & (y > by) & (y < by + 1.2 * p + 0.3) & (np.abs(fx - (0.9 if k else -0.9)) < 0.2) & (deep2 < 0.04)
            rgb[tail] = c["molten"] * 0.45
    else:
        # --- on the cable ----------------------------------------------------------------------------
        st["tall"][:] = 1.1
        st["fall"] = -1
        goal = (2.9, 2.3, 1.7, 2.6)[scene]
        st["reach"] += (goal - st["reach"]) * (1 - np.exp(-beats / 3))
        reach = st["reach"]
        slow = 1.0 if big else 2.0 if s.drive > 0.5 else 4.0
        swing = np.arcsin(1.15 / reach) * np.sin(np.pi * t / slow)
        bx, by = float(reach * np.sin(swing)), float(2.2 - reach * np.cos(swing))
        d = np.sqrt(np.square(fx - bx) + np.square(y - by) + deep2)
        size = 0.62 + 0.10 * big
        hit = (d < size) & (pane > 0)
        st["dust"][hit & (st["gone"] <= 0)] = 1.0
        ends = s.togo < 16
        st["gone"] -= 0 if ends else beats / (3 if big else 7 if s.drive > 0.5 else 12)
        st["gone"][hit] = 1.0
        stands = pane * (st["gone"] <= 0)
        shine = stands * glow * (0.5 + 0.5 * home) * (0.6 if ends else 1) * st["front"]
        rgb += tint * shine[:, None]
        rgb += c["plaster"] * (stands * st["lit"][floor] * float(0.6 * s.hero_light))[:, None]
        if big:  # the snare shakes one storey white
            if ear.snap:
                st["floor_flash"] = (st["floor_flash"] + 2) % FLOORS
            rgb += c["white"] * (stands * (floor == int(st["floor_flash"])) * float(0.6 * ear.crack))[:, None]
    # Dust hangs, and a landing drives it along the ground
    hang = st["dust"] * (st["grain"] < 0.25 + 0.75 * st["dust"]) * 0.55
    some = np.flatnonzero(hang > 0.02)
    rgb[some] += c["plaster"] * (hang[some] * alive)[:, None]
    for k in (0, 1):
        st["cloud"][k] += beats
        age = st["cloud"][k]
        if age < 2:
            r = np.sqrt(np.square(fx - (0.9 if k else -0.9)) + deep2 * 0.8)
            front = 0.35 + 1.5 * age
            puff = (r < front) & (r > front - 0.7) & (y < -0.55 + 0.25 * np.exp(-age))
            rgb[puff] += c["plaster"] * float(0.85 * np.exp(-age / 0.8))
    rgb *= s.light * alive
    if not falling:
        rgb[d < size] = 0
        heat = float(min(level, 1)) * s.hero_light * alive
        skin = (d < size) & (d > size - 0.17)
        rgb[skin] = c["iron"] * float(0.45 * alive * s.hero_light) + hot * (0.85 * heat)
        rgb[d < size - 0.32] = c["molten"] * (0.7 * heat)
        line = np.abs(fx - float(np.tan(swing)) * (2.2 - y))
        cable = (y > by + size) & (deep2 < 0.05) & (line < 0.09)
        rgb[cable] = c["cable"] * float(0.9 * alive * s.hero_light)

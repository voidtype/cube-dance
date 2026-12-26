"""The mark a demolished house leaves on the wall next door. Only the front face is alive: cold hairlines where the
floors met it, the ticks of a stair with somebody still climbing it, and a lamp that comes on in a missing room for
every note of the tune, higher rooms for higher notes. The drop runs the wreck backwards: six brick-red rooms slam
solid and stand for a bar, the ball goes through and there is nothing, then the rubble flies back in from behind and
the rooms land one by one. Between those, only the chimney burns. The second time you see inside, a different
faded wallpaper in every room.
While the drums play before that, rooms are half remembered in dull brick, a few at a time, and in the last two bars
before a drop they're forgotten again. A standing house also shows its long side walls, running back from the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Long Gone", "artist": "Noisia & Evol Intent", "bpm": 172, "seconds": 406}
SWATCHES = {"brick": "#d81c08", "scorch": "#6a0a04", "ghost": "#9fb8c8", "lamp": "#ffb038", "ember": "#ff5a00",
            "teal": "#00a08c", "mustard": "#d89a00", "rose": "#e03a68", "sky": "#3a78d8", "moss": "#5c9a18", "plum": "#8a34b8"}
PAPERS = ("teal", "rose", "mustard", "moss", "plum", "sky")
ORDER = ((0, 3, 4, 1, 2, 5), (5, 0, 2, 1, 4, 3), (1, 0, 3, 2, 5, 4))  # which room lands next
STEPS = 9


def setup(cube):
    at = Place(cube)
    front = np.flatnonzero(at.z > 0.74)
    x, y = at.x[front], at.y[front]
    floor = np.where(y > 0.33, 2, np.where(y < -0.33, 0, 1))
    room = floor * 2 + (x > 0)
    level = np.abs(y) > 0.74  # a beam, not a post
    along = np.where(level, x, y) * 1.3
    half = (at.run[front] % 2) * 0.5
    course = along / 0.27 + half
    brick = np.floor(course).astype(int) + 40 + 7 * at.run[front]
    shade = cube.rng.random(1024)[brick % 1024]
    mortar = (course % 1.0) > 0.14
    walls = ~level & (np.abs(np.abs(y) - 0.33) < 0.050) | level & (np.abs(x) < 0.05) | (np.abs(x) > 0.93) & level
    rest = np.flatnonzero(at.z <= 0.74)
    rear = rest[(np.abs(at.x[rest]) > 0.74) & (at.z[rest] > -0.74)]  # the rails that lead to the front
    seam = np.where(level, np.abs(x) < 0.05, np.abs(np.abs(y) - 0.33) < 0.05)
    side = at.z[rear] * 1.3 / 0.27 + (at.run[rear] % 2) * 0.5
    side_shade = cube.rng.random(1024)[(np.floor(side).astype(int) + 60 + 11 * at.run[rear]) % 1024]
    return {"hero": Hero("lead", 320, 1100), "score": Score(), "front": front, "x": x, "y": y, "room": room,
            "level": level, "shade": shade, "mortar": mortar, "lines": walls.astype(np.float32), "seam": ~seam,
            "stair_y": np.where(~level & (x < 0), (y + 0.74) / 1.48 * STEPS, -9),
            "stair_x": np.where(level & (y < 0), (x + 0.74) / 1.48 * STEPS, -9),
            "flue": (~level & (x > 0)) | (level & (y > 0) & (x > 0.55)), "up": (y + 1) / 2,
            "grain": at.grain[front], "lane": at.lane[front], "rear": rear, "rz": (at.z[rear] + 1) / 2, "rl": at.lane[rear],
            "side_room": np.where(at.y[rear] > 0, 4, 0) + (at.x[rear] > 0), "side_brick": (side % 1.0) > 0.14, "side_shade": side_shade,
            "there": np.zeros(6), "hit": np.zeros(6), "lamp": np.zeros(6), "pos": 0.0, "bars": 0, "ball": 9.0,
            "step": 0, "foot": 0.0, "bright": 0.0, "after": 0.0, "fire": 0.0, "dust": 0.0, "side": 0, "memory": 0, "faint": np.zeros(6)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, alive = f.dt / s.span, min(1.0, 3 * f.energy)
    there, hit, lamp = st["there"], st["hit"], st["lamp"]
    if f.discontinuity:
        there[:] = hit[:] = lamp[:] = 0
        st["ball"], st["after"] = 9.0, 0.0
    F, x, y, room = st["front"], st["x"], st["y"], st["room"]
    inside = s.drops % 2 == 0 and s.drops > 0
    house = s.since < 32 or s.storm > 0.6
    burning = house and s.scene % 4 == 2  # eight bars with nothing but the chimney
    was = st["pos"]
    st["pos"] += beats
    if s.ear.beat:
        st["pos"] = float(round(st["pos"]))
    if s.drop:
        st["pos"], was = 0.0, -1.0
        there[:], hit[:] = 1.0, 1.0
        st["ball"], st["bars"] = 9.0, 0
    hit *= np.exp(-beats / 0.45)
    lamp *= np.exp(-beats / (0.35 if not h.on else 3.0))
    st["after"] *= np.exp(-beats / 1.6)
    st["ball"] += beats
    part = st["pos"] % 8
    new_beat = int(np.floor(st["pos"])) != int(np.floor(was))

    # --- the wreck, backwards and forwards ------------------------------------------
    if house and not burning:
        n = int(part)
        if new_beat and n == 0:
            hit[there < 0.5] = 1.0
            there[:] = 1.0
            st["bars"] += 1
        if new_beat and n == 4:
            st["ball"], st["after"] = 0.0, 1.0
            st["side"] ^= 1
        if new_beat and n in (5, 6, 7):
            order = ORDER[st["bars"] % 3]
            for k in order[(n - 5) * 2:(n - 5) * 2 + 2][: 2 if n < 7 else 1]:
                there[k] = hit[k] = 1.0
        elif 4 <= part < 5 and st["ball"] > 0.55:
            there[:] = 0.0
    else:
        there *= np.exp(-beats / 0.2)
    solid = there[room] > 0.5
    if st["ball"] < 0.55:  # it comes through from one side and takes everything behind it
        way = 1 if st["side"] else -1
        edge = -1.1 + 2.3 * (st["ball"] / 0.55)
        solid = solid & (way * x > edge)
    out = np.zeros((len(F), 3), np.float32)
    if house and solid.any():
        i = np.flatnonzero(solid & st["mortar"] & st["seam"])
        k = room[i]
        beat = 0.62 + 0.30 * s.ear.thump
        if inside:
            paint = np.array([c[p] for p in PAPERS])[(np.arange(6) + st["bars"]) % 6]
            stripe = 0.45 + 0.55 * (st["lane"][i] > 0.4)  # papered in stripes
            out[i] = paint[k] * ((beat * stripe)[:, None])
        else:
            tone = c["scorch"] + (c["brick"] - c["scorch"]) * st["shade"][i][:, None] ** 0.6
            out[i] = tone * beat
        out[i] += (c["lamp"] if inside else c["ember"]) * (0.55 * hit[k])[:, None]
        if part < 4.6:  # the side walls run back from the front and go when the rooms do
            j = np.flatnonzero((there[st["side_room"]] > 0.5) & st["side_brick"])
            k = st["side_room"][j]
            if inside:
                wall = paint[k] * (0.75 * beat * (0.45 + 0.55 * (st["rl"][j] > 0.4)))[:, None]
            else:
                wall = (c["scorch"] + (c["brick"] - c["scorch"]) * st["side_shade"][j][:, None] ** 0.6) * (0.85 * beat)
            rgb[st["rear"][j]] += (wall * s.light).astype(np.float32)

    # --- what's left on the wall ----------------------------------------------------------
    drawn = min(1.0, 0.25 + s.opened / 24) if not s.drops else 1.0
    here = np.abs(y) <= 2.2 * drawn - 1.0 if drawn < 1 else np.ones(len(F), bool)
    chalk = (0.48 + 0.35 * s.ear.thump * s.drive + 1.0 * st["after"]) * alive * (0.6 if s.togo < 8 else 1.0)
    ghost = st["lines"] * ~solid * (here | (st["lines"] > 0) & (np.abs(x) > 0.92)) * chalk
    # Dust runs off the old plaster when it's quiet, and for a moment after the ball
    st["dust"] += beats * 0.10
    loose = max(st["after"], (1 - s.drive) * 0.8 * (not house))
    if loose > 0.03:
        fall = (st["up"] + st["dust"] * (0.5 + st["lane"]) + 5 * st["lane"]) % 1.0
        ghost = ghost + (fall < 0.05) * ~st["level"] * (st["lane"] < 0.7) * loose * 0.5 * alive
    # The stair, up the left post and along the ground, and whoever is still climbing it
    st["foot"] *= np.exp(-beats / 0.7)
    if s.ear.beat and not house and alive > 0.3:
        st["step"] += 1
        st["foot"] = 1.0
    up = st["step"] % (2 * STEPS)
    up = up if up < STEPS else 2 * STEPS - 1 - up
    if not house:
        for ladder in (st["stair_y"], st["stair_x"]):
            on = ladder >= 0
            tick = on & (ladder % 1.0 < 0.16)
            tread = on & (ladder.astype(int) == up)
            ghost = np.maximum(ghost, tick * 0.32 * alive)
            ghost = np.maximum(ghost, tread * (0.18 + 0.72 * st["foot"]) * alive)
    out += np.multiply.outer(ghost, c["ghost"]).astype(np.float32)

    # Rooms nearly remembered: dull brick, a new one each bar, or every other beat once the drums are there.
    # They linger, so a few of them hang on the wall together, and they're all forgotten before a drop
    faint = st["faint"]
    if house or s.togo < 8:
        faint *= np.exp(-beats / 0.6)
    elif s.opened > 4:
        if s.ear.beat and s.ear.beats % (2 if s.drive > 0.5 else 4) == 0:
            st["memory"] = (st["memory"] + 1 + s.ear.beats // 2 % 3) % 6
            faint[st["memory"]] = 1.0
        faint *= np.exp(-beats / 6.0)
    if not house and faint.max() > 0.05:
        i = np.flatnonzero((faint[room] > 0.05) & st["mortar"] & st["seam"])
        amount = faint[room[i]] * (0.35 + 0.65 * st["shade"][i]) * (0.70 + 0.30 * s.ear.thump) * alive
        out[i] += np.multiply.outer(amount, c["brick"]).astype(np.float32)

    # --- the chimney ------------------------------------------------------------------------
    st["fire"] += beats * (0.5 + 0.7 * s.ear.rumble)
    draw = (1.0 if burning else 0.0) if house else 0.0
    if draw:
        lick = 0.5 + 0.5 * np.sin(9 * st["up"] - 6.28 * st["fire"] + 6 * st["lane"])
        high = 0.35 + 0.75 * max(s.ear.rumble, s.ear.thump)
        i = np.flatnonzero(st["flue"] & (st["up"] < high + 0.12 * lick))
        heat = np.clip(1.25 - st["up"][i] / max(high, 0.1), 0.15, 1)
        out[i] += (c["brick"] * (0.6 * lick[i])[:, None] + c["ember"] * (heat * (0.35 + 0.65 * lick[i]))[:, None]).astype(np.float32)
        # and the hearths it fed, one a beat, on the far side of the wall
        k = (s.ear.beats % 3) * 2
        i = np.flatnonzero((room == k) & st["mortar"] & st["seam"])
        out[i] += (c["brick"] * (0.85 * s.ear.thump)).astype(np.float32)

    # --- rubble coming home --------------------------------------------------------------------
    if house and not burning and part >= 4.4:
        rush = (part - 4.4) / 3.6
        p = (st["rz"] - 2.2 * rush * (0.7 + 0.6 * st["rl"]) + 3 * st["rl"]) % 1.0
        i = np.flatnonzero((p > 0.80) & (st["rl"] < 0.35 + 0.5 * rush))
        tone = c["teal"] if inside else c["brick"]
        rgb[st["rear"][i]] += np.multiply.outer(((p[i] - 0.80) * 5) * (0.35 + 0.65 * rush), tone).astype(np.float32)

    out *= s.light

    # --- the tune: a lamp in a room that isn't there --------------------------------------------
    if h.note:
        k = min(2, int(h.pitch * 3)) * 2 + (int(h.pitch * 24) % 2)
        lamp *= 0.35
        lamp[k] = 1.0
    if lamp.max() > 0.02:
        lit = lamp[room] * st["seam"]
        mask = (lit > 0.03)
        i = np.flatnonzero(mask)
        amount = (lit[i] ** 1.4 * alive * s.hero_light)[:, None]
        if house:
            i, amount = i[st["lane"][i] > 0.55], amount[st["lane"][i] > 0.55]  # a crack of light between the bricks
        out[i] = out[i] * (1 - 0.8 * amount) + c["lamp"] * amount
    rgb[F] += out.astype(np.float32)
    np.clip(rgb, 0, 1, out=rgb)

"""Bending spoons with your mind. Two short silver spoons stand to attention in the lower half of the front posts, and
between them two violet eyes stare from the bottom rail, narrowing with every kick and sending a violet thought up the
posts. Someone sniggers in green beside a spoon on the clap. The whole top of the cube is dark. When the voice comes
the eyes widen and the spoons shrink back a little, then spring up again.

The drop is the moment it works too well: the posts go black, both silver bowls slam across the top rail and the eyes
open wide and solid. Then one huge bright bowl swings right round the front, one side for every beat. After eight bars
the spoons, now as tall as the cube, take turns, one up and one flopped over the top, while the posts go soft at the
waist and silver drips down. At the second drop two bowls chase each other round the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Believe (feat. Eva) (Claude VonStroke Remix)", "artist": "Jesse Rose, Eva", "bpm": 124.0, "seconds": 390}
SWATCHES = {"silver": "#b9c8ff", "shine": "#ffffff", "violet": "#7414ff", "snigger": "#2dff4a", "steel": "#3f56b8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    pos = np.stack((x, y, z), 1)
    axis = np.abs(pos).argmin(axis=1)  # the way each beam runs
    along = pos[np.arange(cube.n), axis]
    upright = axis == 1
    # how far each light is from the middle of its beam: sideways on a post, up and down on a rail
    off = np.where(upright, np.abs(x) - 0.85, y - np.sign(y) * 0.85) / 0.15
    front = z > 0.68
    ax = np.abs(x)
    # the way up a front post, round the corner and in along the top rail
    path = np.where(y < 0.7, y + 1, np.where(ax < 0.7, 2.7 - ax, 1.7 + 0.5 * (y - 0.7) + 0.5 * (1 - ax)))
    path = np.where(front & ((ax > 0.68) | (y > 0.68)), path, 99.0)
    side = np.where(np.abs(z) >= np.abs(x), x, z)
    floor = (y < -0.68) & (np.abs(side) < 0.93)
    # once round the front: 0-1 along the top, 1-2 down the right, 2-3 back along the bottom, 3-4 up the left
    flat = np.abs(y) >= ax
    lap = np.where(flat, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2))
    rng = cube.rng
    laughs, low = [], []
    for k in range(8):
        spots = rng.uniform(-0.62, 0.62, 3)
        near = np.abs(side[:, None] - spots[None]).min(axis=1) < 0.085
        laughs.append(np.flatnonzero(near & (y > 0.68)))
        spots = rng.uniform(-0.6, 0.25, 2)  # before the first drop they stand next to a spoon, on one post
        near = np.abs(y[:, None] - spots[None]).min(axis=1) < 0.07
        low.append(np.flatnonzero(near & (ax > 0.68) & (np.abs(z) > 0.68) & ((x < 0) == (k % 2 == 0))))
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "y": y, "along": along, "off": off, "front": front,
            "upright": upright, "path": path.astype(np.float32), "left": x < 0, "side": side, "floor": floor,
            "post": (np.abs(x) > 0.68) & (np.abs(z) > 0.68), "which": at.quarter, "laughs": laughs, "low": low, "laugh": 0,
            "lap": lap.astype(np.float32), "tall": 0.0,
            "q": np.zeros(2), "speed": np.zeros(2), "nudge": 0.0, "wave": 0.0, "wide": 0.0, "since": 9.0,
            "giggle": 0.0, "jelly": 0.0, "jspeed": 0.0, "drips": []}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    step = min(beats, 0.2)
    alive = min(1.0, 0.12 + 3 * f.energy)
    storm, drive = s.storm, s.drive
    calm = 1 - drive
    act = s.scene % 4
    if f.discontinuity:
        st["drips"].clear()
        st["q"][:] = st["speed"][:] = 0
        st["tall"] = 0.0
    # short spoons until the first drop and in the breakdowns, as tall as the cube when it works
    if s.drop:
        st["tall"] = 1.0
    grown = 1.0 if s.drops and storm > 0.3 else 0.0
    st["tall"] += (grown - st["tall"]) * (1 - np.exp(-beats / 3))
    tall = st["tall"]
    lapping = bool(s.drops) and (s.since < 9 or act == 0 and s.since < 40 and s.since % 16 >= 12)
    slam = bool(s.drops) and s.since < 1

    # --- how bent each spoon is, on a spring ---
    st["nudge"] *= np.exp(-beats / 1.2)
    if h.note:
        st["nudge"] = min(1.0, st["nudge"] + 0.55)
    if s.drop:
        st["q"][:], st["speed"][:] = 0.0, 0.0
    bar = ear.beats % 8
    try_ = 0.26 * (bar >= 6) * drive * min(1.0, s.opened / 48)  # one more push at the end of every two bars
    goal = np.full(2, 0.30 * st["nudge"] * (0.5 + 0.5 * calm) + try_)
    if storm > 0.5:
        swing = 0.5 + 0.5 * np.cos(np.pi * (ear.beats // 2 % 2))
        goal = np.array([0.55 + 0.45 * swing] * 2)
        if act or s.drops % 2 == 0:  # they take turns from eight bars in, straight away the second time
            goal = np.array([0.15 + 0.85 * swing, 1.0 - 0.85 * swing])
    stiff = 14.0 if s.since < 4 else 34.0
    st["speed"] += (stiff * (goal - st["q"]) - 3.2 * st["speed"]) * step
    st["q"] = np.clip(st["q"] + st["speed"] * step, -0.12, 1.12)

    # --- the frame, as soft as the song lets it be ---
    if ear.beat:
        st["jspeed"] += 5.0
    st["jspeed"] += (-60.0 * st["jelly"] - 3.5 * st["jspeed"]) * step
    st["jelly"] = float(np.clip(st["jelly"] + st["jspeed"] * step, -1.2, 1.2))
    st["wave"] += beats * (0.25 + 0.25 * storm)
    along, off = st["along"], st["off"]
    soft = 0.12 + 0.25 * drive * min(1.0, s.opened / 64) + 0.75 * storm
    bend = soft * (0.9 * np.sin(np.pi * (1.5 * along + 2 * st["wave"])) + 0.9 * st["jelly"] * np.cos(np.pi / 2 * along))
    line = np.clip(0.5 + 2.0 * off * (bend - 0.3), 0, 1)  # it runs along one side of the beam, and snakes across
    where = np.where(st["front"], 1.0, 0.42)
    stage = np.where(st["front"], 0.75 * (st["post"] & (act == 1)), 0.55)  # the front is left to the spoons
    link = st["front"] | ((along * 1.5 + st["wave"]) % 1.0 < 0.45)  # round the back it stretches into links
    body = line * link * stage * storm * (0.62 + 0.30 * ear.rumble)
    if act == 1 and s.drops and storm > 0.4:  # one post after another goes at the waist
        gone = st["post"] & (st["which"] == ear.beats % 4)
        waist = 0.62 * np.exp(-0.7 * min(3.0, st["since"]))
        body = np.where(gone & (np.abs(y) < waist), 0.0, body)
        body = np.where(gone & (np.abs(np.abs(y) - waist) < 0.10), 1.0, body)
    elif act >= 2:
        body = body * 0.55
    if lapping:  # nothing on the posts but the bowl going by
        body = body * ~st["post"]
    rgb += (c["steel"] * 0.6 + c["silver"] * 0.4) * (body * alive)[:, None]

    # --- silver running down the posts ---
    if ear.beat and storm > 0.5 and act >= 2 and not lapping:
        st["drips"] = st["drips"][-3:] + [[0.0, ear.beats % 2]]
    for one in st["drips"]:
        one[0] += beats
        tip = 1.0 - 0.42 * one[0] ** 1.8
        tail = 0.18 + 0.30 * one[0]
        here = st["post"] & (st["which"] % 2 == one[1]) & (y > tip) & (y < tip + tail)
        rgb[here] += c["silver"] * (0.9 * storm * alive)
    st["drips"] = [d for d in st["drips"] if d[0] < 3]

    # --- the eyes ---
    st["since"] = 0.0 if ear.beat else st["since"] + beats
    st["wide"] += (max(h.shine, 0.35 * calm) - st["wide"]) * (1 - np.exp(-beats / 0.5))
    half = (0.31 + 0.10 * st["wide"]) * (1 - 0.62 * ear.thump * drive)
    look = 0.10 * np.sin(np.pi * st["wave"])
    side = st["side"]
    gap = np.abs(np.abs(side) - 0.47)
    stare = storm if s.drops else 0.0
    half = half + (0.45 - half) * stare * (1 - 0.25 * ear.thump * (s.since > 9))
    eye = st["floor"] & (gap < half)
    pupil = (np.abs(side - np.sign(side) * 0.47 - look) < 0.075) & (stare < 0.5)  # wide open, it's solid violet
    glow = np.where(pupil, 0.0, np.where(gap > half - 0.07, 1.0, 0.62 + 0.38 * stare))
    rgb += c["violet"] * (eye * glow * where * (0.75 + 0.35 * st["wide"]) * alive)[:, None]

    # --- a thought goes up the posts on every beat ---
    if st["since"] < 1.2 and drive > 0.3 and not lapping:
        top = -0.75 + 1.75 * st["since"]
        thought = st["post"] & (y < 0.05 + tall) & (np.abs(y - top) < 0.13 + 0.05 * ear.rumble)
        rgb += c["violet"] * (thought * where * drive * alive)[:, None]

    # --- someone laughs ---
    st["giggle"] *= np.exp(-beats / 0.45)
    if ear.snap and drive > 0.3 and st["giggle"] < 0.3:
        st["giggle"], st["laugh"] = 1.0, (st["laugh"] + 1) % 8
    if st["giggle"] > 0.05:
        idx = st["laughs" if tall > 0.5 else "low"][st["laugh"]]
        rgb[idx] += c["snigger"] * (where[idx] * st["giggle"] * drive * alive)[:, None]

    rgb *= s.light

    # --- the spoons, over everything ---
    path = st["path"]
    q = np.where(st["left"], st["q"][0], st["q"][1]).astype(np.float32)
    head = (0.64 - 0.22 * q) + (0.98 + 1.24 * q) * tall  # a short one only shrinks back
    d = path - head
    near = path < 9
    sway = 0.9 * np.sin(np.pi * 1.1 * path) * (np.abs(q) * 1.2 + 0.5 * soft * st["jelly"])
    handle = near & (d < -0.27)
    neck = np.clip(0.5 + 2.0 * off * (sway - 0.3), 0, 1)
    handle = handle & (d > -1.45)  # so its foot is dragged up the post as it flops
    bright = s.hero_light * alive * (0.0 if lapping else 1.0)
    rgb += (0.5 * c["silver"] + 0.5 * c["steel"]) * (handle * neck * (0.50 + 0.2 * h.level) * bright)[:, None]
    bowl = near & (np.abs(d) < 0.30)
    rim = np.abs(d) > 0.21
    glint = np.abs(d - 0.12 * np.sin(np.pi * 2 * st["wave"])) < 0.07
    power = np.where(rim, 0.95, 0.42 + 0.45 * h.level)
    rgb[bowl] = (c["silver"] * power[bowl][:, None] + c["shine"] * (0.7 * glint[bowl])[:, None]) * bright

    # --- the drop: both bowls slam across the top, then one swings right round the front, a side for every beat ---
    if slam:
        top = st["front"] & (y > 0.68)
        shut = np.abs(np.abs(st["side"]) - 0.5) < 0.42 + 0.1 * min(1.0, 4 * s.since)
        rgb[top] = c["shine"] * (alive * shut[top] * (1.0 - 0.12 * s.since))[:, None]
    elif lapping:
        t = s.since % 16
        go = t % 1.0
        turn = np.floor(t) + 1 - (1 - min(1.0, go / 0.6)) ** 3  # it swings in, and hangs on each side for a moment
        two = s.drops % 2 == 0
        way = -1.0 if two else 1.0
        for k in range(2 if two else 1):
            behind = way * (0.5 + way * (turn - 1) + 2 * k - st["lap"])
            behind = (behind + 2) % 4 - 2  # how far this light is behind the middle of the bowl, in sides
            big = st["front"] & (np.abs(behind) < 0.53)
            stem = st["front"] & (behind >= 0.53) & (behind < 1.35)
            rgb[stem] = np.maximum(rgb[stem], c["silver"] * ((0.62 - 0.35 * (behind[stem] - 0.53)) * alive)[:, None])
            edge = np.abs(behind[big]) > 0.40
            rgb[big] = (c["silver"] * 0.35 + c["shine"] * 0.65) * (alive * np.where(edge, 1.0, 0.86))[:, None]

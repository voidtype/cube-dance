"""An extension lead two inches too short. A brass plug on a curly teal cable strains across the floor towards a
socket in the far corner, and every sax lick is another heave: it lunges, the coils pull straight, it pings back.
In the breakdown the cable goes slack, slumps on the front and the socket waits. The drop gets it in: a fat gold spark
climbs out of the socket and the cable leaps off the floor and dances like a skipping rope, current running through it.
The second drop plugs into both ends, and two ropes swing against each other. Whenever the beat runs so does the mains:
each kick sends gold current both ways round the front, each clap a short along the rails to the back, and the bass
winds teal cable up all the posts."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Could U (Club Mix)", "artist": "Griz", "bpm": 124.0, "seconds": 232}
SWATCHES = {"cable": "#00c9a7", "deep": "#00463f", "brass": "#ffb52e", "spark": "#ffe9a8", "socket": "#ff5a1f"}
WALL, HOME = 0, 5  # the corner the cable comes from, and the socket's


def add(rgb, tone, much, where=None):
    """Add a colour to the lights in ``where``, only those that get any."""
    lit = np.flatnonzero(much > 0.01)
    rgb[lit if where is None else where[lit]] += tone * much[lit, None].astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Both ways across the floor to the far corner: how far along each light is, 0 to 2 edges
    lead = []
    for bend in (1, 4):
        idx, far = [], []
        for k, (a, b) in enumerate(((WALL, bend), (bend, HOME))):
            i, p = cube.route(a, b)
            idx.append(i), far.append(p + k)
        lead.append((np.concatenate(idx), np.concatenate(far).astype(np.float32)))
    # The spark climbs out of the socket and forks at every corner
    fork = []
    for k, legs in enumerate((((5, 7), (5, 4), (5, 1)), ((7, 6), (7, 3), (4, 6), (1, 3)))):
        for j, (a, b) in enumerate(legs):
            i, p = cube.route(a, b)
            fork.append((i, (p + k).astype(np.float32), 1.7 * j + 3.1 * k))
    wide = np.abs(x) > np.abs(z)
    along = np.where(wide, z * np.sign(x), -x * np.sign(z)) / 2.7 + 0.5
    side = np.where(wide, np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    socket = np.flatnonzero((x > 0.9) & (z > 0.9) & (y < -0.55))
    hole = np.abs(np.abs(y[socket] + 0.95) - 0.17) < 0.075
    # The mains: the front outline measured both ways from the middle of its floor rail, 0 to 1 at the top
    face = np.flatnonzero(z > 0.95)
    fx, fy = np.abs(x[face]), y[face]
    ring = np.where(fx > 0.95, 1.3 + (fy + 1.3), np.where(fy < 0, fx, 5.2 - fx)) / 5.2
    # The posts, wound with cable: slanted turns on each
    posts = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    tall = (y[posts] + 1.3) / 2.6
    wound = tall * 8 + 1.1 * (np.abs(x[posts]) + np.abs(z[posts]))
    rails = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(y) > 0.95) | (z < -0.95) & (np.abs(y) > 0.95))
    deep = np.where(z[rails] < -0.95, 1 + (1.3 - np.abs(x[rails])) / 2.6, (1.3 - z[rails]) / 2.6)
    around = ((along + side) / 4).astype(np.float32)
    return {"hero": Hero("lead", 290, 900), "score": Score(), "y": y, "round": around, "curls": (around * 36 + y * 1.5) % 1 < 0.62,
            "lead": lead, "fork": fork, "socket": socket, "hole": hole,
            "tip": 0.9, "speed": 0.0, "reach": 0.9, "in": 0.0, "beat": 0.0, "swing": 0.0, "run": 0.0, "spark": 9.0,
            "tug": 0, "kick": 0.0, "jolt": 0.0, "face": face, "ring": ring, "posts": posts, "tall": tall, "wound": wound,
            "near": z[posts] > 0, "rails": rails, "deep": deep, "surge": [], "short": 9.0, "bass": 0.0, "wind": 0.0}


def _rope(st, middle, tall, waves, phase, fat=0.0):
    """The cable off the floor: a line round the cube that swings up and down, with its curls."""
    turn = float(6.2832 * waves) * st["round"] + float(6.2832 * phase)
    gap = np.abs(st["y"] - float(middle) - float(tall) * np.sin(turn))
    return np.clip((float(0.22 + fat) + 0.18 * np.abs(np.cos(turn)) - gap) * 25, 0, 1) * st["curls"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(spark=9.0, tip=0.9, speed=0.0, surge=[], short=9.0)
        st["in"] = 0.0
    st["beat"] += beats
    if ear.beat:
        st["beat"] += (round(st["beat"]) - st["beat"]) * 0.6
        st["kick"] = s.drive
    st["kick"] *= np.exp(-beats / 0.35)
    st["spark"] += beats
    if s.drop:
        st["spark"], st["in"], st["beat"] = 0.0, 1.0, 0.0
    plugged = s.storm > 0.45 and s.since < 900
    st["in"] += (plugged - st["in"]) * (1 - np.exp(-beats / 0.6)) if s.since > 4 else 0.0
    on = st["in"]
    two = s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4

    # --- the plug: a mass on a spring that never quite makes it -----------------------------------
    slack = np.clip(s.calm / 4, 0, 1)
    rest = 1.05 + 0.33 * slack * (s.togo > 16) + 0.25 * np.clip(1 - s.togo / 16, 0, 1)
    if h.note:
        st["tug"] += 1
        st["speed"] += 5.2 * (0.7 + 0.6 * h.pitch)
        st["jolt"] = 1.0
    st["jolt"] *= np.exp(-beats / 0.4)
    step = min(beats, 0.12) / 2
    for _ in range(2):
        st["speed"] += (30 * (rest - st["tip"]) - 4.2 * st["speed"]) * step
        st["tip"] += st["speed"] * step
        if st["tip"] > 1.76:  # the end of the cable
            st["tip"], st["speed"] = 1.76, -0.45 * abs(st["speed"])
    tip = max(0.25, float(st["tip"]))
    if on < 0.98:
        dim = (1 - on) * alive
        for way, (idx, far) in enumerate(st["lead"]):
            if way == 1 and s.opened < 64 and not s.drops:
                continue  # to begin with there's one cable. Later a second one tries round the other side
            end = tip if way == 0 else max(0.25, 2 * rest - tip)
            # Always the same number of curls, so they stretch as it does
            curl = (far / end * 11) % 1
            tight = 0.42 + 0.22 * (end - 0.9)
            body = (far < end - 0.2) & (curl < tight)
            rgb[idx] += c["cable"] * (body * (0.36 + 0.30 * st["kick"] + 0.35 * st["jolt"]) * dim * s.light)[:, None]
            plug = (np.abs(far - end + 0.1) < 0.10) | (np.abs(far - end - 0.045) < 0.05) & (idx % 3 > 0)
            rgb[idx] += c["brass"] * (plug * (0.5 + 0.7 * max(st["jolt"], h.shine)) * dim * s.hero_light)[:, None]
    # The socket: a plate with two dark holes
    want = 0.30 + 0.5 * np.clip((tip - 1.3) / 0.45, 0, 1) + 0.25 * slack
    rgb[st["socket"]] += c["socket"] * (~st["hole"] * (want * (1 - on) * s.hero_light + 0.25 * on * s.light) * alive)[:, None]
    if s.drive > 0.5 and on < 0.5 and s.opened >= 32:  # sparks of hope: its corner post on the snare
        idx, p, _ = st["fork"][0]
        rgb[idx] += c["socket"] * ((p > 0.3) & (p < 0.3 + 0.7 * ear.crack))[:, None] * (0.7 * ear.crack * alive * s.light)

    # --- plugged in: the cable dances -----------------------------------------------------------------
    if on > 0.02:
        st["swing"] += beats * (0.25 if scene != 2 else 0.125)
        st["run"] += beats * 0.5
        turn = np.clip(1.7 * np.cos(np.pi * st["beat"]), -1, 1)  # up on one beat, down on the next
        up = min(1.0, st["spark"] / 1.5) if s.since < 8 else 1.0
        tall = (0.85 + 0.35 * st["kick"]) * up
        if scene == 0:
            ropes = [(0.0, tall * turn, 2, 0.25)]  # crests on the posts, so they trade places
        elif scene == 1:
            ropes = [(0.0, 1.15 * up, 1, st["swing"])]
        elif scene == 2:
            ropes = [(-0.75, 0.45 * tall, 3, st["swing"]), (0.75, 0.45 * tall, 3, -st["swing"])]
        else:
            ropes = [(0.2 * turn, tall, 2, st["swing"])]
        if scene != 2:  # the brass one swings against it
            m, a, w, p = ropes[0]
            ropes.append((m, -a, w, p if scene == 0 else -p))
        if two:  # both ends are in: a third, half as tall, white hot
            ropes.append((0.0, 0.5 * tall * (turn if scene % 2 else -turn), 1 if scene == 0 else 3, 0.5 + st["swing"]))
        pulse = np.clip(1 - ((st["round"] * 2 + float(-st["run"] % 1)) % 1) * 5, 0, 1)
        for k, (m, a, w, p) in enumerate(ropes):
            body = _rope(st, m, a, w, p, 0.17 * st["bass"] * (1.0 if k < 2 else 0.4))
            coil = (c["cable"] * (0.72 + 0.35 * st["kick"]) if k == 0 else c["brass"] * (0.55 + 0.25 * st["kick"]) if k == 1
                    else c["spark"] * 0.5)
            level = on * alive * s.light
            add(rgb, coil, body * float(level))
            if k < 2:
                add(rgb, c["spark"], body * pulse * float(0.9 * level))
        # each sax lick shoots a short out of the socket
        rgb[st["socket"]] += c["spark"] * (~st["hole"] * (h.shine * h.level) * on * alive * s.hero_light)[:, None]
        if h.note:
            st["reach"] = 0.0
    st["reach"] += beats * 2.5
    # --- the mains: as strong as the beat, in the first minute as much as in the chorus -----------------
    go = s.drive * alive * s.light
    st["bass"] += (ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["wind"] += beats * (0.5 + 1.0 * s.drive)
    # Cable wound up the posts by the bass; before a drop it's pulled up tight, turn by turn
    pull = np.clip(1 - s.togo / 32, 0, 1) * (s.drive < 0.5) * (1 - on)
    high = np.where(st["near"], 0.30 + 0.75 * st["bass"], 0.10 + 0.75 * st["bass"]) * (1 - 0.55 * on) if go > 0.08 else 0.85 * pull
    droop = slack * (1 - on) * (s.drive < 0.5)
    if droop > 0.05:  # gone slack: loose turns slump at the feet of the front posts, and each sax lick hitches them up
        high = np.maximum(high, st["near"] * (0.28 + 0.36 * h.level * h.shine + 0.08 * np.sin(st["beat"] * 0.785)) * droop)
    if go > 0.08 or pull > 0.05 or droop > 0.05:
        turns = (st["wound"] - st["wind"]) % 1 < 0.60
        power = max((0.50 + 0.45 * ear.thump) * go, 0.45 * pull * alive * s.light, (0.34 + 0.4 * st["jolt"]) * droop * alive * s.light)
        add(rgb, c["cable"], turns * (st["tall"] < high) * power, st["posts"])
    if ear.kick and s.drive > 0.3 and (not st["surge"] or st["surge"][-1] > 0.6):
        st["surge"] = st["surge"][-1:] + [0.0]
    for age in st["surge"]:
        gap = 1.05 * age + 0.08 - st["ring"]
        fat = np.clip(gap * 20, 0, 1) * np.clip((0.34 - gap) * 12, 0, 1)
        hit = np.flatnonzero(fat)
        rgb[st["face"][hit]] *= (1 - fat[hit] * go)[:, None]
        add(rgb, c["brass"], fat * 0.95 * go, st["face"])
        add(rgb, c["spark"], (fat > 0) * (np.abs(gap - 0.03) < 0.035) * 0.9 * go, st["face"])
    st["surge"] = [age + beats for age in st["surge"] if age < 1.3]
    st["short"] += beats
    if ear.snap and s.drive > 0.3 and st["short"] > 0.9 and not ear.kick:
        st["short"] = 0.0
    if st["short"] < 1.6 and go > 0.05:  # the short: from the front corners along the rails and round the back
        gap = 1.5 * st["short"] + 0.15 - st["deep"]
        jag = np.sin(st["deep"] * 47 + 9 * np.floor(st["beat"] * 4)) > -0.35
        add(rgb, c["socket"] * 0.6 + c["brass"] * 0.4, (gap > 0) * (gap < 0.62) * jag * 0.9 * go, st["rails"])

    late = max(0.0, 1 - st["spark"] / 7)
    if s.drops and (late > 0 or on > 0.1):
        front = min(2.0, st["spark"] * 2.2) if late > 0 else 0.0
        for idx, far, seed in st["fork"]:
            much = (np.abs(far - float(st["reach"])) < 0.13) * float(on * 0.9 * s.hero_light * alive)
            if late > 0:
                jag = np.sin(far * 41 + float(seed + 5 * np.floor(st["beat"] * 4))) + 0.6 * np.sin(far * 17 - seed)
                fat = (far < front) & (jag > 0.55 - 1.3 * late * (st["spark"] < 1)) & (far > (st["spark"] - 2.5) * 0.45)
                much = much + fat * float(late * 1.1 * alive)
            add(rgb, c["spark"] * c["brass"] ** 0.4, much, idx)

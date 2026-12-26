"""A cook's blowtorch over a tray of custard. Blue cones with needle-white hearts swing down from the
two top front corners, and the cream they linger on bubbles, goes amber, then nearly black. Kicks make
the flame roar, snares pop sugar bubbles, the bass sloshes the custard up the posts. In a breakdown one
flame tightens to a needle. The drop is the spoon: crack, and the whole glaze is tilting amber plates
with cream shining up between them. Every other beat the spoon falls down a front post and hits again;
later the torches come back to melt the pieces, and the second drop breaks it into smaller ones."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "3731736_Fire_Power_Original_Mix", "artist": "", "bpm": 128.0, "seconds": 416}
SWATCHES = {"cream": "#ffdf9a", "amber": "#ff7a08", "burnt": "#4a1200", "gas": "#0a38ff",
            "needle": "#dff2ff", "steel": "#b4ccff"}


def plates(p, seeds):
    """Which plate each light is in, how far it is from the crack, and where it sits on its plate."""
    gap = np.linalg.norm(p[:, None] - seeds[None], axis=2)
    two = np.partition(gap, 1, axis=1)
    mine = gap.argmin(axis=1)
    return mine, (two[:, 1] - two[:, 0]).astype(np.float32), (p - seeds[mine]).astype(np.float32)


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    sets = []
    for many in (15, 28):
        seeds = p[rng.choice(cube.n, 400, replace=False)]
        keep = [np.array([0.1, -0.9, 1.0])]          # spread them out: always the one farthest from the rest
        while len(keep) < many:
            far = np.min([np.linalg.norm(seeds - k, axis=1) for k in keep], axis=0)
            keep.append(seeds[far.argmax()])
        sets.append(plates(p, np.array(keep)) + (many,))
    return {"hero": Hero("bass"), "score": Score(), "at": at, "p": p, "low": np.flatnonzero(p[:, 1] < 0.25), "sets": sets, "rng": rng,
            "heat": np.zeros(cube.n, np.float32), "swing": 0.0, "roar": 0.0, "slosh": 0.0, "time": 0.0,
            "bubbles": [], "turn": rng.random(28) * 6.28, "goal": rng.random(28) * 6.28, "flip": np.zeros(28),
            "hits": [], "open": 0.0, "glaze": 0.0, "beats": 0, "part": 0.0}


def torch(p, side, aim, spread, reach, t):
    """One flame from a top front corner. aim 0 is straight down the post, 1 along the top rail."""
    a = 0.02 + aim * 1.50
    away = p - np.array([side * 0.95, 1.12, 0.93], np.float32)
    way = np.array([-side * np.sin(a), -np.cos(a), -0.02], np.float32)
    along = away @ way
    off = np.sqrt(np.maximum((away * away).sum(axis=1) - along * along, 0))
    lick = 1 + 0.22 * np.sin(11 * along - 1.7 * t) + 0.12 * np.sin(23 * along - 2.9 * t)
    wide = (0.10 + spread * np.clip(along, 0, 3)) * lick
    on = (along > -0.08) & (along < reach)
    body = np.clip((wide - off) * 14, 0, 1) * on
    heart = np.clip((0.35 * wide + 0.03 - off) * 16, 0, 1) * (along > -0.08) * (along < 0.72 * reach)
    return body, heart


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, dt, p, rng = s.ear, f.dt, st["p"], st["rng"]
    beats = dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["bubbles"], st["hits"], st["glaze"], st["open"] = [], [], 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    beat = ear.beat and s.drive > 0.3
    st["time"] += beats * 6.0
    if beat:
        st["beats"] += 1
        st["roar"] = 1.0
        st["goal"] += 1.15 + 0.9 * rng.random(28)
    st["roar"] *= np.exp(-beats / 0.4)
    st["slosh"] += (ear.rumble * s.drive - st["slosh"]) * (1 - np.exp(-beats / 0.25))
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    st["flip"] *= np.exp(-beats / 0.45)
    # A breakdown sets the sugar again
    if s.drop:
        st["glaze"], st["open"] = 1.0, 1.0
        st["hits"] = [[0.0, np.array([0.0, -1.0, 1.0], np.float32)]]
    elif s.calm > 4:
        st["glaze"] *= np.exp(-beats / 1.5)
    elif s.drops and s.drive > 0.7:
        st["glaze"] += (1 - st["glaze"]) * (1 - np.exp(-beats / 2))
    glaze = st["glaze"] if st["glaze"] > 0.01 else 0.0
    quiet = 1 - s.drive
    tight = float(np.clip((s.calm - 8) / 32, 0, 1))     # the roar narrows to a point
    melting = s.drops > 0 and s.scene % 3 == 1          # the torches come back
    soft = 1 - glaze

    # --- the custard, and what the heat has done to it
    st["swing"] += beats / (8 if s.drive > 0.5 else 16)
    sweep = 0.5 - 0.5 * np.cos(2 * np.pi * st["swing"])
    if soft > 0.02:
        low = st["low"]
        q, y = p[low], p[low, 1]
        slope = 0.10 * np.sin(2.2 * q[:, 0] + st["time"] * 0.5) + 0.06 * np.sin(3 * q[:, 2] - st["time"] * 0.4)
        level = -0.84 + (0.45 * st["slosh"] + 0.38 * st["roar"]) * s.drive
        pool = np.clip((level + slope - y) * 12, 0, 1) * np.where(q[:, 2] > -0.5, 1, 0.2)
        lip = np.clip(1.4 - np.abs(level + slope - y) * 12, 0, 1)
        h = st["heat"][low]
        tone = c["cream"] + (c["amber"] - c["cream"]) * np.clip(h * 2, 0, 1)[:, None]
        tone += (c["burnt"] - tone) * np.clip(h * 2 - 1, 0, 1)[:, None]
        rgb[low] += tone * ((pool * (0.42 + 0.2 * st["roar"]) + 0.45 * lip) * soft * alive * (1 - 0.86 * tight))[:, None]

    # --- cracked plates of amber glass
    if glaze:
        mine, gap, on = st["sets"][1 if s.drops % 2 == 0 else 0][:3]
        turn, k = st["turn"][mine], st["hits"]
        lean = on[:, 0] * np.cos(turn) + on[:, 1] * np.sin(turn) + on[:, 2] * np.sin(turn * 0.7 + mine)
        shine = np.clip((lean - 0.13) * 16, 0, 1)
        deep = np.clip(1 - 1.1 * np.abs(lean - 0.27), 0.3, 1)
        st["open"] *= np.exp(-beats / 0.8)
        wide = 0.03 + 0.15 * st["open"] + 0.05 * st["roar"]
        crack = np.clip((wide - gap) * 25, 0, 1)
        whole = glaze * alive * (0.25 + 0.75 * s.drive)
        rgb += c["amber"] * (shine * deep * (1 - crack) * (0.72 + 0.28 * st["roar"]) * whole)[:, None]
        rgb += c["burnt"] * ((1 - shine) * (1 - crack) * 0.3 * whole)[:, None]
        rgb += c["cream"] * (crack * whole * (0.75 + 0.25 * st["roar"]))[:, None]
        rgb += c["cream"] * (st["flip"][mine] * shine * whole * 0.7)[:, None]
        if ear.snap:
            st["flip"][rng.choice(28, 8, replace=False)] = 1.0
        # the spoon: it falls for one beat and lands on the next, left post then right
        step = st["beats"] % 4
        side = -1.0 if step < 2 else 1.0
        if step % 2 == 0 and s.drive > 0.5 and s.since > 1.5:
            fall = min(1.0, max(0.0, f.audio.beat)) ** 1.6
            away = p - np.array([side * 0.95, 1.1 - 2.05 * fall, 0.95], np.float32)
            bowl = np.sqrt((away[:, 0] / 0.55) ** 2 + (away[:, 1] / 0.24) ** 2 + (away[:, 2] / 0.5) ** 2) - 1
            lit = np.clip(-bowl * 6, 0, 1)
            rgb *= (1 - 0.9 * lit)[:, None]
            rgb += c["steel"] * (lit * glaze)[:, None]
        elif beat and s.since > 1.5:
            st["hits"] = st["hits"][-2:] + [[0.0, np.array([side, -1.0, 1.0], np.float32)]]
            st["open"] = max(st["open"], 0.75)
        for hit in st["hits"]:
            hit[0] += beats
            if hit[0] < 1.6:
                away = p - hit[1]
                ring = skin(np.sqrt((away * away).sum(axis=1)) - 2.6 * hit[0], 0.20)
                rgb += c["cream"] * (ring * (1 - hit[0] / 1.6) * glaze)[:, None]

    # --- sugar bubbles, one handful to a snare
    if ear.snap and soft > 0.3 and s.drive > 0.3:
        for x in rng.uniform(-1, 1, 3):
            st["bubbles"].append([0.0, np.array([x, rng.uniform(-1, -0.4), 1.0], np.float32)])
        st["bubbles"] = st["bubbles"][-9:]
    for b in st["bubbles"]:
        b[0] += beats
        if b[0] < 1:
            away = p - b[1]
            d = np.sqrt((away * away).sum(axis=1)) - 0.55 * b[0] ** 0.5
            rgb += c["amber"] * (1.2 * skin(d, 0.11) * (1 - b[0]) * soft)[:, None]
    st["bubbles"] = [b for b in st["bubbles"] if b[0] < 1]

    # --- the flames, over everything
    st["part"] += (float(melting) - st["part"]) * (1 - np.exp(-beats / 1.0))
    flame = max(soft, 0.9 * st["part"] * s.drive) * alive
    hot = np.zeros(len(p), np.float32)
    if flame > 0.02:
        spread = 0.12 + 0.13 * st["roar"] * s.drive - 0.12 * tight
        reach = 1.9 + 0.9 * st["roar"] * s.drive + 0.3 * quiet
        both = s.drive > 0.5
        for side in ((-1, 1) if both else (-1,)):
            aim = sweep if side < 0 else 1 - sweep
            aim = aim * (1 - tight)                      # the needle ends on the post
            body, heart = torch(p, side, aim, spread, reach, st["time"])
            rgb *= (1 - 0.85 * flame * body)[:, None]
            rgb += c["gas"] * (body * flame * (0.75 + 0.25 * st["roar"]) * (1 - 0.6 * tight))[:, None]
            rgb += c["needle"] * (heart * flame * (0.8 - 0.35 * tight))[:, None]
            hot += body
    st["heat"] += (np.clip(hot, 0, 1) * 0.55 * (1.05 - st["heat"]) - 0.045 * st["heat"]) * min(beats, 0.5)
    np.clip(st["heat"], 0, 1, out=st["heat"])
    rgb *= s.light

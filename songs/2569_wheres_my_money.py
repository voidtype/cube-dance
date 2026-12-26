"""A man who owes money, held upside down out of a window. Two sodium-orange fists grip the front
of the frame and a navy body hangs between them, a red tie swinging a little behind it.
Every snare is a shake of the fists. Every bass note whips the body from corner to corner, and every kick
knocks coins out of his pockets: silver and gold pelting down the posts onto a heap of gold that grows on the
floor. When it's calm he just hangs there and one mean little coin falls. Before a drop they hold him
dead still. On the drop the fists open, everything he owns comes out, and they slap shut again lower down.
Each eight bars he's treated differently: whipped, swung right over the top, joined by a friend, pumped up and down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where's My Money (Original Mix)", "artist": "TC", "bpm": 173.0, "seconds": 317}
SWATCHES = {"sodium": "#ff6a00", "knuckle": "#ffc070", "navy": "#0c2cff", "suit": "#0818a0", "tie": "#ff0a18",
            "face": "#ffe0c0", "gold": "#ffa800", "silver": "#d8ecff"}
TURNS, ROWS, COINS = 120, 180, 56


def setup(cube):
    at = Place(cube)
    pillar = (np.abs(at.x) > 0.82) & (np.abs(at.z) > 0.82)
    front = at.z > 0.8
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": at,
        "depth": np.where(front, 1.0, np.where(at.z > -0.8, 0.75, 0.6)).astype(np.float32), "front": front,
        "hands": front & (np.abs(at.x) > 0.70), "ledge": front & (at.y > 0.8),
        "drops_on": np.flatnonzero(pillar), "row": np.clip(at.up * ROWS, 0, ROWS - 1).astype(int)[pillar],
        "which": at.quarter[pillar],
        "bank": (np.clip(np.abs(at.x * at.z), 0, 1) ** 1.5).astype(np.float32),
        # coins: height, speed, post, is it gold. Height below 0 is a coin that's gone
        "cy": np.full(COINS, -1.0), "cv": np.zeros(COINS), "cq": np.zeros(COINS, int), "cg": np.zeros(COINS, bool),
        "next": 0, "angle": 0.2, "speed": 0.0, "tie": 0.2, "tie_speed": 0.0, "side": 1.0, "trail": np.zeros(TURNS),
        "grip": 0.94, "shake": 0.0, "slap": 0.0, "open": 0.0, "scene": 0, "heap": 0.03, "clink": 0.0, "clock": 0.0, "bob": 0.0,
        "spin": 1.0,
    }


def spill(s, rng, count, front=0.65):
    """Shake this many coins loose, most of them down the two front posts."""
    fronts, backs = np.array([0, 1]), np.array([2, 3])  # quarters 0 and 1 have z above 0
    for j in range(count):
        i = s["next"] = (s["next"] + 1) % COINS
        s["cy"][i] = min(1.0, s["grip"] + 0.03) + 0.16 * rng.random() * (count > 4)
        s["cv"][i] = 0.08 + 0.22 * rng.random()
        s["cq"][i] = (fronts if rng.random() < front else backs)[j % 2]
        s["cg"][i] = rng.random() < 0.6


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, rng = st["hero"], st["at"], f.cube.rng
    s = st["score"].follow(f, h)
    ear = s.ear
    b = min(0.12, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["cy"][:] = -1.0
        st["trail"][:] = 0
        st.update(heap=0.03, shake=0.0, open=0.0, slap=0.0)
    busy = float(np.clip((s.drive - 0.35) / 0.4, 0, 1))
    hold = float(np.clip(1 - (s.togo - 1) / 11, 0, 1)) if s.togo < 12 else 0.0  # they stop, and wait for an answer
    act = int(s.scene) % 4 if s.drops else 0
    if s.drops >= 3:
        act = (act + 2) % 4  # later on the friend goes first
    st["clock"] += b

    # --- the fists: a new grip on the drop and every eight bars
    st["open"] = max(0.0, st["open"] - b)
    if s.drop or s.scene != st["scene"] and busy > 0.5:
        st["open"] = 1.0
    if st["open"] == 0 and st["slap"] < 0:
        st["slap"] = 1.0
        st["shake"] = 1.0
    elif st["open"] > 0:
        st["slap"] = -1.0
    else:
        st["slap"] *= np.exp(-b / 0.8)
    st["scene"] = s.scene
    if ear.snap:
        st["shake"] = 1.0
    st["shake"] *= np.exp(-b / 0.45)
    shake = st["shake"] * (1 - 0.7 * hold)
    if ear.beat:
        st["bob"] = 1.0
    st["bob"] *= np.exp(-b / 0.5)
    want = 0.94 - 0.13 * (int(s.scene) % 4 if s.drops else 0) - 0.30 * st["bob"] * (act == 3) * busy
    st["grip"] += (want - st["grip"]) * (1 - np.exp(-b / 0.12))
    grip = st["grip"] + 0.035 * shake * np.sin(2 * np.pi * 3 * st["clock"])

    # --- the body: a pendulum from between the fists, thrown by the bass
    if h.note:
        st["side"] = -st["side"]
    if ear.snap and act == 1:
        st["spin"] = -st["spin"]
    lazy = 0.42 * np.sin(2 * np.pi * st["clock"] / 8)
    if act == 1 and busy > 0.5 and hold == 0:  # right over the top and round again
        st["angle"] += st["spin"] * b * 2 * np.pi / 3
        st["speed"] = 0.0
    else:
        st["angle"] = (st["angle"] + np.pi) % (2 * np.pi) - np.pi
        thrown = st["side"] * (0.72 + 0.65 * min(1.0, h.pitch))
        goal = (lazy + (thrown - lazy) * busy) * (1 - hold)
        st["speed"] += (55 * (goal - st["angle"]) - 8 * st["speed"]) * b
        st["angle"] += st["speed"] * b
    st["tie_speed"] += (30 * ((st["angle"] - st["tie"] + np.pi) % (2 * np.pi) - np.pi) - 5 * st["tie_speed"]) * b
    st["tie"] += st["tie_speed"] * b
    body = st["angle"] + 0.13 * shake * np.sin(2 * np.pi * 4 * st["clock"])
    turn = np.arctan2(at.x, (2 * grip - 1) - at.y)  # 0 is straight down from the grip

    def off(angle):
        return np.abs((turn - angle + np.pi) % (2 * np.pi) - np.pi)

    wide = (0.25 + 0.17 * h.level * busy) * (1 - 0.45 * hold)
    st["trail"] *= np.exp(-b / 0.2)
    mids = (np.arange(TURNS) + 0.5) / TURNS * 2 * np.pi - np.pi
    st["trail"] = np.maximum(st["trail"], np.abs((mids - body + np.pi) % (2 * np.pi) - np.pi) < wide)
    trail = st["trail"]
    pair = act == 2 and busy > 0.5
    if pair:
        trail = np.maximum(trail, trail[::-1])
    blur = trail[np.clip(((turn + np.pi) / (2 * np.pi) * TURNS).astype(int), 0, TURNS - 1)]

    # --- coins
    if ear.kick and busy > 0.3 and hold < 0.3:
        spill(st, rng, 12 if s.since < 16 else 6 if s.storm > 0.6 else 4)
    elif ear.snap and busy <= 0.3 and (st["cy"] > 0).sum() < 2:
        spill(st, rng, 1, 1.0)
    if s.drop:
        spill(st, rng, 40)
        st["heap"] = max(st["heap"], 0.10)
    up = st["cy"] > 0
    st["cv"][up] += 0.42 * b
    st["cy"][up] -= st["cv"][up] * b
    landed = int((up & (st["cy"] <= 0)).sum())
    st["clink"] = min(1.0, st["clink"] * np.exp(-b / 0.5) + 0.25 * landed)
    st["heap"] = min(0.30, st["heap"] + 0.0009 * landed)
    st["heap"] -= (st["heap"] - 0.03) * (1 - np.exp(-b / 60)) * (1 - busy)

    # --- draw: the heap, the ghost of the swing, the arms
    calm = 1 - 0.75 * hold
    lump = st["bank"] * (st["heap"] + 0.02) * (1 + 0.25 * st["bob"] * busy) * (1 - 0.6 * hold)
    heap = at.up < 1.1 * lump - 0.02
    glint = (at.grain + st["clock"] * (0.10 + 0.25 * at.lane)) % 1.0 > 0.86
    rgb += c["gold"] * (heap * alive * calm * (0.20 + 0.18 * busy + 0.25 * st["clink"] + 0.6 * glint * busy))[:, None]
    rgb += c["suit"] * (np.maximum(blur - 0.2, 0) * 1.25 * st["depth"] * alive * (0.35 + 0.65 * busy) * calm)[:, None]
    arms = st["hands"] & (at.up > grip)
    snare = shake * (0.3 + 0.7 * busy)
    rgb += c["sodium"] * ((arms * 0.32 + st["ledge"] * (0.05 + 0.85 * snare)) * alive * calm)[:, None]
    rgb += c["sodium"] * (((at.y > 0.8) & ~st["front"]) * 0.55 * snare * busy * calm * alive)[:, None]

    # Coins are drawn on four strips of rows, then laid on the posts
    if up.any():
        strip = np.zeros((4, ROWS, 3), np.float32)
        for i in np.flatnonzero(st["cy"] > 0):
            low = int(st["cy"][i] * ROWS)
            tone = c["gold"] if st["cg"][i] else c["silver"]
            tail = low + 8 + int(16 * st["cv"][i])
            strip[st["cq"][i], low + 7:tail] = np.maximum(strip[st["cq"][i], low + 7:tail], tone * 0.35)
            strip[st["cq"][i], low:low + 7] = tone
        rgb[st["drops_on"]] = np.maximum(rgb[st["drops_on"]], strip[st["which"], st["row"]] * calm * alive)
    rgb *= s.light

    # --- on top: the man himself, then the fists that have him
    near = off(body)
    if pair:
        near = np.minimum(near, off(-body))
    man = near < np.where(at.z < -0.8, 0.5 * wide, wide)  # thinner on the far side
    head = (near < 0.5 * wide) & (at.y < -0.78) & st["front"]
    glow = (0.45 + 0.55 * max(h.level * busy, 0.3)) * alive * s.hero_light * (1 - 0.45 * hold)
    rgb[man] *= 0.35
    rgb += c["navy"] * (man * st["depth"] * glow)[:, None]
    rgb[head] = c["face"] * glow
    tie = (off(st["tie"]) < 0.075) & st["front"] & ~head & (at.up < grip)
    rgb[tie] = c["tie"] * min(1.0, glow * 1.3)
    held = st["hands"] & (np.abs(at.up - grip) < 0.135)
    fingers = ((at.up - grip + 0.135) / 0.0675) % 1.0 < 0.74
    shut = 0.12 if st["open"] > 0 else 1.0
    tone = c["sodium"] + (c["knuckle"] - c["sodium"]) * min(1.0, 0.8 * shake + max(0.0, st["slap"]))
    power = (0.62 + 0.38 * max(shake, st["slap"])) * shut * alive * s.hero_light * (1 - 0.3 * hold)
    rgb[held] = (tone * power) * (0.12 + 0.88 * fingers[held])[:, None]

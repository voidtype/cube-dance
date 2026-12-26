"""Skydivers linking up. Eight peach dots tumble loose around the front frame, each at its own speed, while thin blue
wind lines rush up the posts past them. On the snare one hand catches the next: a warm bar shoots out from both divers and
locks white where it meets, and until the drop the oldest grip slips again. At the drop the last gap closes, all eight
snap to equal spacing and the whole star turns as one rigid thing that heaves on the kick. The voice squeezes the
hands: every syllable runs round the ring from wrist to wrist. Later the linked star bunches up and stretches like a
chain without ever letting go, and from the second drop a rose star turns against it on the back."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Latch", "artist": "Disclosure, Sam Smith", "bpm": 122.0, "seconds": 255}
SWATCHES = {"peach": "#ff9a5c", "grip": "#ff5a1f", "rose": "#d81e5b", "wind": "#2f8cff", "wrist": "#fff0dc"}
KNOBS = {"wind": Knob(1.0, 0.0, 1.6), "spin": Knob(1.0, 0.3, 2.0)}
PADS = {"grab": Pad("fire", "grip"), "latch": Pad("fire", "wrist")}
N = 8


def lap(p):
    """How far round the square frame each light is, 0-1 clockwise from the top left."""
    x, y = p[:, 0], p[:, 1]
    a = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, x, 4 * 1.35 - x), np.where(x > 0, 2 * 1.35 - y, 6 * 1.35 + y))
    return ((a + 1.35) / 10.8 % 1.0).astype(np.float32)


def setup(cube):
    p, at = cube.xyz.astype(np.float32), Place(cube)
    ring = np.flatnonzero(np.abs(p[:, 2]) > 0.94)
    u = lap(p[ring])
    front = p[ring, 2] > 0
    wind = np.flatnonzero(cube.posts)
    arms = np.flatnonzero((np.abs(p[:, 2]) <= 0.94) & (np.abs(p[:, 0]) > 1.25))
    rng = cube.rng
    return {"voice": Hero("voice", 280, 1100), "score": Score(), "ring": ring, "front": front,
            "u": np.where(front, u, (1 - u) % 1.0), "face": np.abs(p[ring, 2]) > 1.25,
            "wind": wind, "wy": p[wind, 1], "lane": at.lane[wind], "wfront": np.where(p[wind, 2] > 0, 1.0, 0.6),
            "arms": arms, "az": p[arms, 2],
            "pos": np.arange(N) / N + 0.03 * rng.random(N), "own": rng.uniform(-1, 1, N), "tumble": rng.random(N) * 6,
            "held": np.zeros(N, bool), "link": np.zeros(N), "age": np.full(N, 99.0), "flash": np.zeros(N),
            "clock": 0.0, "gust": 0.0, "squeeze": [], "heave": 0.0, "last": 9.0, "asked": 0.0, "sing": 0}


def grab(s, k):
    s["held"][k], s["age"][k], s["flash"][k] = True, 0.0, 0.0


def render(f, rgb):
    s, c, voice, rng = f.state, f.colour, f.state["voice"], f.cube.rng
    sc = s["score"].follow(f, voice)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["held"][:], s["link"][:], s["squeeze"] = False, 0, []
    s["clock"] += beats
    s["last"] += beats
    s["age"] += beats
    s["asked"] = 32.0 if f.pad["latch"].pressed else max(0.0, s["asked"] - beats)
    locked = sc.since < 16 or sc.storm > 0.5 and sc.drops > 0 or s["asked"] > 0
    pos, held = s["pos"], s["held"]

    # --- hands ---------------------------------------------------------------------------
    if sc.drop or f.pad["latch"].pressed:
        for k in np.flatnonzero(~held):
            grab(s, k)
        s["heave"] = 1.6
    elif locked:
        for k in np.flatnonzero(~held)[:1]:
            grab(s, k)
    elif (ear.snap or f.pad["grab"].pressed) and s["last"] > 0.7:
        s["last"] = 0.0
        most = int(min(6, 2 + sc.opened // 32))
        while held.sum() >= most:                                  # the oldest grip slips
            old = int(np.argmax(np.where(held, s["age"], -1)))
            held[old] = False
        free = np.flatnonzero(~held & (s["link"] < 0.3))
        if len(free):
            grab(s, int(rng.choice(free)))
    s["link"] += np.clip(np.where(held, 1.0, 0.0) - s["link"], -beats * 3, beats * 3.5 if not locked else beats * 9)
    s["flash"] = np.where(held & (s["link"] > 0.98), s["flash"] + beats, 0.0)

    # --- falling, or flying as one ------------------------------------------------------------
    gap = np.diff(np.append(pos, pos[0] + 1))
    if locked:
        way = 1 if sc.drops % 2 else -1
        pace = (1 / 20 if sc.drops < 3 else 1 / 14) * way * f.knob["spin"] * (0.6 + 0.8 * ear.thump)
        bunch = sc.scene % 2 == 1 and sc.since > 16                # still linked, but in a chain that pulls in and out
        tight = 0.5 + 0.5 * np.cos(sc.since * np.pi / 8) if bunch else 1.0
        want = (0.55 + 0.45 * tight) / N
        slot = pos.mean() + (np.arange(N) - (N - 1) / 2) * want
        pos += (slot - pos) * (1 - np.exp(-beats / (0.10 if sc.since < 2 else 0.35))) + pace * beats
    else:
        drift = 0.030 * s["own"] * np.sin(s["clock"] * (0.25 + 0.1 * np.abs(s["own"])) + s["tumble"])
        pull = np.where(held, gap - 0.10, 0.0)                    # those holding on draw together
        push = np.clip(0.055 - gap, 0, 1) * 4
        go = drift + 0.022 + 0.5 * (pull - np.roll(pull, 1)) - (push - np.roll(push, 1))
        pos += go * beats * (0.45 + 0.75 * sc.drive)
        pos[1:] = np.maximum.accumulate(pos)[1:] + np.where(np.diff(pos) <= 0.01, 0.01, 0)
    if pos[0] > 1:
        pos -= 1.0
    elif pos[0] < 0:
        pos += 1.0
    gap = np.diff(np.append(pos, pos[0] + 1)).clip(1e-3)
    s["heave"] = max(s["heave"] * np.exp(-beats / 0.35), ear.thump * sc.drive)

    # --- the wind -----------------------------------------------------------------------------------
    s["gust"] += beats * (0.35 + 0.65 * sc.drive)
    lane = s["lane"]
    blow = (s["wy"] * 0.33 - s["gust"] * (0.7 + 0.5 * lane) + lane * 7) % 1.0
    streak = np.clip((0.13 + 0.10 * ear.air + 0.08 * sc.drive - blow) * 40, 0, 1) * (blow * 5 + 0.25).clip(0, 1)
    rgb[s["wind"]] += c["wind"] * (streak * s["wfront"] * f.knob["wind"] * (0.40 if locked else 0.75))[:, None]

    # --- the star -------------------------------------------------------------------------------------
    rel = (s["u"] - pos[0]) % 1.0
    k = np.clip(np.searchsorted(pos - pos[0], rel, "right") - 1, 0, N - 1)
    part = (rel - (pos - pos[0])[k]) / gap[k]
    close = np.minimum(part, 1 - part)
    who = np.where(part < 0.5, k, (k + 1) % N)
    metres = close * gap[k] * 10.8
    front, face = s["front"], s["face"]
    twin = locked and sc.drops >= 2
    show = np.where(front, 1.0, 0.75 if twin else 0.25)
    near = (0.5 * s["link"][k] - close) * gap[k] * 10.8            # a bar comes out of both ends
    thick = np.where(face, 1.0, min(1.0, s["heave"] * 1.1))        # it heaves through the whole beam on the kick
    bar = np.clip(near * 25, 0, 1) * thick * (0.50 + 0.25 * s["heave"] + 0.30 * voice.level) * (s["link"][k] > 0.02)
    limp = 0.72 + 0.28 * np.sin(s["clock"] * (1.6 + np.abs(s["own"])) + s["tumble"])
    size = (0.19 + 0.07 * limp + 0.08 * s["heave"]) if not locked else np.full(N, 0.24 + 0.08 * s["heave"])
    dot = np.clip((size[who] - metres) * 25, 0, 1) * (limp[who] if not locked else 1.0)
    shut = s["flash"]
    lock = np.where((shut > 0) & (shut < 0.8), 1 - shut / 0.8, 0.0)
    if locked and ear.crack > 0.1:
        lock = np.maximum(lock, 0.8 * ear.crack)                   # wrists glint on the snare
    wrist = np.clip((0.13 - (0.5 - close) * gap[k] * 10.8) * 25, 0, 1) * lock[k]

    # --- the voice squeezes the hands ---------------------------------------------------------------
    if voice.note:
        s["sing"] = (s["sing"] + 3) % N
        s["squeeze"] = s["squeeze"][-3:] + [[s["sing"], 0.0]]
    run = np.zeros(len(rel), np.float32)
    for q in s["squeeze"]:
        q[1] += beats
        away = np.abs((s["u"] - pos[q[0]] + 0.5) % 1.0 - 0.5)
        on = np.clip((0.020 - np.abs(away - 0.16 * q[1])) * 90, 0, 1)
        np.maximum(run, on * min(1.0, (3 - q[1]) * 1.2), out=run)
    s["squeeze"] = [q for q in s["squeeze"] if q[1] < 2.9]
    run *= np.maximum(bar > 0.05, dot > 0.05)                      # only through held hands
    white = np.maximum(wrist, run) * show * sc.hero_light
    warm = np.where(front[:, None], c["grip"], c["rose"])
    body = warm * (bar * (1 - dot))[:, None] + np.where(front[:, None], c["peach"], c["rose"]) * dot[:, None]
    body *= (show * sc.light)[:, None]
    solid = np.clip(np.maximum(bar, dot) * 2, 0, 1) * front
    r = s["ring"]
    rgb *= sc.light
    rgb[r] = rgb[r] * (1 - solid)[:, None] + body
    rgb[r] = rgb[r] * (1 - white)[:, None] + c["wrist"] * white[:, None]
    if twin:                                                       # the two stars reach for each other
        reach = 0.95 - 0.95 * max(voice.level, 0.6 * s["heave"])
        rgb[s["arms"]] += c["rose"] * ((np.abs(s["az"]) > reach) * 0.7 * sc.light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("grab", c["grip"], 0.2 + 0.1 * held.sum())
    f.light("latch", c["wrist"], 0.3 + 0.7 * min(1.0, s["heave"]))

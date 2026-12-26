"""Skydivers linking up. Eight peach dots tumble loose around the front frame, each at its own speed, while thin blue
wind lines rush up the posts past them. On the snare one hand catches the next: a warm bar shoots out from both divers and
locks white where it meets, then the oldest grip slips again. At the drop the last gap closes and they snap into a star:
four hard peach arms with black sky between them, jumping round a step on every kick and stretching for the corners.
Every eight bars they fly it differently, and once the wind gets the whole cube, blue bars pouring up from the floor and
closing over the roof with four small divers in it. From the second drop a three-armed rose star takes over the front and
turns the other way, with the peach one behind it. The voice squeezes the hands: a white ring runs out along the arms."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Latch", "artist": "Disclosure, Sam Smith", "bpm": 122.0, "seconds": 255}
SWATCHES = {"peach": "#ff6a2c", "grip": "#ff4a12", "rose": "#d81e5b", "wind": "#2f8cff", "wrist": "#fff0dc"}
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
    # The way the wind goes: out along the floor from its middle, up the posts, in over the roof, 0 to 3 edges
    post = np.abs(p[:, [0, 2]]).min(axis=1) > 0.94
    level = np.where(np.abs(p[:, 0]) < np.abs(p[:, 2]), np.abs(p[:, 0]), np.abs(p[:, 2])) / 1.35
    flow = np.where(post, 1.5 + p[:, 1] / 1.35, np.where(p[:, 1] < 0, 0.5 * level, 3 - 0.5 * level))
    return {"voice": Hero("voice", 280, 1100), "score": Score(), "ring": ring, "front": front,
            "u": np.where(front, u, (1 - u) % 1.0), "rim": (np.abs(p[ring, 2]) > 1.25) & (np.abs(p[ring, :2]).max(axis=1) > 1.25),
            "wind": wind, "wy": p[wind, 1], "lane": at.lane[wind], "wfront": np.where(p[wind, 2] > 0, 1.0, 0.6),
            "arms": arms, "az": p[arms, 2],
            "pos": np.arange(N) / N + 0.03 * rng.random(N), "own": rng.uniform(-1, 1, N), "tumble": rng.random(N) * 6,
            "held": np.zeros(N, bool), "link": np.zeros(N), "age": np.full(N, 99.0), "flash": np.zeros(N),
            "flow": flow.astype(np.float32), "flane": at.lane.astype(np.float32),
            "turn": 0.0, "to": 0.0, "steps": 0, "stepped": 9.0, "was": False, "sung": 9.0, "even": 0.0, "odd": 0.0,
            "clock": 0.0, "gust": 0.0, "squeeze": [], "heave": 0.0, "last": 9.0, "asked": 0.0, "sing": 0}


def grab(s, k):
    s["held"][k], s["age"][k], s["flash"][k] = True, 0.0, 0.0


def star(f, rgb, s, sc, ear, beats):
    """Linked: hard arms with black at least as wide between them, a step on every kick."""
    c, voice = f.colour, s["voice"]
    rose = sc.drops >= 2 and sc.drops % 2 == 0 or sc.drops > 4
    act = sc.scene % 4 if sc.since < 900 else 0
    n = 3 if rose else 4
    way = -1 if rose else 1
    s["stepped"] += beats
    s["sung"] += beats
    if voice.note:
        s["sung"] = 0.0
    if sc.drop or (ear.kick or ear.beat) and s["stepped"] > 0.6:
        s["stepped"] = 0.0
        s["steps"] += 1
        if act == 3 and s["steps"] % 8 > 3:                          # four one way, four back
            way = -way
        s["to"] += way / (4 * n)
    s["turn"] += (s["to"] - s["turn"]) * (1 - np.exp(-beats / 0.07))
    pull = np.exp(-s["stepped"] / 0.45)
    s["even"], s["odd"] = pull, ear.crack if act == 1 else pull
    r, front, u = s["ring"], s["front"], s["u"]
    glow = sc.light if sc.since > 3 else 1.0

    if act == 2:                                                     # the sky's own eight bars
        s["gust"] += beats * 0.25
        lane = s["flane"]
        blow = (s["flow"] * 0.85 - s["gust"] * (1.5 + 0.5 * (lane > 0.5)) + lane * 0.35) % 1.0
        bar = (blow < 0.30 + 0.16 * ear.thump).astype(np.float32)
        head = (blow > 0.24 + 0.16 * ear.thump) * bar
        far = 0.45 + 0.55 * (f.cube.xyz[:, 2] > 0)
        rgb += c["wind"] * (bar * far * (0.55 + 0.45 * ear.thump) * f.knob["wind"] * glow)[:, None]
        rgb += c["wrist"] * (head * far * (0.25 + 0.5 * ear.crack) * glow)[:, None]
    else:                                                            # a little of it, thin, up the back
        lane = s["lane"]
        s["gust"] += beats * 0.9
        blow = (s["wy"] * 0.33 - s["gust"] * (0.7 + 0.5 * lane) + lane * 7) % 1.0
        rgb[s["wind"]] += c["wind"] * ((blow < 0.16) * (s["wfront"] < 0.9) * 0.6 * f.knob["wind"] * glow)[:, None]

    def arms(count, turn):
        d = (u * count - turn * count) % 1.0
        k = np.floor((u * count - turn * count) % count).astype(int)
        away = np.minimum(d, 1 - d) / count                          # from the middle of the nearest arm, in laps
        k = (k + (d > 0.5)) % count
        most = 0.25 / count                                          # never wider than the gap
        kick = np.where(k % 2 == 0, s["even"], s["odd"])
        if act == 2:
            half = np.full(len(u), 0.016 + 0.008 * ear.thump)
        else:
            half = most * (0.62 + 0.38 * kick)
        half = half * min(1.0, 0.35 + sc.since / 0.25)
        body = np.clip((half - away) * 350, 0, 1)
        grip = np.clip((0.010 - away) * 400, 0, 1) * (0.25 + 0.75 * ear.crack)          # wrists in the middle
        ring = np.clip((0.007 - np.abs(away - 0.05 * s["sung"])) * 350, 0, 1) * (s["sung"] < 1.6)
        return body, np.maximum(grip, ring * (0.5 + 0.5 * voice.level)) * (body > 0.2)

    body, white = arms(n, s["turn"])
    tone = c["rose"] if rose else c["peach"]
    if act == 2:
        tone = c["peach"]
    shine = 0.80 + 0.20 * pull
    if sc.since < 2:
        white = np.maximum(white, body * (1 - sc.since / 2) * 0.7)   # the last grip closing
    on = body * front
    rgb[r] = rgb[r] * (1 - on)[:, None] + tone * (on * shine * glow)[:, None]
    lit = white * front * sc.hero_light if sc.since > 3 else white * front
    rgb[r] = rgb[r] * (1 - lit)[:, None] + c["wrist"] * lit[:, None]
    if act != 2:                                                     # the other star, behind, going the other way
        body, _ = arms(7 - n if sc.drops >= 2 else n, 0.125 - s["turn"])
        rgb[r] += (c["grip"] if rose or sc.drops < 2 else c["rose"]) * (body * ~front * 0.5 * glow)[:, None]
    if rose and act != 2:                                            # and arms reach through between them
        rgb[s["arms"]] += c["rose"] * ((np.abs(s["az"]) > 0.95 - 0.7 * pull) * 0.55 * glow)[:, None]
    np.clip(rgb, 0, 1, out=rgb)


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
    locked = sc.since < 16 or sc.storm > 0.7 and sc.drops > 0 or s["asked"] > 0
    pos, held = s["pos"], s["held"]

    if locked:
        s["was"] = True
        if sc.drop or f.pad["latch"].pressed:
            s["heave"] = 1.6
        s["heave"] = max(s["heave"] * np.exp(-beats / 0.35), ear.thump * sc.drive)
        star(f, rgb, s, sc, ear, beats)
        f.light("grab", c["grip"], 0.9)
        f.light("latch", c["wrist"], 0.3 + 0.7 * min(1.0, s["heave"]))
        return
    if s["was"]:                                                     # they let go, from where the star was
        s["was"] = False
        pos[:] = s["turn"] % (1 / N) + np.arange(N) / N
        held[:], s["link"][:] = False, 0
    last = sc.togo < 4 and sc.since > 19                             # the last bar: nobody holding anybody
    if last:
        held[:] = False

    # --- hands ---------------------------------------------------------------------------
    if (ear.snap or f.pad["grab"].pressed) and s["last"] > 0.7 and not last:
        s["last"] = 0.0
        most = int(min(3, 1 + sc.opened // 32))
        while held.sum() >= most:                                  # the oldest grip slips
            old = int(np.argmax(np.where(held, s["age"], -1)))
            held[old] = False
        free = np.flatnonzero(~held & (s["link"] < 0.3))
        if len(free):
            grab(s, int(rng.choice(free)))
    s["link"] += np.clip(np.where(held, 1.0, 0.0) - s["link"], -beats * 3, beats * 3.5)
    s["flash"] = np.where(held & (s["link"] > 0.98), s["flash"] + beats, 0.0)

    # --- falling, or flying as one ------------------------------------------------------------
    gap = np.diff(np.append(pos, pos[0] + 1))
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
    rgb[s["wind"]] += c["wind"] * (streak * s["wfront"] * f.knob["wind"] * (0.25 if last else 0.75))[:, None]

    # --- the star -------------------------------------------------------------------------------------
    rel = (s["u"] - pos[0]) % 1.0
    k = np.clip(np.searchsorted(pos - pos[0], rel, "right") - 1, 0, N - 1)
    part = (rel - (pos - pos[0])[k]) / gap[k]
    close = np.minimum(part, 1 - part)
    who = np.where(part < 0.5, k, (k + 1) % N)
    metres = close * gap[k] * 10.8
    front, rim = s["front"], s["rim"]
    show = np.where(front, 1.0, 0.0)
    near = (0.5 * s["link"][k] - close) * gap[k] * 10.8            # a bar comes out of both ends
    arm = 0.12 + 0.36 * min(1.0, s["heave"])  # on the kick every body stretches along its own arms
    thick = np.where(rim, 1.0, np.clip((arm - metres) * 25, 0, 1))  # the held hands are one thin line
    bar = np.clip(near * 25, 0, 1) * thick * (0.60 + 0.20 * s["heave"] + 0.20 * voice.level) * (s["link"][k] > 0.02)
    limp = 0.72 + 0.28 * np.sin(s["clock"] * (1.6 + np.abs(s["own"])) + s["tumble"])
    size = (0.13 + 0.06 * limp + 0.05 * s["heave"])
    dot = np.clip((size[who] - metres) * 25, 0, 1) * limp[who]
    shut = s["flash"]
    lock = np.where((shut > 0) & (shut < 0.8), 1 - shut / 0.8, 0.0)
    wrist = np.clip((0.13 - (0.5 - close) * gap[k] * 10.8) * 25, 0, 1) * lock[k]

    # --- the voice squeezes the hands ---------------------------------------------------------------
    if voice.note:
        s["sing"] = (s["sing"] + 3) % N
        s["squeeze"] = s["squeeze"][-1:] + [[s["sing"], 0.0]]
    run = np.zeros(len(rel), np.float32)
    for q in s["squeeze"]:
        q[1] += beats
        away = np.abs((s["u"] - pos[q[0]] + 0.5) % 1.0 - 0.5)
        on = np.clip((0.012 - np.abs(away - 0.16 * q[1])) * 90, 0, 1)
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
    np.clip(rgb, 0, 1, out=rgb)
    f.light("grab", c["grip"], 0.2 + 0.1 * held.sum())
    f.light("latch", c["wrist"], 0.3 + 0.7 * min(1.0, s["heave"]))

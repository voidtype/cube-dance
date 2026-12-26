"""The big lift, practised in a lake.

A white bar runs along the floor towards a dark one that waits on the right-hand post. It jumps, it
opens out into a whole plank, it wobbles, and it's fumbled back into the green water with a splash.
Three tries, each a bit higher. The kick sends a ring across the lake, the snare throws spray up the
posts and the bass lifts the water. At the drop the plank goes all the way up and is held flat over
the top ring in warm peach, dead still for a full bar, with the lake gone gold under it. Then it
turns: tipping round like a dish the first time, and right over and over the second.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "I Got You (feat. Tyler Daley)", "artist": "Shy Fx, Breakage, Break, Tyler Daley", "bpm": 170.0, "seconds": 262}
SWATCHES = {"lake": "#007a4d", "deep": "#00402f", "reed": "#4dff9a", "white": "#f4fff6",
            "peach": "#ff9455", "gold": "#ffb02e"}
KNOBS = {"water": Knob(1.0, 0.3, 1.4), "lift": Knob(1.0, 0.4, 1.4)}
APEX = (-0.22, 0.14, 0.48)  # how high each try gets


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.6
    return {
        "hero": Hero("voice", 250, 1100), "score": Score(), "at": at, "front": front,
        "face": np.where(front, 1.0, 0.40).astype(np.float32),
        "side": np.where(np.abs(z) >= np.abs(x), x, z).astype(np.float32),
        "upright": np.abs(x) > 0.68, "partner": front & (x > 0.68),
        "outer": np.maximum(np.abs(x), np.abs(z)) > 0.84,
        "loud": 0.0, "most": 0.45, "full": 0.0, "q": 0.0, "rings": [], "spray": [], "flip": 1.0,
        "h": -0.9, "len": 0.35, "xc": -1.1, "ax": 0.0, "az": 0.0, "turn": 0.0, "spin": 0.0,
        "prop": 0.0, "warm": 0.0, "shut": 0.0, "wet": 0.0, "swell": 0.0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, x, y, z = s.ear, g.x, g.y, g.z
    beats = f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        v["rings"].clear(), v["spray"].clear()
        v.update(warm=0.0, prop=0.0, shut=0.0, q=0.0)

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy * 0.5
    v["loud"] += (now - v["loud"]) * (1 - np.exp(-f.dt / 0.6))
    v["most"] = max(v["loud"], v["most"] * np.exp(-f.dt / 240), 0.45)
    alive = min(1.0, 4 * f.energy)
    ease("full", float(np.clip((v["loud"] / v["most"] - 0.45) / 0.35, 0, 1)) * alive, 1.0, 3.0)
    full = v["full"]
    ease("shut", float(s.togo < 4 and s.since > 20), 0.8, 0.1)
    open_ = 1 - 0.8 * v["shut"]
    v["swell"] += (ear.rumble * full - v["swell"]) * (1 - np.exp(-beats / 0.3))

    # Our own count of beats, pulled onto the ones that are heard
    v["q"] += beats
    if ear.beat:
        v["q"] += (np.round(v["q"]) - v["q"]) * 0.5
    q = v["q"]

    # --- where the plank is ------------------------------------------------------------
    held = s.since < 4
    aloft = s.since < 48 or s.storm > 0.75 and s.drops > 0
    part = s.scene % 3 if s.drops else 2
    if s.drops and full > 0.5 and not aloft:  # later on it's lifts, dishes and tumbles in turn
        aloft = part != 2
    tumble = aloft and not held and (s.drops >= 2) == (part % 2 == 0)
    laugh, brightness, wet = 0.0, 1.0, 0.0
    if v["shut"] > 0.3:
        goal, quick = (-0.9, 0.3, 0.0, 0.0, 0.0), 0.5  # hands down, waiting
    elif held:
        goal, quick = (0.86, 1.6, 0.0, 0.0, 0.0), 0.10
    elif aloft:
        v["turn"] += way * beats * TAU / 16
        lean = min(1.0, (s.since - 4) / 4) * (0.34 + 0.10 * ear.thump)
        goal, quick = (0.50, 1.6, 0.0, lean * np.cos(v["turn"]), lean * np.sin(v["turn"])), 0.4
    else:
        size = 8 if full > 0.5 else 16
        go, k = q % size / size, int(q // size)
        if full > 0.5:  # flat out there's no time for a long run-up, and it hangs longer
            go = go * 1.9 if go < 0.2 else 0.38 + (go - 0.2) * 0.425 if go < 0.6 else 0.55 + (go - 0.6) * 1.125
        apex = APEX[k % 3] + 0.12 * full
        v["flip"] = 1.0
        if go < 0.38:  # the run-up, with a skip in it
            u = go / 0.38
            goal = (-0.88 + 0.12 * abs(np.sin(np.pi * q)), 0.32, -1.05 + 1.75 * u, 0.0, 0.0)
        elif go < 0.55:
            u = 1 - (1 - (go - 0.38) / 0.17) ** 2
            goal = (-0.88 + (apex + 0.88) * u, 0.32 + 1.3 * u, 0.7 * (1 - u), 0.10 * u, 0.0)
        elif go < 0.72:  # up there, just about
            u = (go - 0.55) / 0.17
            goal = (apex, 1.6, 0.0, (0.06 + 0.22 * u) * np.sin(q * 5.0), 0.12 * u * np.sin(q * 3.7))
        elif go < 0.82:
            u = ((go - 0.72) / 0.10) ** 2
            goal = (apex - (apex + 1.05) * u, 1.6, 0.0, 0.30 * u, 0.0)
        else:
            goal, laugh, wet = (-1.05, 1.6, 0.0, 0.0, 0.0), np.sin(q * TAU * 2), 1.0
            if v["wet"] < 0.2 and len(v["rings"]) < 9:
                v["rings"].append([0.0, 0.0, 0.62])
                v["spray"].append([0.0, 1.0])
            brightness = max(0.0, 1 - (go - 0.82) / 0.05)
        quick = 0.10
        if go < 0.03:
            v["len"], v["xc"], v["h"] = 0.32, -1.05, -0.88
    v["wet"] = wet
    if s.drop:
        v["h"], v["len"], v["xc"], v["warm"] = 0.86, 1.6, 0.0, 1.0
        v["ax"] = v["az"] = v["spin"] = v["prop"] = 0.0
        v["rings"].append([0.0, 0.0, 0.7])
    for name, to in zip(("h", "len", "xc", "ax", "az"), goal):
        ease(name, to, quick)
    ease("warm", 1.0 if held else 0.65 if aloft else 0.0, 0.3, 3.0)
    ease("prop", float(tumble), 0.4, 0.6)
    v["spin"] += way * beats * np.pi / 8 * (0.6 + 0.9 * ear.rumble) if tumble else 0.0
    warm, prop = v["warm"], v["prop"]

    # --- the lake -----------------------------------------------------------------------
    if ear.kick:
        v["flip"] = -v["flip"]
        if len(v["rings"]) < 9:
            v["rings"].append([0.0, 0.55 * v["flip"], 0.16 + 0.34 * full])
    if ear.snap and full > 0.2 and (not v["spray"] or v["spray"][-1][0] > 0.6):
        v["spray"] = v["spray"][-2:] + [[0.0, 0.45 + 0.45 * full]]
    side = v["side"]
    top = -0.80 + 0.05 * np.sin(2.2 * side + 0.5 * q) + 0.48 * v["swell"]
    crest = np.zeros(g.n, np.float32)
    for ring in v["rings"]:
        ring[0] += beats
        hump = np.clip(1 - np.abs(np.abs(side - ring[1]) - 0.75 * ring[0]) / 0.24, 0, 1) * np.exp(-ring[0] / 1.3)
        top = top + ring[2] * hump
        crest = np.maximum(crest, hump * min(1.0, 2 * ring[2]))
    v["rings"] = [r for r in v["rings"] if r[0] < 3.2]
    under = np.clip((top - y) * 20, 0, 1) * v["face"]
    lines = np.abs(np.sin(5.5 * side + 1.8 * np.sin(4 * y + 0.35 * q) + 0.25 * q))
    light = np.clip((lines - 0.80) * 9, 0, 1)
    skin = np.clip(1.4 - np.abs(top - y) / 0.05, 0, 1) * v["face"]
    k = f.knob["water"] * alive * open_
    paint = [(c["deep"], under * (0.34 + 0.22 * full * ear.rumble) * k), (c["lake"], under * light * (0.45 + 0.25 * full + 0.35 * ear.thump) * k * (1 - 0.7 * warm)),
             (c["gold"], under * light * 0.75 * warm * k), (c["reed"], (skin * 0.45 + under * crest * (0.25 + 0.55 * full)) * k * (1 - 0.6 * warm))]

    # Spray: every strip of every post throws its own drop, up and back down
    if v["spray"]:
        drops = np.zeros(g.n, np.float32)
        for one in v["spray"]:
            one[0] += beats
            a = one[0]
            there = -0.8 + one[1] * ((2.0 + 1.6 * g.lane) * a - 0.95 * a * a)
            drops = np.maximum(drops, np.clip(1.5 - np.abs(y - there) / 0.10, 0, 1) * (there > -0.8))
        v["spray"] = [d for d in v["spray"] if d[0] < 3.6]
        paint.append((c["reed"], drops * g.lane.clip(0.4, 1) * v["face"] * g.arm.clip(0.5, 1) * k))

    # --- the one who does the lifting -----------------------------------------------------
    arms = np.clip((v["h"] - y) * 12, 0, 1) * v["front"]
    reach = float(np.clip((v["h"] + 0.75) / 0.4, 0, 1))
    waiting = np.clip((-0.05 + 0.04 * laugh - y) * 14, 0, 1) * v["partner"]
    paint.append((c["lake"], (waiting * (1 - reach) * 0.55 + arms * v["upright"] * v["outer"] * reach * (0.40 + 0.35 * full * ear.thump) * (1 - warm)) * alive * open_))
    paint.append((c["peach"], arms * v["upright"] * v["outer"] * reach * warm * (1 - prop) * (0.22 + 0.45 * ear.thump * (s.since > 4)) * alive))

    # --- the plank, last ------------------------------------------------------------------
    away = y - v["h"] - v["ax"] * x - v["az"] * z
    thick = 0.125 + 0.03 * v["warm"] + 0.06 * full * (1 - v["warm"])
    plank = np.clip((thick - np.abs(away)) * 22, 0, 1) * np.clip((v["len"] - np.abs(x - v["xc"])) * 14, 0, 1)
    plank = plank * (v["front"] if v["len"] < 0.6 else np.where(v["front"], 1.0, 0.65))
    if prop > 0.01:
        a = v["spin"]
        flat = x * np.sin(a) + y * np.cos(a)
        blade = np.clip((0.21 - np.abs(flat)) * 16, 0, 1) * np.where(v["front"], 1.0, 0.65)
        plank = plank * (1 - prop) + blade * prop
    lift = f.knob["lift"] * alive * brightness * max(open_, 0.35)
    sung = 0.72 + 0.35 * h.level
    rgb += np.stack([w for _, w in paint], 1).astype(np.float32) @ np.array([w for w, _ in paint], np.float32)
    rgb *= (1 - 0.9 * plank * brightness)[:, None] * s.light
    tone = c["white"] + (c["peach"] - c["white"]) * warm
    rgb += tone * (plank * lift * sung * s.hero_light)[:, None]

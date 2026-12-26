"""An incense burner on a long chain, swung across the front of a dark church. A coal-red ball rides the front
of the frame, and the violet smoke it trails hangs where it passed, then drifts away from the crowd down
the length of the cube, so the back is always showing where the coal was a moment ago. Every phrase it swings
wider, stopping dead at the top of each swing. On the drop it goes right over the top in full circles.
A ring of smoke bursts from the floor and flies back through the cube, then the trail winds after it as a corkscrew.

Bass: the coal itself. It swells and opens from blood red to orange to white gold with the growl, and each note
gives the chain a heave. Kick: the chain clanks taut, a bar of ember light straight back through the cube.
Snare: the smoke is lit from inside. Later scenes reverse the swing, and the second drop has two burners going
opposite ways, crossing at the floor and at the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "RELIGIOUS", "artist": "Phace/iFeature", "bpm": 171.99, "seconds": 189}
SWATCHES = {"coal": "#ff1a00", "flame": "#ff7a00", "gold": "#ffe6a0", "smoke": "#6a14ff", "haze": "#c58cff"}
BINS, PAST = 128, 128   # places round the ring, and how many steps of smoke are remembered
STEP = 1 / 16           # beats between two steps


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    around = np.arctan2(x, -y) / TAU % 1.0       # 0 at the bottom, a quarter at the crowd's right
    back = np.clip((1.3 - z) / 2.6, 0, 1)        # 0 at the crowd, 1 at the back
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "around": around.astype(np.float32),
            "bin": (around * BINS).astype(int) % BINS, "grain": Place(cube).grain,
            "back": back.astype(np.float32), "ring": np.arange(BINS) / BINS,
            "past": np.zeros((PAST, BINS), np.float32), "now": 0, "due": 0.0,
            "angle": np.zeros(2), "phase": 0.0, "wide": 0.07, "speed": 0.0, "heave": 0.0, "count": 0, "rest": 0.0,
            "clank": 0.0, "clank_at": 0.0, "over": False}


def spot(turns):
    """Where a coal at this turn sits on the square front of the frame, in metres."""
    a, b = np.sin(TAU * turns), -np.cos(TAU * turns)
    k = 1.15 / max(abs(a), abs(b))
    return a * k, b * k


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear = q.ear
    beats = f.dt / q.span
    if f.discontinuity:
        s["past"][:] = 0
        s["count"], s["rest"], s["over"] = 0, 0.0, False
    if q.drop:
        s["count"], s["heave"] = 0, 1.0
        s["past"][:] = 0
        s["angle"][:] = 0.0  # it lands at the bottom, right in front of the crowd
    elif ear.beat:
        s["count"] += 1
    n = s["count"]
    full = q.since < 16 or q.drive > 0.55 and q.drops > 0
    if full != s["over"]:
        s["over"], s["rest"] = full, 0.0
        if not full:  # let it settle back into a swing from the floor
            s["phase"] = 0.0
    s["rest"] += beats
    two = full and q.drops >= 2 or full and (n // 32) % 4 == 3

    # --- the chain
    if h.note:
        s["heave"] = 1.0
    s["heave"] *= np.exp(-beats / 0.5)
    was = s["angle"].copy()
    if full:
        way = 1 if (n // 32) % 2 == 0 else -1
        pace = way * (0.19 + 0.16 * s["heave"])      # about a circle a bar
        s["speed"] += (pace - s["speed"]) * (1 - np.exp(-beats / 0.5))
        s["angle"][0] += s["speed"] * beats
        s["angle"][1] = -s["angle"][0]
    else:
        s["wide"] = 0.10 + 0.36 * min(1.0, np.floor(s["rest"] / 16) / 4)
        s["phase"] += beats / 8
        to = s["wide"] * np.sin(TAU * s["phase"])
        near = np.round(s["angle"][0])
        s["angle"][0] += (near + to - s["angle"][0]) * (1 - np.exp(-beats / 0.4))
        s["angle"][1] = s["angle"][0]
        s["speed"] = 0.0
    coals = s["angle"][:2 if two else 1]

    # --- smoke: what the front ring holds now, and everything it held before
    past = s["past"]
    s["due"] = min(s["due"] + beats, 0.5)
    steps = int(s["due"] / STEP)
    burst = 0.18 + q.since / 3.2 if q.since < 2 else 0.0  # the drop: a ring of smoke bursts from the floor
    if steps:
        s["due"] -= steps * STEP
        fade = np.exp(-STEP / (1.35 if full else 1.9))
        for j in range(steps):
            new = past[s["now"]] * fade
            for k in range(len(coals)):
                a = was[k] + (s["angle"][k] - was[k]) * (j + 1) / steps
                gap = np.abs((s["ring"] - a + 0.5) % 1 - 0.5)
                new = np.maximum(new, np.clip((0.060 - gap) / 0.012, 0, 1))
            if burst:
                new = np.maximum(new, 1.0 * (np.minimum(s["ring"], 1 - s["ring"]) < burst))
            s["now"] = (s["now"] + 1) % PAST
            past[s["now"]] = new
    drift = 3.4 if full else 5.0                     # beats for smoke to reach the back
    lag = (s["back"] * drift / STEP).astype(int)
    hung = past[(s["now"] - lag) % PAST, s["bin"]]
    hung = hung * (1 - 0.45 * s["back"]) * (0.72 + 0.28 * s["grain"])
    hung = np.where(hung > 0.26, hung, 0)            # smoke with a hard side
    rgb += (hung * (0.90 if full else 0.42))[:, None] * c["smoke"]
    rgb += (hung * ear.crack * (0.9 if full else 0.35))[:, None] * c["haze"]

    # --- the clank: the chain pulls taut, straight back through the cube
    if ear.kick:
        s["clank"], s["clank_at"] = 1.0, s["angle"][0] % 1
    s["clank"] *= np.exp(-beats / 0.55)
    if s["clank"] > 0.04:
        gap = np.abs((s["around"] - s["clank_at"] + 0.5) % 1 - 0.5)
        if two:
            gap = np.minimum(gap, np.abs((s["around"] + s["clank_at"] + 0.5) % 1 - 0.5))
        bar = np.clip((0.055 - gap) / 0.008, 0, 1) * s["clank"] * (0.9 if full else 0.4)
        rgb *= (1 - 0.6 * bar)[:, None]
        rgb += bar[:, None] * c["flame"]
    rgb *= q.light

    # --- the coal
    growl = h.level * (0.4 + 0.6 * h.shine)
    heat = float(np.clip(h.pitch, 0, 1)) * growl
    size = 0.34 + 0.08 * full + (0.20 if full else 0.08) * growl + 0.10 * s["heave"] * full
    for turn in coals:
        a, b = spot(turn)
        d = np.sqrt((s["x"] - a) ** 2 + (s["y"] - b) ** 2 + (0.8 * (s["z"] - 1.15)) ** 2)
        body = np.clip((size - d) / 0.04, 0, 1)
        core = np.clip(1.3 - d / (size * (0.45 + 0.5 * heat)), 0, 1)
        shell = np.clip((size + 0.13 - d) / 0.04, 0, 1)
        rgb *= (1 - shell * q.hero_light)[:, None]    # a dark ring keeps it clear of the smoke
        power = (0.65 + 0.35 * growl) * q.hero_light
        rgb += (body * (1 - 0.7 * core) * power)[:, None] * c["coal"]
        rgb += (body * core * power)[:, None] * (c["flame"] * (1 - heat) + c["gold"] * heat)

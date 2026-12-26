"""A kolam, the rice-flour drawing made on a doorstep before dawn. Fat white dots are pinched out one a beat, two to an
edge on the front of the cube only, and one pink line walks round between them. Feet scuff it. At the end of every eight
bars, and whenever the bass starts to swell, the drawing holds its breath: a few faint dots and nothing else.

When the bass lands, one swipe of water crosses the doorstep, a clean black step with a blue lip, and behind it the dots
are set down again in marigold, enormous, two to an edge on black, hopping on every beat. The second time a vermilion
curtain falls from the top. It listens for the weight of the bass, so it needs nothing from the deck."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01-11 (2 - 16 - 44kHz) Begin Again", "artist": "", "bpm": 124.0, "seconds": 452}
SWATCHES = {"rice": "#fff4e0", "pink": "#ff3c86", "marigold": "#ff9a00", "vermilion": "#ff2410", "water": "#38c8ff"}


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis]
    front = z > 0.93
    # Once round the front, a side for each whole number: up the left, along the top, down, and back
    lap = np.where(np.abs(x) >= np.abs(y), np.where(x < 0, (y + 1.35) / 2.7, 2 + (1.35 - y) / 2.7),
                   np.where(y > 0, 1 + (x + 1.35) / 2.7, 3 + (1.35 - x) / 2.7)) % 4
    slot = np.clip(np.floor(lap * 2), 0, 7).astype(int)
    feet = [(-0.7, -1.2), (0.0, -1.2), (0.7, -1.2), (1.2, -0.6), (1.2, 0.5), (0.5, 1.2), (-0.5, 1.2), (-1.2, 0.5), (-1.2, -0.6)]
    near = np.stack([np.hypot(x - a, y - b) for a, b in feet]).astype(np.float32)
    rail = np.abs(y) > 0.93
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False), "x": x, "y": y, "along": along, "front": front,
            "lap": lap.astype(np.float32), "slot": slot, "off": (np.abs(lap * 2 - slot - 0.5) * 1.35).astype(np.float32),
            "near": near, "grain": cube.rng.random(cube.n).astype(np.float32),
            # the big dots: all of the front, and an echo running back along the sides
            "see": np.where(front, 1.0, np.where((z > -0.93) & rail, 0.55, 0.0)).astype(np.float32),
            "odd": (axis == 1).astype(np.float32), "deep": 0.0, "slow": 0.0, "ref": 0.36, "full": 0.0, "count": 0.0,
            "line": 0.0, "swipe": 99.0, "swipes": 0, "up": False, "rest": 99.0, "scuff": np.zeros(cube.n, np.float32),
            "foot": 0, "hop": 0, "hopping": 1.0, "clock": 0.0, "pop": 0.0, "breath": 0.0, "roll": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        q["scuff"][:] = 0
        q.update(deep=0.0, slow=0.0, up=False, rest=99.0, swipe=99.0, count=0.0, line=0.0, full=0.0, clock=0.0, breath=0.0)
    # --- how much bass there is, which is what tells this song's two halves apart
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        deep = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
    else:
        deep = 0.4 * f.audio.bass
    q["deep"] += (deep - q["deep"]) * (1 - np.exp(-dt / (0.12 if deep > q["deep"] else 0.7)))
    q["slow"] += (q["deep"] - q["slow"]) * (1 - np.exp(-beats / 12))
    q["ref"] = max(0.36, q["ref"] * np.exp(-dt / 200), q["deep"] * 0.9)
    weight = q["deep"] / q["ref"]
    q["rest"] += beats
    q["swipe"] += beats
    q["clock"] += beats if f.energy > 0.05 else 0.0
    if not q["up"] and weight > 0.68:
        q["up"] = True
        if q["rest"] > 6:
            q["swipe"], q["clock"] = 0.0, 0.0
            q["swipes"] += 1
            q["scuff"][:] = 0
    elif q["up"] and weight < 0.42:
        q["up"], q["rest"] = False, 0.0
        q["count"], q["clock"] = 3.0, 0.0
    q["full"] += (q["up"] - q["full"]) * (1 - np.exp(-dt / (0.05 if q["up"] else 1.2)))
    full = q["full"] if q["swipe"] > 0.2 else 0.0
    alive = min(1.0, 5 * f.energy)
    if ear.beat:
        q["count"] = min(60.0, q["count"] + 1)
        q["hop"] += 1
        q["hopping"], q["pop"] = 0.0, 1.0
    q["hopping"] = min(1.0, q["hopping"] + beats / 0.35)
    q["pop"] *= np.exp(-beats / 0.35)
    scene = int(q["clock"] // 32) if q["up"] else 0
    second = q["swipes"] % 2 == 0 and q["swipes"] > 0
    # hold the breath: the last bar of every eight, and while the bass is swelling
    swelling = weight > 0.26 and q["deep"] > 1.5 * q["slow"] and q["clock"] > 16
    hush = not q["up"] and (q["clock"] % 32 > 27.5 or swelling)
    q["breath"] += (hush - q["breath"]) * (1 - np.exp(-beats / (0.35 if hush else 0.8)))
    drawn = 1 - q["breath"]
    # the longer the drawing lies there the more it is worn away, so the water comes to a faint one
    worn = 1 - 0.45 * float(np.clip((q["clock"] - 96) / 96, 0, 1)) if not q["up"] else 1.0
    lap, front = q["lap"], q["front"]

    small = (1 - full) * alive * worn
    if small > 0.02:
        # --- feet: a powder print on each snare
        if ear.snap and drawn > 0.5:
            q["foot"] = (q["foot"] * 1 + 2) % 9
            q["scuff"] = np.maximum(q["scuff"], np.clip(1.6 - q["near"][q["foot"]] / 0.17, 0, 1) * (q["grain"] > 0.4) * front)
        q["scuff"] *= np.exp(-beats / 0.9)
        # --- the line: one unbroken stroke, walking a side every two bars
        q["line"] += beats / 6
        behind = (q["line"] - lap) % 4
        stroke = (behind < 1.5) * front * np.clip(1.7 - behind, 0.35, 1)
        rgb += (stroke * (0.85 * small * drawn))[:, None] * c["pink"]
        tip = (behind < 0.09) * front
        rgb += (tip * small * drawn)[:, None] * c["marigold"]
        rgb += (q["scuff"] * 0.6 * small * drawn)[:, None] * c["pink"]
        # --- the dots, one more on every beat, with black round them. Holding its breath leaves four
        age = q["count"] - q["slot"]
        size = np.where(age > 0, 0.19 + 0.04 * q["pop"] + 0.08 * (age <= 1) * q["pop"], 0) * front
        few = q["slot"] % 2 == 1
        rgb *= (np.abs(q["off"]) > size + 0.09)[:, None]
        dot = np.clip((size - q["off"]) / 0.02, 0, 1) * np.where(few, 0.2 + 0.5 * drawn, 0.7 * drawn)
        rgb += (dot * small)[:, None] * c["rice"]
    if full > 0.02:
        # --- two enormous dots an edge, orange on black, hopping to the empty places on every beat
        kind = scene % 4
        one, two = (c["vermilion"], c["marigold"]) if second else (c["marigold"], c["vermilion"])
        ease = q["hopping"] * q["hopping"] * (3 - 2 * q["hopping"])
        step = q["hop"] - 1 + ease
        q["roll"] += beats * 0.25
        if kind == 0:  # all together
            shift = 0.5 * step + 0.5 * q["odd"]
        elif kind == 1:  # sides against each other
            shift = 0.5 * step * np.where(q["odd"] > 0, 1, -1)
        elif kind == 2:  # rolling round the front without a stop, and a hop on top
            shift = q["roll"] + 0.25 * q["pop"]
        else:  # bouncing back and forth
            shift = 0.5 * (ease if q["hop"] % 2 else 1 - ease) + 0.5 * q["odd"]
        phase = np.where(front, lap * 2, q["along"] / 1.35 + 1) - shift
        which = np.floor(phase)
        off = np.abs(phase - which - 0.5) * 1.35
        r = 0.34 + 0.13 * q["pop"] + 0.04 * h.level
        big = np.clip((r - off) / 0.025, 0, 1) * full * q["see"]
        rgb += big[:, None] * np.where((which % 2 == 0)[:, None], one, two if kind % 2 else one)
        heart = np.clip((0.13 - off) / 0.02, 0, 1) * full * front * (0.35 + 0.65 * q["pop"])
        rgb += (0.8 * heart)[:, None] * c["rice"]
    # --- water: a clean black step with a bright lip. Ahead of it the old drawing, behind it the new.
    slow = 2.0 if second else 1.5
    if q["swipe"] < slow + 0.8:
        place = -q["y"] if second else q["x"]
        d = place - (-1.45 + 2.9 * q["swipe"] / slow)
        rgb *= np.where(d > 0, 0.15, np.where(d > -0.6, 0.0, 1.0))[:, None]
        lip = np.clip(1.5 - np.abs(d) / (0.30 if second else 0.2), 0, 1)
        rgb += lip[:, None] * (c["vermilion"] if second else c["water"] * 0.85 + 0.15)
    np.clip(rgb, 0, 1, out=rgb)

"""Pulling the cord on a generator in a blacked-out shed. An orange cord is yanked up a front post and snaps
back down. Each pull gets a cough of grey smoke along the floor, a weak amber blink in the far corner, and a
heavy wheel in the front face that lurches part of a turn and gives up. Pull, cough, nothing. Pull, nearly.
At the drop it catches: hot white spokes whirl round the front, the whole thing judders on its rubber feet,
and work lamps slam on corner by corner, surging whenever the bass leans on them. Every eight bars it changes
gear: three spokes, two wheels fighting each other, one great blade. Cut the engine and the wheel coasts, red.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Generator", "artist": "Dimension", "bpm": 174.02, "seconds": 306}
SWATCHES = {"cord": "#ff5a00", "spoke": "#fff6e6", "hot": "#ff9a2e", "lamp": "#ffc35a", "ember": "#d41800",
            "smoke": "#6d7a8c"}
LAMPS = (3, 7, 5, 1)  # front corners, clockwise from the top left


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    lamp = [np.clip((0.25 - at.gaps[:, c]) * 14, 0, 1).astype(np.float32) for c in LAMPS]
    far = [np.clip((0.17 - at.gaps[:, c]) * 14, 0, 1).astype(np.float32) for c in (2, 6)]
    return {"hero": Hero("lead", 320, 850), "score": Score(), "x": x, "y": y, "z": z,
            "dial": (np.arctan2(x, y) / TAU % 1.0).astype(np.float32),  # clockwise from the top, seen from the front
            "front": (z > 0.7).astype(np.float32), "rest": np.where(z > 0.7, 1.0, 0.0).astype(np.float32),
            "back": (z < -0.7).astype(np.float32), "post": [(at.post | at.corner) & (z > 0.6) & (x * d > 0.6) for d in (-1, 1)],
            "puffs": 0.5 + 0.5 * np.sin(6 * x + 2.0 * z) * np.sin(4 * x - 5 * z + 3 * y), "lamp": lamp, "far": far,
            "pull": 9.0, "side": 0, "pulls": 0, "turn": 0.0, "lurch": 0.0, "run": 0.0, "heat": 0.0, "count": 0,
            "on": np.zeros(4), "jolt": 0.0, "note": 0.0}


def spokes(dial, turn, many, wide):
    """Wedges with hard sides: how lit, and how close to the middle of the wedge."""
    off = np.abs(((dial - turn) * many + 0.5) % 1.0 - 0.5) / many
    return np.clip((wide - off) * 70, 0, 1), np.clip((0.4 * wide - off) * 70, 0, 1)


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y = s.ear, q["x"], q["y"]
    beats = dt / s.span
    if f.discontinuity:
        q["on"][:] = 0
        q.update(pull=9.0, pulls=0, lurch=0.0, run=0.0, heat=0.0, count=0, jolt=0.0, note=0.0)
    alive = min(1.0, 3 * f.energy)
    # It's running in the chorus, and keeps running after one as long as the beat is heavy
    running = s.storm > 0.5 or s.drops > 0 and s.drive > 0.6 and s.togo > 8
    q["run"] += (running - q["run"]) * (1 - np.exp(-dt / (0.04 if running else 1.2)))
    run = q["run"]
    q["heat"] += ((1.0 if running else 0.0) - q["heat"]) * (1 - np.exp(-beats / (2 if running else 20)))
    if s.drop:
        q["count"], q["jolt"] = 0, 1.0
        q["on"][:] = 0

    # --- pull, cough, nothing
    q["pull"] += beats
    busy = s.drive > 0.5
    if ear.beat:
        q["count"] += 1
        if not running and q["count"] % (2 if busy else 8) == 0 and alive > 0.2:
            q["pull"], q["pulls"] = 0.0, q["pulls"] + 1
            q["side"] = q["pulls"] % 2 if busy else 0
            q["lurch"] = 1.0
    t = q["pull"]
    q["lurch"] *= np.exp(-beats / 0.7)
    if ear.snap or ear.kick:
        q["jolt"] = max(q["jolt"], 1.0 if ear.snap else 0.6)
    q["jolt"] *= np.exp(-beats / 0.3)
    q["note"] = 1.0 if h.note else q["note"] * np.exp(-beats / 0.6)

    # --- the wheel
    part = (s.scene + max(0, s.drops - 1)) % 3
    speed = (0.25, 0.20, 0.42)[part]
    q["turn"] = (q["turn"] + beats * (run * speed + (1 - run) * (0.32 * q["lurch"] + 0.02 * q["heat"] + 0.04 * busy))) % 6.0
    turn = q["turn"] + 0.02 * q["jolt"] * np.sin(f.t * 60)  # it judders on its feet
    nearly = (1 - run) * alive * ((0.55 + 0.45 * max(q["lurch"], ear.thump)) if busy else 0.12 + 0.35 * q["lurch"])
    if part == 1 and run > 0.5:
        lit, core = spokes(q["dial"], turn, 2, 0.060)
        other, inner = spokes(q["dial"], -turn + 0.25, 2, 0.060)
        lit, core = np.maximum(lit, other), np.maximum(core, inner)
    elif part == 2 and run > 0.5:
        lit, core = spokes(q["dial"], turn, 1, 0.155)
    else:
        lit, core = spokes(q["dial"], turn, 3, 0.062 + 0.018 * (1 - run) * busy)
    # Seen in the front face, and thinner on the back one behind it
    wheel = lit * (q["front"] + 0.45 * q["back"] * max(run, 0.9 * busy))
    core = core * q["front"]
    cold = c["ember"] * (1 - q["heat"]) * 0.9 + c["hot"] * q["heat"]
    rgb += cold * (wheel * nearly)[:, None]
    rgb += c["hot"] * (core * nearly * q["lurch"] * busy * 0.8)[:, None]
    power = run * alive * (0.72 + 0.28 * max(ear.thump, q["note"]))
    rgb += c["hot"] * (wheel * power)[:, None]
    rgb += c["spoke"] * (np.maximum(core, wheel * (0.25 + 0.5 * q["note"])) * power * 0.9)[:, None]

    # --- smoke: coughed out along the floor from the foot of the post, or pumped by the snare
    age = t if run < 0.5 else (1 - q["jolt"]) * 1.4
    start = -1.0 if q["side"] == 0 else 1.0
    if age < 5:
        reach = 0.35 + 1.7 * (1 - np.exp(-age / 0.9))
        cloud = np.clip((reach - np.abs(x - start)) * 5, 0, 1) if run < 0.5 else 1.0
        low = np.clip((-0.80 + 0.14 * min(age, 3.0) - y) * 7, 0, 1)
        rgb += c["smoke"] * (cloud * low * np.clip(1.6 * q["puffs"] - 0.2, 0, 1) * np.exp(-age / 1.5) * alive
                             * (1.2 - 0.6 * run) * (q["z"] > -0.6))[:, None]

    # --- one weak blink in a far corner, and the front lamps nearly catching as the pulls go on
    if run < 0.5:
        blink = np.exp(-abs(t - 0.9) / 0.22) * alive
        rgb += c["lamp"] * (q["far"][1 - q["side"]] * blink * 0.7)[:, None]
        if busy:
            rgb += c["lamp"] * (q["lamp"][(q["pulls"] * 3) % 4] * blink * 0.8)[:, None]

    # --- the work lamps: slam, slam, slam, slam. The bass drags them down and shoves them up
    if ear.beat and running:
        q["on"][min(3, q["count"] - 1) if q["count"] <= 4 else (q["count"] % 4)] = 1.0
    floor = 0.42 if running else 0.0
    q["on"] = np.where(q["on"] > floor, floor + (q["on"] - floor) * np.exp(-beats / 0.9), q["on"] * np.exp(-beats / 3))
    surge = 0.35 + 0.85 * ear.rumble
    for k in range(4):
        if q["on"][k] > 0.02:
            rgb += c["lamp"] * (q["lamp"][k] * q["on"][k] * surge * alive * run)[:, None]

    # Running out of puff before it catches
    if s.togo < 5 and s.storm < 0.5:
        rgb *= 0.12 + 0.88 * (s.togo / 5) ** 1.2
    rgb *= s.light

    # --- the cord, on top of everything: yanked up in half a beat, snapped back in a quarter
    if t < 1.3 and run < 0.5:
        top = -1.0 + 2.05 * (min(1.0, t / 0.5) ** 0.6 if t < 0.62 else max(0.0, 1 - (t - 0.62) / 0.3))
        both = busy and q["pulls"] >= 16  # after a while somebody grabs the other cord too
        post = q["post"][0] | q["post"][1] if both else q["post"][q["side"]]
        cord = post * np.clip((top - y) * 20, 0, 1)
        grip = post * np.clip(1.6 - np.abs(y - top) * 11, 0, 1) * (t < 0.95)
        amount = alive * s.hero_light
        rgb *= 1 - 0.8 * np.clip(cord * amount, 0, 1)[:, None]
        rgb += c["cord"] * (cord * amount)[:, None]
        rgb += c["spoke"] * (grip * amount)[:, None]

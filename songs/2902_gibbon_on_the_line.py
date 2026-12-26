"""A gibbon on the high-voltage lines. Bare copper wires hum along the frame from side to side and the posts
are their pylons. A long-armed black shape swings along them hand over hand, half-time, the whole width of
the cube, blotting out the light, with a blue-white flash wherever a fist closes. Kicks send current up
the pylons, snares arc across the wire. When the music thins he hangs by one arm and rocks. On the drop he
grabs two wires: his ribs show in electric lemon, he swings twice as fast, and the lines whip after him.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "1387 - Primate - POWER", "artist": "", "bpm": 174.0, "seconds": 188}
SWATCHES = {"copper": "#ff5a14", "ember": "#d82a06", "fist": "#b4e0ff", "lemon": "#f0ff20"}
HOLDS = np.array([-1.2, 0.0, 1.2])


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    wire = np.abs(x) < 0.97
    pylon = ~wire & (np.abs(z) > 0.9) & (np.abs(y) < 0.97)
    line = np.sign(y) * (np.abs(y) - 1.16) / 0.19  # across a wire's own thickness
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "wire": ((np.abs(y) > 0.96) & (np.abs(z) > 0.9)).astype(np.float32), "pylon": pylon.astype(np.float32),
            "line": np.clip(line, -1.2, 1.2).astype(np.float32),
            "front": (0.6 + 0.4 * np.clip(z + 0.5, 0, 1)).astype(np.float32),
            "hold": 0, "way": 1, "swing": 0.0, "flash": 0.0, "fist": -1.2, "arc": 0.0, "arc_x": 1.2,
            "current": 0.0, "beats": 0.0, "body": -1.2}


def render(f, rgb):
    m, c = f.state, f.colour
    h, x, y, z = m["hero"], m["x"], m["y"], m["z"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    build = float(np.clip(s.togo / 8, 0, 1))
    fresh = float(np.exp(-s.since / 14))
    shocked = float(np.clip(s.storm * (s.drops > 0), 0, 1))
    m["beats"] += step

    # Hand over hand: each swing takes two beats, or one with the current through him
    busy = s.drive > 0.4
    if busy:
        m["swing"] += step / (1.0 if shocked > 0.6 else 2.0)
    m["flash"] *= np.exp(-step / 0.45)
    if m["swing"] >= 1:
        m["swing"] %= 1.0
        m["hold"] += m["way"]
        if m["hold"] in (0, 2):
            m["way"] = -m["way"]
        m["hold"] = int(np.clip(m["hold"], 0, 2))
        m["fist"], m["flash"] = float(HOLDS[m["hold"]]), 1.0
    here = HOLDS[m["hold"]]
    there = HOLDS[int(np.clip(m["hold"] + m["way"], 0, 2))]
    if busy:
        ease = 0.5 - 0.5 * np.cos(np.pi * m["swing"])
        goal = here + (there - here) * ease
    else:  # hanging by one arm
        goal = here * 0.6 + 0.35 * np.sin(TAU * m["beats"] / 8)
    m["body"] += (goal - m["body"]) * (1 - np.exp(-step / 0.12))
    bx = float(m["body"])
    low = 0.95 - 0.5 * np.sin(np.pi * m["swing"])

    # The lines glow where his weight is, so the light swings with him
    load = 0.1 + 0.9 * np.exp(-np.square((x - bx) / 1.2))

    # Copper: thick with the hum of the bass, whipping behind him
    whip = (0.25 * h.level + 0.55 * shocked) * np.sin(TAU * (0.7 * (x - bx) - m["beats"]))
    thick = 0.3 + 0.35 * s.drive + 0.3 * h.level + 0.2 * fresh
    wire = np.clip((thick - np.abs(m["line"] - whip)) / 0.12, 0, 1) * m["wire"]
    side = 1.0 - 0.45 * (y < 0) * (1 - s.drive)
    rgb += (wire * load * side * m["front"] * (0.3 + 0.25 * s.drive + 0.45 * h.level) * (0.35 + 0.65 * build))[:, None] * c["copper"]
    # and each kick sends a hot pulse out along both wires from where he hangs
    pulse = np.clip((0.3 - np.abs(np.abs(x - bx) - 2.2 * m["current"])) / 0.05, 0, 1) * m["wire"] * s.drive
    rgb += (pulse * m["front"] * (0.35 + 0.65 * build) * np.exp(-0.5 * m["current"]))[:, None] * c["lemon"] * (0.45 + 0.4 * shocked)

    # Pylons: rungs of ember, and current shot up them by the kick
    m["current"] = 0.0 if ear.kick else m["current"] + step * 2.2
    rungs = ((y * 2.2) % 1 < 0.42 + 0.08 * s.drive) * m["pylon"] * m["front"]
    rgb += (rungs * (0.25 + 0.75 * load) * (0.35 + 0.35 * s.drive + 0.4 * h.level * s.drive) * (0.35 + 0.65 * build))[:, None] * c["ember"]
    head = -1.35 + 2.7 * m["current"]
    bolt = np.clip(1 - (head - y) / 1.1, 0, 1) * (y < head) * (np.abs(x) > 0.97) * s.drive
    rgb += (bolt * m["front"] * (0.35 + 0.65 * build) * 0.8)[:, None] * (c["copper"] + (c["lemon"] - c["copper"]) * shocked)

    # The gibbon: a hard black shape across everything, with a long arm to his fist
    arm = np.clip((x - bx) / (m["fist"] - bx + 1e-3), 0, 1) if abs(m["fist"] - bx) > 0.05 else 0.0
    ax, ay = bx + (m["fist"] - bx) * arm, low + (1.2 - low) * arm
    torso = np.hypot(x - bx, 0.6 * (y - low)) - 0.46
    limb = np.hypot(x - ax, y - ay) - 0.13
    ape = np.clip(0.5 - np.minimum(torso, limb) / 0.05, 0, 1)
    rgb *= (1 - ape)[:, None]
    edge = np.clip(1.3 - np.abs(torso) / 0.07, 0, 1) * (z > 0)
    rgb += (edge * 0.35 * (1 - shocked))[:, None] * c["fist"]

    # With the current through him his bones show, right down to the ground
    if shocked > 0.02:
        chest = np.clip((0.5 + 0.12 * ear.thump - np.abs(x - bx)) / 0.03, 0, 1)
        ribs = ((x - bx) * 5.5 + 0.5) % 1 < 0.55
        tall = (y * 4 + 2 * m["beats"]) % 1 < 0.55
        bones = chest * np.where(np.abs(x) < 0.97, ribs, tall)
        rgb += (bones * shocked * (0.7 + 0.3 * h.level))[:, None] * c["lemon"]
    rgb *= s.light

    # Snare: an arc jumps to the wire on the other side. Fist: a flash where it closes
    if ear.snap and s.drive > 0.4:
        m["arc"], m["arc_x"] = 1.0, 1.2 if bx < 0 else -1.2
    m["arc"] *= np.exp(-step / 0.35)
    jag = 0.1 * np.sign(np.sin(9 * y + 5 * z + m["arc_x"]))
    spark = np.clip((0.2 - np.abs(x - m["arc_x"] - jag)) / 0.04, 0, 1) * (z > 0.9) * m["arc"] * 0.75
    grip = np.sqrt(np.square(x - m["fist"]) + np.square(y - 1.2) + 0.3 * np.square(z - 1.2))
    fist = np.clip((0.2 + 0.3 * m["flash"] - grip) / 0.05, 0, 1) * (0.35 + 0.65 * m["flash"])
    if shocked > 0.3:  # both hands, both wires
        other = np.sqrt(np.square(x - m["fist"]) + np.square(y + 1.2) + 0.3 * np.square(z - 1.2))
        fist = np.maximum(fist, np.clip((0.2 + 0.3 * m["flash"] - other) / 0.05, 0, 1) * (0.35 + 0.65 * m["flash"]))
    rgb += (np.maximum(spark, fist) * s.hero_light)[:, None] * c["fist"]
    np.minimum(rgb, 1, out=rgb)

"""Herringbone cloth, stared at until it moves. Broad cream and coral chevrons are nested on the front
like a ladder of Vs, and every kick pulls the cloth on by a thread while the ink-blue side walls slip
the other way. Her voice bends the stripes and warms them. In a breakdown one lonely V hangs there and
breathes. The drop folds the Vs over into diamonds that burst open from the middle of the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hypnotized", "artist": "Sebastien Leger Feat. Gia Mellish", "bpm": 126.55, "seconds": 235}
SWATCHES = {"cream": "#ffe9c4", "coral": "#ff3b1f", "ink": "#1226ff", "plum": "#8a0f5c"}
TAU = 2 * np.pi


def setup(cube):
    p = Place(cube)
    front = p.z > 0.7
    back = (p.z < -0.7) & ~front
    side = ~front & ~back
    return {
        "hero": Hero("voice", 320, 1100), "score": Score(), "front": front, "side": side, "back": back,
        "ax": np.abs(p.x).astype(np.float32), "ay": np.abs(p.y).astype(np.float32), "az": np.abs(p.z).astype(np.float32),
        "x": p.x.astype(np.float32), "y": p.y.astype(np.float32),
        "goal": 0.0, "pull": 0.0, "side_goal": 0.0, "side_pull": 0.0, "fold": 0.0, "zig": 0.0, "turn": 0.0,
        "voice": 0.0, "wide": 0.3, "body": 0.0, "burst": 0.0, "still": 0.0, "clock": 0.0,
    }


def stripes(phase, half, sharp=16.0):
    """Hard-sided stripes, one to each whole number of the phase."""
    off = np.abs(phase - np.rint(phase))
    return np.clip((half - off) * sharp + 0.5, 0, 1)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / (up if to > m[name] else down or up)))

    m["clock"] = (m["clock"] + way * beats) % 64
    ease("voice", h.level if h.on else 0.0, 0.15, 0.7)
    ease("body", s.drive, 0.5, 1.0)
    playing = m["body"]
    if s.drop:
        m["burst"] = 1.0
    m["burst"] *= np.exp(-beats / 6)

    # Which way the cloth is folded now. The two drops open the diamonds, then the weave wanders on.
    scene = s.scene + (2 if s.drops > 1 else 0)
    fold, zig, down = [(1, 0, -1), (0, 0, 1), (0, 1, 1), (1, 0, 1), (0, 0, -1), (1, 1, -1)][scene % 6]
    if s.since < 24:
        fold, zig, down = 1, 0, -1
    if s.drops == 0 or playing < 0.4 and s.since > 24:
        fold, zig, down = 0, 0, 1
    ease("fold", fold, 0.5 if s.since < 2 else 1.5)
    ease("zig", zig, 1.5)

    # A kick pulls it on by a quarter of a stripe, twice that just after a drop. A snare slips the walls.
    if ear.beat and playing > 0.3 and not f.freeze:
        m["goal"] += way * down * (0.5 if s.since < 32 else 0.25)
        m["side_goal"] += way * 0.25
    if ear.snap and playing > 0.3 and not f.freeze:
        m["side_goal"] += way * 0.25
    m["goal"] += way * beats * 0.05 * (1 - playing)
    if abs(m["goal"]) > 64:
        m["goal"] -= 64 * np.sign(m["goal"]); m["pull"] -= 64 * np.sign(m["pull"])
    if m["side_goal"] > 64 or m["side_goal"] < -64:
        k = 64 * np.sign(m["side_goal"]); m["side_goal"] -= k; m["side_pull"] -= k
    quick = 1 - np.exp(-beats / 0.16)
    m["pull"] += (m["goal"] - m["pull"]) * quick
    m["side_pull"] += (m["side_goal"] - m["side_pull"]) * quick

    ax, ay, az, y = m["ax"], m["ay"], m["az"], m["y"]
    # One V across the face, or a W when the cloth is folded twice
    across = ax * (1 - m["zig"]) + np.abs(ax - 0.5) * 2 * m["zig"]
    bend = 0.30 * m["voice"] * np.sin(TAU * (0.7 * m["x"] - m["clock"] / 4))
    shape = across + (1 - m["fold"]) * -y + m["fold"] * ay
    deep = (1.0 if s.drops > 1 else 0.0) * m["fold"]
    phase = 2.0 * shape + bend + m["pull"]

    front, side, back = m["front"], m["side"], m["back"]
    thump = ear.thump * playing
    near = np.clip(1 - s.togo / 8, 0, 1) if s.togo < 90 else 0.0
    half = (0.14 + 0.02 * playing + 0.03 * thump + 0.09 * m["burst"]) * (1 - 0.5 * near)

    # The front: cream stripes, each with a coral one woven close behind it
    cream = stripes(phase, half)
    coral = stripes(phase + 0.30, 0.055 * (0.6 + 0.4 * playing) * (1 - 0.6 * near))
    # When the drums go, only every other V is left, breathing
    third = np.rint(phase) % 2
    lonely = np.where(third == 0, 1.0, 0.0)
    keep = playing + (1 - playing) * lonely
    glow = 0.50 + 0.35 * thump + 0.40 * m["burst"]
    breathe = 0.75 + 0.25 * np.sin(TAU * m["clock"] / 8)
    level = playing * glow + (1 - playing) * breathe
    warm = np.clip(m["voice"] * 0.8 * (1 - m["burst"]), 0, 1) * (0.5 + 0.5 * np.sin(TAU * (0.25 * shape - m["clock"] / 2)))
    pale = c["cream"][None] * (1 - warm[:, None]) + c["coral"][None] * warm[:, None]
    rgb += (front * cream * keep * level)[:, None] * pale
    rgb += (front * coral * keep * (0.25 + 0.65 * playing))[:, None] * c["coral"]

    # The walls: ink blue Vs lying the other way, and a plum back. After the second drop they join the diamonds.
    walls = 2.0 * (az * (1 - deep) + (ax + az) * 0.5 * deep + (1 - deep) * y + deep * ay) + m["side_pull"]
    grown = np.clip(s.opened / 24, 0, 1) if s.drops == 0 else 1.0
    wall = stripes(walls, (0.12 + 0.05 * playing + 0.10 * m["burst"]) * (1 - 0.7 * near))
    rgb += (side * wall * playing * grown * (0.70 + 0.30 * ear.crack))[:, None] * c["ink"]
    rear = stripes(2.0 * (across + y) - m["pull"], 0.17)
    rgb += (back * rear * playing * grown * (0.45 + 0.5 * thump))[:, None] * c["plum"]
    rgb *= s.light * min(1.0, 4 * f.energy)

"""A music-box dancer with a double. She is a flat cobalt figure turning in the middle of the front face: her
light on the top and bottom edges opens from a sliver to the full width and closes again as she turns. The
double, paler, turns on the posts, opening from the middle up and down. In step they draw the whole square.

She turns by clockwork, one click a note. The double starts a click early, then turns against her, so one
closes as the other opens. At the drop the mirror breaks: they swap colours and the frame is cut into hard
splinters, each showing a different moment of the turn. The bass throws the turn, every kick opens the figure
wide, every snare cracks the glass afresh in mirror white with red in the cut. After the second drop
only the copy is left, pale, with a gap where the dancer was.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Perfect Blue", "artist": "Feed Me", "bpm": 128.0, "seconds": 299}
SWATCHES = {"cobalt": "#0a2cff", "pale": "#6fb4ff", "mirror": "#eaf6ff", "cut": "#ff0f2e"}
CUTS = 6    # ways the mirror can break, one after another


def setup(cube):
    g, rng = Place(cube), cube.rng
    # Splinters: each light belongs to its nearest of a few points, stretched so the pieces are long and thin
    shard = np.empty((CUTS, cube.n), np.int64)
    for k in range(CUTS):
        way = rng.normal(size=(3, 3)) + np.eye(3)
        spots = rng.uniform(-1.3, 1.3, (16, 3)) @ way
        shard[k] = np.linalg.norm((cube.xyz @ way)[:, None] - spots[None], axis=2).argmin(axis=1)
    post = np.abs(g.x) > 0.74
    side = np.abs(g.z) < 0.74       # the edges running away from the crowd
    upright = post & ~side
    return {
        "hero": Hero("lead", 320, 900), "bass": Hero("bass", 45, 260), "score": Score(), "at": g,
        "shard": shard, "late": rng.uniform(-1, 1, (CUTS, 16)).astype(np.float32),
        "red": rng.random((CUTS, 16)) < 0.14, "shade": np.where(g.z > 0.74, 0.36, 0.08).astype(np.float32),
        "front": (g.z > 0.74).astype(np.float32), "upright": upright, "side": side,
        # How far out from the middle of its edge each light is, 0 to 1
        "out": np.where(upright, np.abs(g.y), np.where(side, np.abs(g.z), np.abs(g.x))).astype(np.float32),
        "hand": np.where(upright, g.y > 0, np.where(side, g.z > 0, g.x > 0)),
        "her": 0.0, "her_to": 0.0, "copy": 0.12, "copy_to": 0.12, "clicks": 0, "cut": 0, "crack": 0.0,
        "open": 0.0, "wait": 0.0, "shift": 0.0,
    }


def figure(out, hand, turn, shade):
    """A flat figure seen from the front, turned by this many whole turns: (body, leading edge)."""
    wide = np.abs(np.cos(2 * np.pi * turn))
    facing = np.sin(2 * np.pi * turn) > 0
    reach = 0.09 + 0.93 * wide
    body = np.clip((reach - out) * 14, 0, 1)
    rim = np.clip(1.6 - np.abs(out - reach + 0.05) / 0.05, 0, 1)
    # One half of her is in shade, and it changes side as she goes round
    return body * np.where(hand == facing, np.float32(1.0), shade), rim


def render(f, rgb):
    S, c = f.state, f.colour
    h, g = S["hero"], S["at"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass = S["bass"].hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 5 * f.energy)
    awake = float(np.clip(1.4 * s.drive - 0.1, 0, 1))
    broken = float(np.clip(2 * s.storm - 0.7, 0, 1)) * awake
    S["wait"] += beats
    S["crack"] *= math.exp(-beats / 0.35)
    S["open"] *= math.exp(-beats / 0.45)
    if f.discontinuity:
        S["crack"] = S["open"] = 0.0

    # --- clockwork: a click for each note, or each beat if there are none ---------------------------------
    if (h.note and S["wait"] > 0.22) or ear.beat or S["wait"] > 2:
        S["wait"] = 0.0
        S["clicks"] += 1
        n = S["clicks"]
        S["her_to"] += 1 / 16
        # The double: with her at first, a click early every so often, and then the other way
        apart = s.drops or n % 64 >= 32
        S["copy_to"] += -1 / 16 if apart else 1 / 16
    if broken > 0.3:                                        # in the drop the bass throws the turn
        S["her_to"] += beats * 0.35 * bass.level
        S["copy_to"] -= beats * 0.35 * bass.level
    swing = 1 - math.exp(-beats / (0.10 + 0.25 * (1 - awake)))
    S["her"] += (S["her_to"] - S["her"]) * swing
    S["copy"] += (S["copy_to"] - S["copy"]) * swing
    if ear.kick:
        S["open"] = 1.0
    if s.drop:
        S["crack"], S["open"] = 1.5, 1.0
        S["cut"] = (S["cut"] + 1) % CUTS
    elif ear.snap and S["crack"] < 0.25 and awake > 0.3:
        S["crack"] = 1.0
        if broken > 0.3:
            S["cut"] = (S["cut"] + 1) % CUTS

    # --- where everyone is in the turn ---------------------------------------------------------------------
    scene = s.scene % 4 if broken > 0.3 else 0
    upright, side, cut = S["upright"], S["side"], S["cut"]
    piece, late = S["shard"][cut], S["late"][cut]
    turn = np.where(upright, S["copy"], S["her"])
    turn = np.where(side, S["copy"] + 0.125, turn)
    turn = np.where(S["front"] > 0, turn, turn + 0.25)      # the far face is always a quarter behind
    if broken > 0.01:
        size = (0.16, 0.30, 0.10, 0.42)[scene] * broken
        turn = turn + late[piece] * size
        if scene == 1:                                      # the two halves of the mirror turn apart
            turn = turn + np.where(g.x > 0, 0.25, 0.0)
        elif scene == 3:                                    # the splinters turn on their own
            S["shift"] += beats / 8
            turn = turn + np.sign(late)[piece] * S["shift"]
    out = S["out"]
    if awake > 0.05:                                        # a kick throws her arms wide
        out = out * (1 - 0.4 * S["open"] * awake)
    body, rim = figure(out, S["hand"], turn.astype(np.float32), S["shade"] * np.float32(1 - 0.9 * broken))
    if broken > 0.3:                                        # some of the glass has fallen out
        whole = (np.abs(late + 0.35) > 0.22)[piece]
        body, rim = body * whole, rim * whole

    # Before a chorus both close up until only a sliver is left
    if s.togo < 8:
        body = body * (out < 0.08 + 0.9 * (s.togo / 8) ** 1.5)
        rim = rim * (s.togo / 8)

    hers = np.where(upright | side, 0.0, 1.0)
    if s.drops % 2 == 1:                                    # they've swapped places
        hers = 1 - hers
    elif s.drops >= 2:                                      # only the copy is left
        hers = hers * 0
        gone = (~upright & ~side) & (scene % 2 == 0)
        body = np.where(gone, body * (out > 0.34), body)    # a gap where the dancer was
    depth = np.where(S["front"] > 0, 1.0, 0.35 + 0.35 * broken)
    glow = (0.50 + 0.22 * awake + 0.28 * max(h.level * h.shine, bass.level * broken)) * depth
    cobalt = body * hers * glow * 1.25
    pale = body * (1 - hers) * glow * (0.55 + 0.35 * broken)

    # --- mirror white: the edge she turns on, and the cracks --------------------------------------------------
    white = rim * depth * (0.35 + 0.45 * h.shine) * (1 - 0.5 * broken)
    red = np.zeros_like(body)
    if S["crack"] > 0.03 and awake > 0.03:
        hot = (late > 0.35 if broken > 0.3 else late > 0.75)[piece]
        white = white + hot * (0.2 + 0.8 * depth) * S["crack"] * awake * 0.75
    if broken > 0.01:                                       # red shows in a few of the splinters
        slit = S["red"][cut][piece] * (0.35 + 0.65 * bass.level) * broken
        red = red + slit * np.clip(2 * S["crack"] + 0.25, 0, 1) * 0.8
        keep = 1 - np.minimum(1, slit * 1.5)
        cobalt, pale = cobalt * keep, pale * keep

    light, last = alive * s.light, alive * s.hero_light
    layers = np.stack((cobalt, pale, red, white), 1).astype(np.float32)
    rgb += layers @ np.stack((c["cobalt"] * light, c["pale"] * light, c["cut"] * light,
                              c["mirror"] * last)).astype(np.float32)

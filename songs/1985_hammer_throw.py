"""A hammer thrower. A heavy violet ball swings round the front of the cube on a long wire, dragging its own blur.
Straight across from it an orange body leans back to hold it: every kick is a step, and the faster the ball goes the
further back through the cube the body leans.

A throw is always four turns, each twice as fast as the last. Then the wire leaves the hand: the ball howls out
through the top front corner, and the frame goes on spinning without it, a dizzy corkscrew of grass-green and chalk
that lurches on every kick and slowly finds its feet. A thud at the back says where the ball came down. Then the
next hammer is picked up. At full weight a throw takes eight bars, and each one spins the other way.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Lose My Mind", "artist": "Jamie Jones", "bpm": 124, "seconds": 181}
SWATCHES = {"violet": "#6f14ff", "hot": "#f0c8ff", "body": "#ff4a08", "grass": "#0fc04a", "chalk": "#eaf2c8"}
EXIT = 0.125  # the top front corner, as a share of a turn from straight up


def turns_left(beats):
    """Turns still to go when the throw is this many beats away: laps of 8, 4, 2 and 1 beats."""
    return float(np.interp(beats, (0, 1, 3, 7, 15, 23), (0, 1, 2, 3, 4, 4.7)))


def setup(cube):
    at = Place(cube)
    f32 = lambda v: np.asarray(v, np.float32)
    return {
        "hero": Hero("bass", 45, 220), "score": Score(fade=False),
        "xyz": f32(cube.xyz), "turn": f32(np.arctan2(at.x, at.y) / TAU % 1.0), "deep": f32((1 - at.z) / 2),
        "front": f32(at.z > 0.7), "rear": f32(at.z < -0.7), "low": f32(at.y < -0.7),
        "exit": f32(at.gaps[:, 7] * 2.6), "place": EXIT, "spin": 0.0, "step": 0.0, "clap": 0.0, "gone": 99.0,
        "way": 1, "lean": 0.3, "had": True,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s.update(gone=99.0, step=0.0, clap=0.0, had=True, way=1)
    alive = min(1.0, 4 * f.energy)
    going = float(np.clip((sc.drive - 0.3) / 0.3, 0, 1))
    s["step"] *= np.exp(-beats / 0.45)
    s["clap"] *= np.exp(-beats / 0.5)
    if ear.beat and going > 0.2:
        s["step"] = 1.0
        if ear.beats % 2:
            s["clap"] = 1.0
    s["gone"] += beats

    # --- where the throw has got to -------------------------------------------------------------
    raging = sc.storm > 0.6 and sc.since < 900
    if sc.togo < 24:
        left = sc.togo                                # a drop is coming: that's when it goes
    elif raging:
        left = 32 - sc.since % 32
    else:
        left = 99.0
    held = not raging or sc.since % 32 > 14 or sc.togo < 24
    if s["had"] and not held or sc.drop:              # let go!
        s["gone"] = 0.0
        s["way"] = 1 if (int(sc.since) // 32 + sc.drops) % 2 else -1
    s["had"] = held
    way = s["way"]
    if left < 23:
        want = (EXIT - turns_left(left)) % 1.0
        off = (want - s["place"] + 0.5) % 1.0 - 0.5
        rate = (turns_left(left + 0.5) - turns_left(max(0, left - 0.5)))
        s["place"] = (s["place"] + beats * rate + off * (1 - np.exp(-beats / 1.0))) % 1.0
    else:
        rate = 0.25 if going > 0.5 else 0.125
        s["place"] = (s["place"] + beats * rate) % 1.0
    # The last two beats before a drop there's only the ball
    alone = float(np.clip((sc.togo - 1) / 3, 0, 1)) if sc.togo < 4 else 1.0

    # --- the frame spinning without it ---------------------------------------------------------------
    dizzy = float(np.exp(-max(0.0, s["gone"] - 10) / 1.5)) * raging
    if dizzy > 0.02:
        slowing = 0.40 * np.exp(-s["gone"] / 9) + 0.07
        s["spin"] = (s["spin"] + way * beats * slowing * (0.55 + 1.1 * s["step"])) % 1.0
        twist = 0.42 * np.sin(s["gone"] * 0.4)
        arm = ((s["turn"] - s["spin"] + twist * s["deep"]) * 3) % 1.0
        green, white = arm < 0.32, (arm > 0.44) & (arm < 0.44 + 0.10 + 0.10 * s["clap"])
        near = 1 - 0.55 * s["deep"]
        rgb += (green * near * np.float32(dizzy * (0.55 + 0.45 * s["step"])))[:, None] * c["grass"]
        rgb += (white * near * np.float32(dizzy * (0.6 + 0.4 * s["clap"])))[:, None] * c["chalk"]

    # --- the thrower: a wide orange back, straight across from the ball ----------------------------------
    grip = 1.0 if held else 0.0
    s["lean"] += (min(1.0, 0.25 + 0.9 * rate) - s["lean"]) * (1 - np.exp(-beats / 1.5))
    if grip:
        gap = np.abs((s["turn"] - s["place"]) % 1.0 - 0.5)   # 0 across from the ball
        wide = 0.075 + 0.05 * s["step"]
        torso = (gap < wide) * (s["deep"] < s["lean"] + 0.12) * np.float32((0.5 + 0.5 * s["step"]) * alone * (0.4 + 0.6 * going))
        rgb += torso[:, None] * c["body"]
        # The throwing circle, chalked on the back, and the feet on the ground
        ring = s["rear"] * np.float32(0.55 * s["clap"] * going * alone)
        rgb += ring[:, None] * c["chalk"]
        feet = s["low"] * s["front"] * (gap < 0.30) * np.float32(0.6 * s["step"] * going * alone)
        rgb += feet[:, None] * c["body"]

        # --- the ball, and the blur it drags -----------------------------------------------------------------
        behind = (s["place"] - s["turn"]) % 1.0
        long = min(0.55, 0.12 + 0.45 * rate)
        blur = np.clip(1 - behind / long, 0, 1) * (1 - 0.8 * s["deep"]) * (s["deep"] < 0.2 + 0.8 * s["lean"])
        rgb += (blur * np.float32(0.75))[:, None] * c["violet"]
        a = s["place"] * TAU
        dx, dy = np.sin(a), np.cos(a)
        out = 1.17 / max(abs(dx), abs(dy))
        far = np.sqrt(np.square(s["xyz"] - np.array([dx * out, dy * out, 1.17], np.float32)).sum(axis=1))
        size = 0.44 + 0.22 * h.level
        ball = np.clip((size - far) / 0.04, 0, 1)
        rgb *= (1 - ball)[:, None]
        core = np.clip(1 - far / size, 0, 1) * np.float32(0.5 + 0.9 * h.level)
        rgb += ball[:, None] * c["violet"] * 1.1 + (ball * core)[:, None] * c["hot"]

    # --- it's gone: out through the corner, and down somewhere behind ----------------------------------------
    if s["gone"] < 7 and raging:
        howl = s["gone"]
        shell = np.abs(s["exit"] - 2.2 * howl)               # the howl spreads back from the corner
        rgb += (np.clip(1 - shell / 0.35, 0, 1) * np.float32(np.exp(-howl / 1.2)))[:, None] * c["hot"]
        burn = np.clip((0.95 - s["exit"]) / 0.05, 0, 1) * np.float32(np.exp(-howl / 1.6))
        rgb += burn[:, None] * (c["violet"] + c["hot"] * 0.6)
        if howl > 4:                                         # thud
            rgb += (s["rear"] * s["low"] * np.float32(np.exp(-(howl - 4) / 0.8)))[:, None] * c["violet"]
    rgb *= np.float32(alive)

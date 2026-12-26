"""A quality inspector who has never passed anything. Hot pink squares ride a belt through the cube, one notch for
each note of the riff, towards a white gauge frame on the far side. The square ones fill it. The crooked ones are
turned violet, shoved off and slide to the floor. In the breakdown a single square hangs in the middle, always a
few degrees out, while the gauge counts four, three, two, one side. On the drop one fits to the millimetre, and a
white press stamps it over and over: from the side, from above, from both ends, and round all four walls."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Mason, Princess Superstar - Perfect (Exceeder) - 1991 Remix", "artist": "", "bpm": 174.0, "seconds": 200}
SWATCHES = {"pink": "#ff0a6e", "white": "#f4f6ff", "reject": "#4a12e0", "blush": "#ff5aa8"}

# How far out each square on the belt sits, up-down and front-back. Most of them are hopeless.
CROOKED = ((0.0, 0.0), (0.34, 0.12), (-0.20, 0.30), (0.0, 0.0), (0.12, -0.38), (0.0, 0.0), (-0.36, -0.10), (0.26, -0.26))
# Which way each wall of the cube faces: an axis and a side
WALLS = {"right": (0, 1), "left": (0, -1), "floor": (1, -1), "roof": (1, 1), "front": (2, 1), "back": (2, -1)}
ROUND = ("right", "front", "left", "back")


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    walls = {}
    for name, (axis, side) in WALLS.items():
        walls[name] = np.flatnonzero(p[:, axis] * side > 0.74)
    # The gauge's four sides in the order they count down: top, front post, bottom, back post
    y, z = p[walls["right"], 1], p[walls["right"], 2]
    side = np.where(np.abs(y) > np.abs(z), np.where(y > 0, 0, 2), np.where(z > 0, 1, 3))
    outer = np.maximum(np.abs(y), np.abs(z)) > 0.93
    bracket = np.minimum(np.abs(y), np.abs(z)) > 0.42  # like the corners of a viewfinder
    rims = {k: np.sort(np.abs(p[i]), axis=1)[:, 1] > 0.93 for k, i in walls.items()}
    belt = np.flatnonzero((np.abs(p[:, 1]) > 0.74) & (p[:, 1] < 0) & (np.abs(p[:, 2]) > 0.74))
    return {"hero": Hero("stab", 260, 1400), "score": Score(), "p": p, "walls": walls, "side": side, "outer": outer, "bracket": bracket, "rims": rims,
            "belt": belt, "count": 4, "at": 4.0, "wait": 9.0, "arrived": 9.0, "stamp": 9.0, "stamps": 0,
            "wobble": 0.0, "nudge": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, p, walls = st["hero"], st["p"], st["walls"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(at=float(st["count"]), arrived=9.0, stamp=9.0, nudge=0.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    st["wait"] += beats
    st["arrived"] += beats
    st["stamp"] += beats
    st["nudge"] *= np.exp(-beats / 0.8)
    pink, white = c["pink"], c["white"]
    running = s.storm > 0.6 and s.drops > 0
    gauge = walls["right"]

    if running:
        stamping(f, rgb, st, s)
        rgb *= s.light
        return

    rest = float(np.clip((0.55 - s.drive) / 0.3, 0, 1))  # the belt has stopped
    # --- the belt: a notch a note, or a notch a bar half if nobody plays --------------------
    if rest < 0.5 and st["wait"] > 0.9 and (h.note or ear.beat and st["wait"] > 1.9):
        st["count"] += 1
        st["wait"] = st["arrived"] = 0.0
    elif rest >= 0.5 and h.note:
        st["nudge"] = 1.0
    st["at"] += (st["count"] - st["at"]) * (1 - np.exp(-beats / 0.09))
    moving = 1 - rest
    if moving > 0.02:
        idx = st["belt"]
        rollers = (p[idx, 0] * 4 - 2 * st["at"]) % 1.0 < 0.16
        rgb[idx] += white * (rollers * 0.16 * moving * alive)[:, None]
        for n in range(st["count"] - 3, st["count"] + 1):  # three on their way, the last just loaded
            x = -1 + 0.5 * (st["at"] - n)
            if x < -0.74:  # out of sight until it is on the belt
                continue
            a, b = CROOKED[n % 8]
            off = np.abs(p[:, 0] - x - a * p[:, 1] - b * p[:, 2]) - 0.07
            power = (0.42 + 0.5 * np.exp(-st["wait"] / 0.5)) * moving * alive
            rgb += pink * (inside(off, 0.012) * power)[:, None]
        # the one in the gauge
        n, age = st["count"] - 4, st["arrived"]
        a, b = CROOKED[n % 8]
        if a == b == 0:
            hit = np.exp(-age / 0.7)
            tone = pink * (0.95 * hit) + white * (0.35 * np.exp(-age / 0.15))
            rgb[gauge] += tone * (moving * alive)
        else:
            if age < 0.4:  # it doesn't fit: only part of it is in the frame
                off = np.abs(p[:, 0] - 1 - a * p[:, 1] - b * p[:, 2]) - 0.10
                rgb += c["reject"] * (inside(off, 0.012) * 1.1 * moving * alive)[:, None]
            fall = 1.0 - 3.2 * max(0.0, age - 0.4) ** 2
            if age >= 0.4 and fall > -1.3:
                tilt = p[gauge, 1] - fall - 1.2 * a * p[gauge, 2]
                rgb[gauge] += c["reject"] * (inside(np.abs(tilt) - 0.16, 0.02) * 1.1 * moving * alive)[:, None]
    # --- stopped: one square that will never be quite straight --------------------------------
    if rest > 0.02:
        st["wobble"] += beats / 16
        near = ear.lift
        out = (0.30 + 0.16 * st["nudge"]) * (1 - 0.8 * near)
        turn = 2 * np.pi * st["wobble"]
        x = 0.25 * np.sin(0.5 * turn)
        off = np.abs(p[:, 0] - x - out * (np.sin(turn) * p[:, 1] + np.cos(1.5 * turn) * p[:, 2]) * 1.3) - 0.09
        rgb += pink * (inside(off, 0.012) * (0.35 + 0.35 * h.level + 0.6 * st["nudge"]) * rest * alive * s.hero_light)[:, None]
    # --- the gauge ------------------------------------------------------------------------------
    sides = 4 if s.togo > 32 else int(np.ceil(s.togo / 8))  # four, three, two, one
    show = st["outer"] & (st["side"] < sides) & (st["bracket"] | (rest > 0.5) | (s.togo < 32))
    last = st["side"] == sides - 1
    level = 0.22 + 0.10 * ear.thump * moving + (0.55 * (s.togo < 32) * last * np.exp(-(f.audio.beat % 1.0) / 0.4))
    rgb[gauge] = np.maximum(rgb[gauge], white * (show * level * alive)[:, None])
    rgb *= s.light


def stamping(f, rgb, st, s):
    """The press. Every note brings it down on the one good square."""
    c, h, p, walls, ear = f.colour, st["hero"], st["p"], st["walls"], s.ear
    first = s.since < 2
    if s.drop or st["stamp"] > 0.95 and (h.note or ear.beat and st["stamp"] > 1.4):
        st["stamp"] = 0.0
        st["stamps"] = 0 if s.drop else st["stamps"] + 1
    age, n = st["stamp"], st["stamps"]
    order = (0, 1, 2, 3) if s.drops % 2 else (3, 2, 1, 0)
    scene = order[s.scene % 4]
    if scene == 0:
        wall, reach = "right", 1.3
    elif scene == 1:
        wall, reach = "floor", 1.6
    elif scene == 2:
        wall, reach = ("left", "right")[n % 2], 2.0
    else:
        wall, reach = ROUND[n // 2 % 4], 0.9
    axis, side = WALLS[wall]
    idx, away = walls[wall], p[:, axis] * side  # 1 at the wall being stamped, -1 at the far one
    hit = np.exp(-age / 0.45)
    # The work: always there, blazing when it's struck
    rgb[idx] += c["pink"] * (1.05 * hit) + c["white"] * (0.45 * np.exp(-age / 0.12))
    rgb[idx] = np.maximum(rgb[idx], c["pink"] * (0.42 * st["rims"][wall])[:, None])
    # The blow runs back through the frame as a hard pink ring
    ring = 1 - 2.3 * age / 0.9
    if ring > -1.1 and (first or n % 4 == 0):
        rgb += c["blush"] * (inside(np.abs(away - ring) - 0.10, 0.015) * 0.9)[:, None]
    # The press lifts off, waits, and leans in again just before the next beat
    lift = min(1.0, age / 0.55)
    back = 0.12 + reach * lift * (2 - lift)
    ready = max(0.0, f.audio.beat % 1.0 - 0.75) / 0.25 if age > 0.6 else 0.0
    plate = 1 - back * (1 - 0.55 * ready ** 2)
    thick = 0.075 + 0.05 * hit
    rgb += c["white"] * (inside(np.abs(away - plate) - thick, 0.012) * (0.75 + 0.25 * hit) * s.hero_light)[:, None]
    if scene == 2:  # the finished half stays warm on the other side
        rgb[walls[("right", "left")[n % 2]]] += c["pink"] * (0.40 * np.exp(-age / 0.7))
    # Passed: a white tick of light on the corners of the gauge every fourth stamp
    if n % 4 == 3:
        q = p[idx]
        near = np.sort(np.abs(q), axis=1)[:, 0] > 0.74
        rgb[idx] += c["white"] * (near * 0.6 * np.exp(-age / 0.8))[:, None]

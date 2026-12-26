"""A brass orrery being wound down, its face to the crowd. Coloured planets ride the front square on a ring
of brass gear teeth that clicks round a notch a beat. Every four bars one arm lets go: its planet swings like a
pendulum, settles on the floor, rolls along it and drops off the end. One blue one is left. At the drop the
spring goes: bare arms whirl backwards in scalding white with ember tails, while the blue one rides on through.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Until the World Ends", "artist": "Black Sun Empire, State of Mind, PNC", "bpm": 174.0, "seconds": 343}
SWATCHES = {"brass": "#e08a1e", "ember": "#b01800", "scald": "#fff3dc", "blue": "#1048ff",
            "copper": "#ff4a18", "jade": "#12c878", "violet": "#a028ff", "rose": "#ff3f86"}
PLANETS = ("copper", "jade", "violet", "rose", "blue")  # the order they fall in. The blue one never does
PACE = np.array([0.070, 0.105, 0.052, 0.085, 0.040])  # turns a beat
SIZE = np.array([0.36, 0.30, 0.42, 0.28, 0.46])


def setup(cube):
    at = Place(cube)
    turn = (np.arctan2(at.y, at.x) / TAU % 1.0).astype(np.float32)
    near = np.where(at.z > 0.8, 1.0, np.where(at.z > -0.8, 0.60, 0.45)).astype(np.float32)
    face = np.flatnonzero(at.z > 0.1)  # the planets keep to the crowd's half
    return {
        "hero": Hero("voice"), "score": Score(), "at": at,
        "turn": turn, "near": near,
        "deep": (0.06 * (1 - at.z)).astype(np.float32),  # the back of each arm lags, like a propeller
        "face": face, "fx": at.x[face], "fy": at.y[face], "fturn": turn[face], "fnear": near[face],
        "knuckle": at.corner & (at.z > 0.5),
        "angle": np.array([0.05, 0.25, 0.45, 0.65, 0.85]), "speed": PACE.copy(),
        "loose": np.full(5, -1.0), "wound": 0.0, "click": 0.0, "clicked": 0.0, "whirl": 0.0, "was": False,
    }


def square(turn):
    """Where an arm at this angle meets the square frame."""
    a, b = np.cos(TAU * turn), np.sin(TAU * turn)
    far = max(abs(a), abs(b))
    return a / far, b / far


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, turn, near = st["hero"], st["at"], st["turn"], st["near"]
    if f.discontinuity:
        st.update(wound=0.0, was=False)
        st["loose"][:] = -1
        st["speed"][:] = PACE
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm if s.since < 900 else 0.0
    gone = float(np.clip((storm - 0.6) * 5, 0, 1))  # the spring has gone
    if s.since < 20:
        gone = 1.0
    if gone > 0.5:
        st["was"] = True
    elif st["was"]:  # wound up again, all five back on their arms
        st.update(was=False, wound=0.0)
        st["loose"][:] = -1
        st["speed"][:] = PACE
    build = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0

    # --- winding down
    st["wound"] += beats
    drop_after = 16.0 if drive > 0.5 else 12.0
    for k in range(4):
        if st["loose"][k] < 0 and (st["wound"] > drop_after * (k + 1) or build > 0.15 * (k + 1)):
            st["loose"][k] = 0.0
    if s.togo > 90 and st["wound"] > drop_after * 6 and drive > 0.5:  # a long stretch gets wound again
        st["wound"] = 0.0
        st["loose"][:] = -1
        st["speed"][:] = PACE
    pull = 0.45 + 0.75 * drive + 0.5 * ear.thump * drive
    clock = 1 - gone
    # --- brass gear teeth, a notch a beat
    if ear.beat:
        st["click"] += way
    st["clicked"] += (st["click"] - st["clicked"]) * (1 - np.exp(-f.dt / 0.03))
    if clock > 0.02:
        tooth = np.abs((turn * 16 - 0.5 * st["clicked"]) % 1.0 - 0.5) * 2
        tooth = np.clip((tooth - 0.64) * 9, 0, 1)
        lit = (0.17 + 0.13 * drive + 0.62 * ear.thump * drive) * (1 - 0.92 * build)
        rgb += c["brass"] * (tooth * near**2 * lit * clock)[:, None]
        rgb += c["scald"] * (st["knuckle"] * ear.crack * drive * 0.75 * clock * (1 - build))[:, None]

    # --- the planets
    face, fturn, fnear = st["face"], st["fturn"], st["fnear"]
    blue = np.zeros(at.n, np.float32)
    for k, name in enumerate(PLANETS):
        loose = st["loose"][k]
        if k < 4 and gone > 0.98:
            continue
        roll = None
        if loose >= 0:
            st["loose"][k] = loose = loose + beats
            if loose < 7:  # an arm that has let go swings under its own weight
                down = np.sin(TAU * (st["angle"][k] + 0.25))
                st["speed"][k] += beats * (-0.16 * down - 0.42 * st["speed"][k])
                st["angle"][k] += way * beats * st["speed"][k]
            else:
                roll = (loose - 7) / 3.0
                if roll > 1.6:
                    continue
        else:
            st["angle"][k] += way * beats * PACE[k] * pull
        px, py = square(st["angle"][k])
        if roll is not None:
            px, py = px + (1.05 - px) * min(1.0, roll) ** 2, py + (-1.0 - py) * min(1.0, 3 * roll) - max(0.0, roll - 1) * 2
        size = SIZE[k] * (1 + 0.22 * ear.thump * drive + 0.20 * h.level * (k == 4))
        far = np.sqrt(np.square(st["fx"] - px) + np.square(st["fy"] - py))
        disc = np.clip((size - far) * 12, 0, 1)
        only = clock if k < 4 else 1.0
        if loose < 0:  # the arc its arm has just swept
            back = (st["angle"][k] - fturn) * (way or 1) % 1.0
            on = np.flatnonzero(back < 0.13)
            if gone < 0.98:
                rgb[face[on]] += c[name] * ((1 - back[on] / 0.13) * fnear[on] * (0.30 + 0.20 * drive) * (1 - gone))[:, None]
        disc = disc * only
        on = np.flatnonzero(disc > 0)
        spot, disc = face[on], disc[on]
        rgb[spot] *= (1 - disc)[:, None]
        if k < 4:
            rgb[spot] += c[name] * (disc * fnear[on] * (0.95 + 0.25 * ear.rumble))[:, None]
        else:
            blue[spot] = disc

    # --- the spring goes
    if gone > 0.02:
        kick_out = np.exp(-s.since / 3.0)
        st["whirl"] -= way * beats * (0.10 + 0.14 * ear.thump + 0.22 * kick_out)
        act = (s.scene + s.drops - 1) % 3
        arms = (3, 2, 4)[act]
        reach = (turn + st["deep"] - st["whirl"]) * arms % 1.0  # nought at the arm, then its tail
        if act == 2:  # two pairs, one going each way, and they cross
            other = (-turn + st["deep"] - st["whirl"]) * 2 % 1.0
            reach = np.minimum((turn + st["deep"] - st["whirl"]) * 2 % 1.0, other)
        wide = (0.17, 0.15, 0.11)[act] + 0.07 * ear.thump + 0.10 * kick_out
        arm = np.clip((wide - reach) * 22, 0, 1)
        tail = np.clip(1 - (reach - wide) / 0.22, 0, 1) ** 1.6 * (1 - arm)
        push = gone * near * (1 - 0.9 * blue)
        rgb += c["scald"] * (arm * push * (0.80 + 0.35 * ear.rumble))[:, None]
        rgb += (c["ember"] + (c["brass"] - c["ember"]) * tail[:, None]) * (tail * push * (0.60 + 0.45 * ear.rumble))[:, None]
        rgb += c["copper"] * (st["knuckle"] * (1 - arm) * ear.crack * gone * 0.7)[:, None]
    rgb *= s.light * (1 - 0.45 * build)
    # The blue one is the last thing left
    on = np.flatnonzero(blue)
    glow = blue[on] * near[on] * s.hero_light
    rgb[on] += c["blue"] * (glow * (0.9 + 0.3 * h.level))[:, None] + c["scald"] * (glow * (0.10 + 0.30 * h.level))[:, None]
    rgb *= alive

"""The trust exercise. One frail ice-blue upright stands on a front corner of the cube with its back to a
half ring of grey figures. It tips backward, stiff as a clock hand, and grey arms come along the top rails to
catch it and set it up again, a little lower each round. Small lo-fi pixels fizz off it with every synth note.

At the drop the arms aren't there. It goes through the floor and arrives again from the ceiling, still
falling, round and round, while the ring stands thin and dim with its back turned. Every eight bars the
fall changes: one sheet, then two that pass each other, then the exercise again with the arms closing late
on nothing, then a world on its side where it falls through the walls.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Untrust Us", "artist": "Crystal Castles", "bpm": 126.53, "seconds": 187}
SWATCHES = {"ice": "#4fbcff", "white": "#f2fbff", "grey": "#a39aa4", "violet": "#7038ff", "mint": "#7dffb8"}
H = 1.33  # half the cube, in metres
TIP = np.radians([13, 24, 34, 45])  # how far it dares to lean, round by round
CELL = 0.17


def setup(cube):
    g = Place(cube)
    p = np.array(cube.xyz, np.float32)
    grid = np.floor((p + 1.4) / CELL).astype(int)
    key = grid @ np.array([10000, 100, 1])
    names, cell = np.unique(key, return_inverse=True)
    middle = np.stack((names // 10000, names // 100 % 100, names % 100), 0) * CELL - 1.4 + CELL / 2
    above = np.searchsorted(names, names + 100).clip(0, len(names) - 1)
    has = names[above] == names + 100
    back = p[:, 2] < -1.1
    blocks = np.sin(p[:, 0] * 7.2) > 0.1
    ring = back & (g.post & (p[:, 1] < 0.35) | (p[:, 1] < -1.1) & blocks)
    side = (p[:, 1] < -1.1) & (np.abs(p[:, 0]) > 1.1) & (np.sin(p[:, 2] * 7.2) < -0.1) & (p[:, 2] < 0.3)
    return {"lead": Hero("lead", 280, 1400), "score": Score(), "p": p.T.copy(), "cell": cell.ravel(),
            "mid": middle.astype(np.float32), "above": above[has], "has": np.flatnonzero(has),
            "tint": cube.rng.random(len(names)) < 0.35, "pix": np.zeros(len(names), np.float32),
            "ring": (ring | side).astype(np.float32), "turned": (back & g.post & (g.lane < 0.45)).astype(np.float32),
            "rails": (p[:, 1] > 1.1) & (np.abs(p[:, 0]) > 1.1), "clock": 0.0, "fall": 0.0, "tick": 0.0,
            "caught": 0.0, "was": 0.0}


def hinged(q, angle, wide):
    """A sheet standing on the bottom front rail and tipped back. ``wide`` is measured from the right."""
    up, back = q[1] + H, H - q[2]
    s, c = np.float32(np.sin(angle)), np.float32(np.cos(angle))
    off = np.abs(up * s - back * c)
    body = np.clip((0.15 - off) * 25, 0, 1) * (up * c + back * s > -0.2)
    swept = (up * s - back * c < 0) | (up * np.float32(np.sin(angle - 0.42)) - back * np.float32(np.cos(angle - 0.42)) > 0)
    window = q[0] > H + 0.03 - wide
    return body * window, ~swept & window  # and the air just behind it


def sheet(q, at, tilt, twist, axis=1):
    """A flat falling sheet, across the cube and a little crooked."""
    a, b = (q[0], q[2]) if axis == 1 else (q[0], q[1])
    return np.clip((0.21 - np.abs(q[axis] - np.float32(at) + a * np.float32(tilt) + b * np.float32(twist))) * 22, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    lead, p = st["lead"], st["p"]
    s = st["score"].follow(f, lead)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["pix"][:] = 0
        st.update(clock=0.0, fall=0.0, caught=0.0)
    fallen = s.drops > 0
    scene = s.scene % 4 if fallen else -1
    if s.drop:
        st["fall"] = 0.0
    pace = 1.0 if s.drive > 0.4 else 0.5  # a thin stretch of the song falls in slow motion
    st["clock"] += beats
    st["fall"] += beats * pace
    st["caught"] *= np.exp(-beats / 0.8)
    st["was"] = max(0.0, st["was"] - beats)

    # --- where the body is, as a function so the pixels can use it too
    late, arm, angle = 0.0, 0.45, 0.0
    if not fallen:
        turn, u = divmod(st["clock"], 8.0)
        most = TIP[min(3, int(turn))]
        lean = np.clip((u - 0.8) / 4.6, 0, 1)
        tock = np.floor(lean * 10)
        lean = (tock + np.clip((lean * 10 - tock) * 3, 0, 1)) / 10 if lean < 1 else 1.0  # stiff, a notch at a time
        if u > 6.3:
            lean = 1 - np.clip((u - 6.3) / 1.4, 0, 1) ** 0.7
        angle = most * lean
        if 5.4 < u < 5.9 and st["was"] <= 0:
            st["caught"], st["was"] = 1.0, 2.0
        reach = np.clip((u - 3.6) / 1.8, 0, 1) if u < 6.3 else 1 - np.clip((u - 6.5) / 1.4, 0, 1)
        arm = 0.4 + reach * max(0.0, 2 * H - 2 * H * np.tan(most) - 0.55)

        def body(q):
            return hinged(q, angle, 0.42)[0]
    elif s.since < 2:  # the arms aren't there
        angle = np.radians(45 + 50 * (s.since / 2) ** 1.4)

        def body(q):
            return hinged(q, angle, 9.0)[0]
    elif scene == 2:
        u = st["fall"] % 8.0
        angle = np.radians(95) * min(1.0, (u / 5.0)) ** 1.8
        arm = 0.4 + 1.3 * np.clip((u - 5.0) / 0.5, 0, 1) * np.clip((7.6 - u) / 0.6, 0, 1)
        late = 1.0
        if 5.4 < u < 5.9 and st["was"] <= 0:
            st["caught"], st["was"] = 0.8, 2.0

        def body(q):
            return hinged(q, angle, 9.0)[0]
    else:
        axis = 2 if scene == 3 else 1
        turn, u = divmod(max(0.0, st["fall"] - 2) / 4.0, 1.0)
        way = 1 if turn % 2 else -1
        y = 1.75 - 3.5 * (0.35 * u + 0.65 * u * u)
        tilt, twist = way * (0.10 + 0.32 * u), 0.22 * np.sin(1.9 * turn) + 0.12 * u
        v = (u + 0.5) % 1.0
        y2 = 1.75 - 3.5 * (0.35 * v + 0.65 * v * v)

        def body(q):
            one = sheet(q, y, tilt, twist, axis)
            return np.maximum(one, sheet(q, y2, -0.35 * way, 0.3 * way, axis)) if scene == 1 else one

    # --- the ring of figures
    grey = st["ring"] * np.float32(0.50 + 0.20 * ear.thump) if not fallen or late else st["turned"] * np.float32(0.42)
    if not fallen or late:
        arms = st["rails"] & (p[2] < -H + arm)
        if not late:
            arms = arms & ((p[0] > 0) | (p[2] < -H + 0.45))
        grey = np.maximum(grey, arms * np.float32(0.50 + 0.50 * st["caught"]))
    rgb += c["grey"] * (grey * np.float32(alive))[:, None]
    if not fallen or late or s.since < 2:  # the air it has fallen through
        gone = hinged(p, angle, 9.0 if fallen else 0.42)[1]
        rgb += c["violet"] * (gone * np.float32(0.30 * alive * min(1.0, 4 * angle)))[:, None]
    rgb *= s.light

    # --- pixels: a handful fizz off it on each note, and climb a notch at a time
    pix = st["pix"]
    st["tick"] += beats * 4
    if st["tick"] >= 1:
        st["tick"] %= 1.0
        rise = np.zeros_like(pix)
        rise[st["above"]] = pix[st["has"]] * 0.84
        pix = np.maximum(rise, pix * 0.35)
        pix[pix < 0.12] = 0
    if lead.note or ear.snap or s.drop:
        near = body(st["mid"]) > 0.2 if not s.drop else np.ones(len(pix), bool)
        many = 0.13 if s.drop else 0.20 if lead.note else 0.10
        pix[near & (f.cube.rng.random(len(pix)) < many)] = 1.0
    st["pix"] = pix
    show = (np.ceil(pix * 4) / 4 * np.float32(0.85 * alive * s.hero_light))[:, None]
    rgb += (np.where(st["tint"][:, None], c["mint"], c["ice"] * 0.8 + c["violet"] * 0.2) * show)[st["cell"]]

    # --- the one who trusts
    me = body(p)
    glow = np.float32((0.72 + 0.28 * max(lead.shine, ear.thump)) * alive * s.hero_light)
    rgb *= (1 - 0.8 * me)[:, None]
    tone = c["ice"] + (c["white"] - c["ice"]) * 0.65 * min(1.0, lead.level)
    rgb += tone * (me * glow)[:, None]

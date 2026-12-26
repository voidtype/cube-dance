"""Two parentheses learning to close. One tall line of dusk pink bows in from the left post, its twin
in deep blue from the right, thick in the back and thin at the fingertips, and one small tired cream dot
waits low down between them. Every eight bars they lean nearer to each other, and in the breakdown the
fingertips almost touch while the dot answers the singer: each syllable swells it and sends a shiver up
both arms.

The drop is them meeting: a single closed almond of light, half pink and half blue, that rocks from side to
side over four beats with the dot rolling in the bottom of it like something in a cradle. Then they turn
round each other, loosen and squeeze, and a second pair joins. The second drop is held the other way
round, by the front and back posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "In Arms (Extended Mix)", "artist": "Ferreck Dawn", "bpm": 123.0, "seconds": 408}
SWATCHES = {"dusk": "#ff4f86", "navy": "#1a34d8", "cream": "#ffe2b0"}
# Two ways round six edges. The first goes up the left post, over, down the right and back under.
HOLDS = ((1, 3, 2, 6, 4, 5), (7, 5, 4, 0, 2, 3))


def _loop(xyz, corners):
    """How far round the loop each light is, 0 to 6, and whether it's on it at all."""
    best, u = np.full(len(xyz), 9.0), np.zeros(len(xyz))
    for i in range(6):
        a, b = corners[i], corners[(i + 1) % 6]
        way = (b - a) / np.square(b - a).sum()
        t = np.clip((xyz - a) @ way, 0, 1)
        off = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        near = off < best
        best[near], u[near] = off[near], i + t[near]
    return u % 6, best < 0.30


def setup(cube):
    middle = np.sign(np.asarray(cube.corner_xyz)) * 1.15
    # The outermost strips are 1, the ones inside the truss 0, so a line can have a thick back and thin tips
    size = np.sort(np.abs(cube.xyz), axis=1)
    rim = np.clip((size[:, 1] + size[:, 2] - 1.95) / 0.66, 0, 1)
    loops = []
    for hold in HOLDS:
        u, on = _loop(np.asarray(cube.xyz, float), middle[list(hold)])
        idx = np.flatnonzero(on)
        loops.append((idx, u[idx].astype(np.float32), rim[idx].astype(np.float32)))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "loops": loops, "reach": 0.3, "beats": 0.0,
            "sway": 0.0, "turn": 0.0, "squeeze": 0.0, "dot": 0.0, "shivers": [], "pair": 0.0, "met": 9.0}


def _apart(u, at):
    """Signed way round the loop from a point, -3 to 3."""
    return (u - at + 3) % 6 - 3


def _arm(u, rim, at, reach, fat):
    """A curved line: hard ends, its full thickness in the middle and one bright thread at the tips."""
    gap = np.abs(_apart(u, at))
    line = np.clip((reach - gap) * 14, 0, 1)
    want = np.clip(gap / max(reach, 0.2), 0, 1) ** 1.3 * 0.98 - fat
    return line * np.clip((rim - want) * 9 + 0.5, 0, 1) * (1.0 - 0.35 * gap / max(reach, 0.2))


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    if f.discontinuity:
        st["shivers"].clear()
        st.update(reach=0.3, squeeze=0.0, met=9.0, pair=0.0)
    step = dt / s.span
    alive = min(1.0, 3 * f.energy)
    st["beats"] += step * (0.35 + 0.65 * s.drive)
    st["met"] += step
    if s.drop:
        st["met"] = 0.0
        st["beats"] = 0.0
        st["shivers"].clear()

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-step / beats))

    held = s.drops > 0 and s.storm > 0.42       # in each other's arms
    scene = s.scene % 4 if held else -1
    # --- how near they are --------------------------------------------------
    if held:
        want = 1.56
        if scene == 2:  # loosen through the bar, pull tight on the one
            want = 1.56 - 0.62 * (st["beats"] % 4 / 4) ** 2
    elif s.drive > 0.5:
        want = 0.45 + 0.14 * min(5, s.opened // 32) if not s.drops else 1.12
    else:
        want = 0.78 + 0.10 * np.sin(np.pi * st["beats"] / 2)
        if s.togo < 32:  # fingertips
            want = 0.80 + 0.60 * (1 - s.togo / 32)
    ease("reach", want, 0.12 if held else 1.5)
    if ear.beat and s.drive > 0.4:
        st["squeeze"] = 1.0
    st["squeeze"] *= np.exp(-step / 0.35)

    # --- the rocking: all of it leans one way, then the other -------------------
    rock = np.sin(np.pi * st["beats"] / 2)
    ease("sway", rock * (0.62 if held else 0.10), 0.15)
    if scene == 1:
        st["turn"] += step * 6 / 16
    else:  # settle back upright the short way
        st["turn"] = _apart(st["turn"], 0) * np.exp(-step / 1.5)
    ease("pair", float(scene == 3), 1.0)
    lean = st["sway"] + st["turn"]
    which = 1 if s.drops and s.drops % 2 == 0 else 0
    idx, u, rim = st["loops"][which]
    fat = 0.02 + 0.26 * st["squeeze"] * s.drive + 0.06 * ear.rumble
    calm = 1 - s.drive
    glow = alive * (0.50 + 0.18 * s.storm + 0.32 * st["squeeze"] * s.drive) * (1 - 0.35 * calm) * (1 - 0.20 * h.shine)
    pink = _arm(u, rim, 0.5 + lean, st["reach"], fat)
    blue = _arm(u, rim, 3.5 + lean, st["reach"], fat)
    lit = np.outer(pink * glow, c["dusk"]) + np.outer(blue * glow * 1.15, c["navy"])
    if held:  # where the hands are clasped it goes warm, and warmest as they meet
        hands = np.minimum(np.abs(_apart(u, 2 + lean)), np.abs(_apart(u, 5 + lean)))
        clasp = np.clip(1.4 - hands / (0.05 + 0.42 * np.exp(-st["met"] / 0.9)), 0, 1)
        lit += np.outer(clasp * (0.25 + 0.8 * np.exp(-st["met"] / 1.2)), c["cream"])
    rgb[idx] += lit

    if st["pair"] > 0.02:  # a second couple, only a thread, rocking the other way
        idx2, u2, rim2 = st["loops"][1 - which]
        thread = np.clip((rim2 - 0.86) * 12, 0, 1) * st["pair"] * 0.55 * alive
        side = np.clip(0.5 + 4 * (1.5 - np.abs(_apart(u2, 0.5 - st["sway"]))), 0, 1)
        rgb[idx2] += np.outer(thread * side, c["dusk"]) + np.outer(thread * (1 - side), c["navy"])
    rgb *= s.light

    # --- the tired one between them, and the voice ----------------------------------
    ease("dot", (-0.95 if held else 0.12) * rock, 0.2)
    at = 5.0 + st["dot"]
    if h.note and h.level > 0.3:
        st["shivers"] = st["shivers"][-4:] + [0.0]
    near = np.abs(_apart(u, at))
    voice = h.level * h.shine
    size = 0.10 + 0.15 * voice
    dot = np.clip((size - near) * 16, 0, 1)
    shade = np.clip((size + 0.16 - near) * 9, 0, 1)  # a dark breath round it, so it stays one dot
    rgb[idx] *= (1 - 0.9 * shade * (1 - dot))[:, None] * (1 - dot)[:, None]
    warmth = max(0.35 * alive, (0.45 + 0.75 * voice) * alive) * s.hero_light
    rgb[idx] += np.outer(dot * warmth * 1.1, c["cream"])
    run = np.zeros_like(u)
    for i, age in enumerate(st["shivers"]):
        age += step
        st["shivers"][i] = age
        run += np.clip(1.6 - np.abs(near - size - 1.5 * age) / 0.045, 0, 1) * np.exp(-age / 0.7)
    st["shivers"] = [a for a in st["shivers"] if a < 2.2]
    rgb[idx] += np.outer(np.minimum(run, 1) * 0.75 * alive * s.hero_light * (rim > 0.45), c["cream"])

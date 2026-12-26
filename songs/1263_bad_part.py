"""One bad part on the production line. Steel-blue blocks ride a belt in at one side of the cube and out at the
other, evenly spaced, a step on every beat: you see their slices on the rails and the whole block as it fills the
doorway. Then a crooked magenta one jams the exit and the rest shunt up behind it, squashed and trembling with the bass.
The drop bursts the jam. Huge plates come tumbling through on every angle, all of them crooked now, and each bass note knocks them
round; where two cut each other there's a white spark. After the breakdown it's the other way about: the line runs crooked,
and the one that jams it is straight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Disrupted", "artist": "Emperor, Mefjus", "bpm": 172, "seconds": 357}
SWATCHES = {"steel": "#2f7dff", "bad": "#ff0a8c", "spark": "#f4f0ff", "oil": "#10206a"}
STEP = 1.05  # metres between good parts
DOOR = 1.18  # where the exit is


def setup(cube):
    return {"hero": Hero("bass", 60, 320), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "parts": [], "belt": 0.0, "fed": 0.0, "jam": False, "jammed": 0.0, "since": 99.0, "push": 0.0, "knock": 0.0,
            "beat": 0.0, "press": 0.0,
            "x": np.zeros(4), "yaw": np.zeros(4), "roll": np.zeros(4), "spin": np.zeros((2, 4)), "burst": 0.0, "n": 0}


def fill(st):
    """Start with parts already on the line."""
    st["parts"] = [[x, False, 0.0] for x in np.arange(1.8, -1.9, -STEP)]
    st["fed"], st["jam"], st["jammed"] = 0.0, False, 0.0


def block(xyz, x, lean, half, top):
    """A block standing on the belt, across the whole width. Leaning ones lean along it and to one side."""
    along = xyz[:, 0] - x - lean * (0.55 * (xyz[:, 1] + 1.3) + 0.30 * xyz[:, 2])
    return (np.abs(along) < half) & (xyz[:, 1] < top)


def render(f, rgb):
    st, c, dt, xyz = f.state, f.colour, f.dt, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity or not st["parts"]:
        fill(st)
        st["since"] = 99.0
    alive = min(1.0, 4 * f.energy)
    st["push"] = 1.0 if s.ear.beat else st["push"] * np.exp(-beats / 0.30)
    st["knock"] = 1.0 if h.note else st["knock"] * np.exp(-beats / 0.6)
    st["press"] = 1.0 if s.ear.snap else st["press"] * np.exp(-beats / 0.5)
    st["since"] += beats
    st["beat"] += beats
    swapped = s.drops >= 1
    raging = s.storm > 0.5 and s.drops > 0 or s.storm > 0.8

    if not raging:
        # --- the line -----------------------------------------------------------------------
        good, wrong = (c["bad"], c["steel"]) if swapped else (c["steel"], c["bad"])
        # It steps on, half a gap a beat, and rolls smoothly when there's no beat to step to
        phase = f.audio.beat if f.audio.bpm else st["beat"] % 1.0
        stepping = np.clip((0.45 - phase) * 12, 0, 1) * 2.4 if s.drive > 0.4 else 1.0
        move = beats * STEP / 2 * stepping * (0.5 if s.calm > 8 and s.togo > 33 else 1.0)
        st["fed"] += move
        due = s.togo < 33 or s.togo > 90 and s.calm > 40
        if st["fed"] >= (0.42 if st["jammed"] else STEP):
            st["fed"] = 0.0
            odd = due and not st["jam"]
            if len(st["parts"]) < 9:
                st["parts"].append([-1.75, odd, 0.0])
            st["jam"] = st["jam"] or odd
        ahead = 9.0
        for part in st["parts"]:
            room = DOOR if part[1] else 9.0
            part[0] = max(part[0], min(part[0] + move * (1.6 if st["jam"] else 1.0), room, ahead - 0.30))
            if part[1] and part[0] >= DOOR - 0.01:
                st["jammed"] += beats
            part[2] = 1.0 if ahead - part[0] < 0.34 else 0.0  # touching the one in front
            ahead = part[0]
        if st["jammed"] > 72:  # nothing came of it, so it's kicked out
            st["jam"], st["jammed"] = False, 0.0
            for part in st["parts"]:
                part[1] = False
        st["parts"] = [p for p in st["parts"] if p[0] < 1.9]
        high = -0.35 + 0.5 * min(1.0, st["jammed"] / 28)  # the pile rides up
        strain = min(1.0, st["jammed"] / 24)
        for k, (x, odd, tight) in enumerate(st["parts"]):
            shake = 0.05 * strain * st["knock"] * (-1) ** k
            lean = (0.55 if odd != swapped else 0.0) * (1 if k % 2 or odd else -1)
            lit = block(xyz, x + shake, lean, 0.095 if tight else 0.16, 1.4 if odd else high)
            glow = 0.55 + 0.35 * st["push"] * s.drive + 0.35 * tight * st["knock"]
            glow = glow + 0.35 * st["knock"] if odd else glow
            rgb += (wrong if odd else good) * (lit * glow * alive * (s.hero_light if odd else s.light))[:, None]
        # rollers under the belt, turning as it moves, and the press that stamps down on the snare
        st["belt"] += move
        roll = ((xyz[:, 0] - st["belt"]) * 2.6) % 1.0 < 0.13
        rgb += c["oil"] * (roll * (xyz[:, 1] < -1.05) * 0.8 * alive * s.light)[:, None]
        if s.drive > 0.4 and not st["jam"] and st["press"] > 0.05:
            head = np.abs(xyz[:, 1] - (1.25 - 1.1 * st["press"])) < 0.07
            rgb += c["steel"] * (head * (xyz[:, 0] > 0) * 0.9 * st["press"] * s.light)[:, None]
        return

    # --- the burst ------------------------------------------------------------------------------
    second = s.drops >= 2
    scene = (s.scene + second) % 3
    rng = f.cube.rng
    if s.drop:
        st["x"][:] = (0.9, 0.3, -0.5, -1.3)
        st["yaw"][:] = (0.0, 0.5, -0.4, 0.3)
        st["roll"][:] = (0.6, -0.7, 0.5, -0.5)
        st["spin"][:] = rng.uniform(0.15, 0.3, (2, 4)) * rng.choice((-1, 1), (2, 4))
        st["burst"], st["knock"], st["since"] = 1.0, 1.0, 0.0
        fill(st)
    st["burst"] *= np.exp(-beats / 1.2)
    if (h.note or s.ear.snap) and st["since"] > 0.45:
        st["since"], st["n"] = 0.0, st["n"] + 1
        st["spin"] += rng.uniform(0.25, 0.6, (2, 4)) * rng.choice((-1, 1), (2, 4))
    st["spin"] *= np.exp(-beats / 0.7)
    count = (3, 2, 4)[scene]
    way = np.array([1, -1, 1, -1]) if scene == 1 else np.ones(4)  # two lines running into each other
    st["x"] += way * beats * (0.42 + 2.2 * st["burst"])
    lap = 3.9
    st["x"] = (st["x"] + lap / 2) % lap - lap / 2
    st["roll"] += st["spin"][0] * beats * 1.6
    st["yaw"] += st["spin"][1] * beats * 1.6
    x, yaw, roll = st["x"][:count], st["yaw"][:count], st["roll"][:count]
    if second and scene != 1:  # the second time they've fallen into step, all on the same wrong angle
        yaw, roll = np.full(count, yaw[0]), np.full(count, roll[0])
    # Facing along the belt, thrown over by up to 60 degrees either way
    a, b = 1.0 * np.sin(yaw), 1.05 * np.sin(roll)
    n = np.stack((np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b))).astype(np.float32)
    d = np.abs(xyz @ n - (x * n[0]).astype(np.float32))
    half = np.float32((0.15, 0.24, 0.11)[scene] * (1 + 0.35 * st["knock"]) * f.size)
    lit = (d < half).astype(np.float32)
    rim = (np.abs(d - half) < 0.028).astype(np.float32)  # hard bright sides
    bad = np.arange(count) % 2 == (1 if second else 0)
    if not second and scene == 2:
        bad[:] = True
    glow = 0.42 + 0.30 * st["push"] + 0.45 * st["knock"]
    tone = np.where(bad[:, None], c["bad"], c["steel"]).astype(np.float32)
    rgb += (lit * np.float32(glow) + 0.5 * rim) @ tone
    spark = lit.sum(axis=1) > 1.5
    rgb[spark] = c["spark"] * (0.6 + 0.6 * st["knock"])
    # what's left of the belt
    st["belt"] += beats * STEP / 2
    roll_ = ((xyz[:, 0] - st["belt"]) * 2.6) % 1.0 < 0.13
    rgb += c["oil"] * (roll_ * (xyz[:, 1] < -1.05) * (lit.max(axis=1) < 0.5) * 0.9)[:, None]
    rgb *= s.light

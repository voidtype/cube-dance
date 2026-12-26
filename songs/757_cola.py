"""Something slipped into a glass. The cube is a tumbler of dark cola with one hard, level surface.
A two-tone capsule, half white and half red, sinks down a post a little further with every word, trailing fizz,
and bursts into a ring where it lands. Each one that dissolves makes the drink lean more.
At the drop the floor goes: the surface throws itself to a steep diagonal and lurches on over the ceiling, a
stumble a beat, while three capsules roll along the frame to whichever corner is lowest now. Then it sees double:
a violet second surface at the wrong angle. The next drop falls the other way and turns as well.
After the first drop it never comes back level.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Cola", "artist": "CAMELPHAT, Elderbrook", "bpm": 122, "seconds": 225}
SWATCHES = {"caramel": "#c4480a", "foam": "#ffc777", "red": "#f00018", "pill": "#eef8ff", "double": "#7a18ff"}
KNOBS = {"dose": Knob(1.0, 0.2, 1.6), "fizz": Knob(1.0, 0.0, 1.6)}
PADS = {"spill": Pad("fire", "foam"), "double": Pad("hold", "double")}
STAGGER = (0.72, 0.12, 0.50, 0.30)  # how far each beat of the bar throws the room, in radians
TOPS = (3, 6, 7, 2)


def setup(cube):
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    return {"voice": Hero("voice", 260, 1300), "score": Score(), "xyz": np.asarray(cube.xyz, np.float32),
            "lane": cube.rng.random(len(cube.runs))[run].astype(np.float32), "corner": np.asarray(cube.corner_xyz),
            "lean": 0.0, "goal": 0.0, "push": 0.0, "yaw": 0.6, "side": 1.0, "rise": 0.0, "level": 0.95,
            "dose": 0.0, "pills": [[3, 1, 0.0, 0.0]], "bursts": [], "turn": 0, "swim": 0.0, "stumble": 0}


def downhill(s, at, up):
    """The neighbour that lies lowest as the room leans, or None at the bottom of the glass."""
    height = s["corner"] @ up
    ways = [at ^ 4, at ^ 2, at ^ 1]
    low = min(ways, key=lambda w: height[w])
    return low if height[low] < height[at] - 0.55 else None


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(pills=[[3, 1, 0.0, 0.0]], bursts=[], lean=0.3 * bool(s.drops), goal=0.0, push=0.0, dose=0.0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.45
    seeing = max(f.pad["double"].held, float(wild and (s.scene % 2 == 1 or s.drops >= 3)))

    # --- the room --------------------------------------------------------------
    st["swim"] += beats * way
    if s.drop or f.pad["spill"].pressed:
        st["side"] = -st["side"] if s.drops > 1 else 1.0
        st["goal"] = st["lean"] + st["side"] * 0.95
        st["push"] += st["side"] * 7.0
        st["stumble"] = 0
        st["pills"] = [[a, a ^ d, 0.1 * j, 0.0] for j, (a, d) in enumerate(((3, 2), (6, 4), (0, 1)))]
    elif wild and ear.beat and s.since > 1.5:
        st["goal"] += st["side"] * STAGGER[st["stumble"] % 4] * way
        st["stumble"] += 1
    if not wild:
        if len(st["pills"]) > 1:  # the turning stops, but the drink rests wherever it leans
            st["pills"] = st["pills"][:1]
        rest = 0.55 if s.drops else 0.0
        sway = (0.05 + 0.32 * st["dose"] * f.knob["dose"]) * np.sin(st["swim"] * np.pi / 4)
        near = np.round(st["lean"] / (2 * np.pi)) * 2 * np.pi
        st["goal"] = near + st["side"] * rest + sway * (1 + 0.7 * (s.drive < 0.5))
    stiff, slack = (3.4 if wild else 1.1) / s.span, 0.34
    for _ in range(2):
        st["push"] += (stiff**2 * (st["goal"] - st["lean"]) - 2 * slack * stiff * st["push"]) * dt / 2
        st["lean"] += st["push"] * dt / 2
    st["yaw"] += beats * way * (0.012 + 0.05 * storm * (s.drops >= 2))
    lean, yaw = st["lean"], st["yaw"]

    def upward(angle, turn=0.0):
        return np.array([np.sin(angle) * np.cos(yaw + turn), np.cos(angle), np.sin(angle) * np.sin(yaw + turn)], np.float32)

    up = upward(lean)
    high = st["xyz"] @ up
    sips = 0.95 - 0.22 * min(4, s.opened // 32)
    st["level"] += ((0.05 if wild or s.drops else sips) - st["level"]) * (1 - np.exp(-beats / 4))
    slosh = 0.05 * ear.thump * np.sin(3.1 * st["xyz"][:, 0] + 2.3 * st["xyz"][:, 2] + st["swim"] * 3)
    deep = st["level"] + slosh - high

    # --- the drink -------------------------------------------------------------
    under = deep > 0
    glow = under * np.clip(1 - deep / (0.75 + 0.75 * storm), 0, 1) ** 1.2
    rgb += c["caramel"] * (glow * alive * (0.36 + 0.34 * ear.thump * s.drive + 0.34 * storm))[:, None]
    rgb += c["foam"] * (np.clip(1.6 - np.abs(deep) / (0.06 + 0.05 * storm), 0, 1) * alive * (0.75 + 0.45 * storm))[:, None]
    # Rungs far down in the glass. They lean further than the drink does: that's the first sign.
    lines = st["xyz"] @ upward(lean * 1.7 + 0.25 * st["dose"], 0.5)
    rung = np.abs((lines + 0.1) % 0.62 - 0.31) < 0.03
    rgb += c["red"] * (rung * (deep > 0.45) * alive * (0.2 + 0.8 * ear.thump * s.drive) * (1 - 0.7 * storm))[:, None]
    # Fizz: single points going up each strip
    st["rise"] += beats * way * (0.35 + 0.3 * storm)
    bubble = (high * 0.55 - st["rise"] * (0.6 + 0.8 * st["lane"]) + 7 * st["lane"]) % 1.0 > 0.972
    rgb += c["foam"] * (bubble * under * (st["lane"] < 0.25 + 0.5 * ear.air) * alive * f.knob["fizz"] * 0.5)[:, None]
    if seeing > 0:
        wrong = st["xyz"] @ upward(lean + 0.75 + 0.2 * np.sin(st["swim"] * np.pi / 2), 0.5) - st["level"]
        ghost = np.clip(1.6 - np.abs(wrong) / 0.075, 0, 1) + 0.5 * (wrong < 0) * np.clip(1 + wrong / 0.7, 0, 1)
        rgb += c["double"] * (ghost * alive * seeing * (0.75 + 0.35 * ear.thump))[:, None]
    # Where a capsule dissolved, a shell of fizz opens out
    for b in st["bursts"]:
        b[1] += beats
        far = np.linalg.norm(st["xyz"] - st["corner"][b[0]], axis=1)
        ring = np.clip(1.5 - np.abs(far - 0.75 * b[1]) / 0.07, 0, 1) * np.clip(1 - b[1] / 3, 0, 1)
        rgb += c["pill"] * (ring * alive * 0.8)[:, None]
    st["bursts"] = [b for b in st["bursts"] if b[1] < 3]

    rgb *= (1 - 0.45 * h.shine) * s.light

    # --- the capsules ----------------------------------------------------------
    show = alive * s.hero_light
    for p in st["pills"]:
        p[3] += beats
        if p[3] < 0:
            continue
        if wild:
            speed = 0.35 + 1.0 * h.level + 0.5 * ear.thump
        else:
            speed = 0.035 + 0.34 * h.level * (h.held > 0.05)
        p[2] += speed * beats
        if p[2] >= 1:
            next_ = downhill(st, p[1], up)
            if next_ is not None:
                p[0], p[1], p[2] = p[1], next_, 0.0
            elif wild:
                p[2] = 1.0
            else:
                st["bursts"] = st["bursts"][-2:] + [[p[1], 0.0]]
                st["dose"] = min(1.0, st["dose"] + 0.2)
                st["turn"] += 1
                top = TOPS[st["turn"] % 4]
                p[:] = [top, downhill(st, top, up) or top ^ 2, 0.0, -1.0]
                continue
        idx, along = f.cube.route(p[0], p[1])
        behind = p[2] - along
        size = 0.12 * f.size
        body = np.abs(behind) < size
        lit = show * (0.72 + 0.5 * h.level)
        rgb[idx] *= 1 - (np.abs(behind) < size + 0.05)[:, None]  # a dark outline keeps it clear of the drink
        rgb[idx] += c["pill"] * (body * (behind < 0) * lit)[:, None]
        rgb[idx] += c["red"] * (body * (behind >= 0) * lit * 1.15)[:, None]
        trail = (behind > size + 0.05) * np.clip(1 - (behind - size) / 0.5, 0, 1)
        beads = (along * 9 + 5 * st["lane"][idx] + st["rise"] * 5) % 1.0 > 0.8
        rgb[idx] += c["pill"] * (trail * beads * show * 0.8 * f.knob["fizz"])[:, None]
    f.light("spill", c["foam"], 0.2 + 0.8 * storm)

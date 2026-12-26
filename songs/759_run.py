"""Hurdles in the dark. Low bars of sodium orange come up out of the back of the cube and rush down the floor
rails at the front, where a pale runner, one leg on each front post, clears them by less and less. The last ones
it clips, and the bar is left swinging. The growl of the bass throws pale streaks past overhead.
At the drop bars close in from the floor, the ceiling and both sides, and the runner tucks into a ball that tears round
the frame, punching a black gap in every bar it meets. In the second drop they also come from the side, and there are
two of them running. With no beat, the bars hang nearly still and each leap takes for ever.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Run", "artist": "Culprate", "bpm": 135, "seconds": 202}
SWATCHES = {"sodium": "#ff8c0a", "ember": "#c02c00", "pale": "#d4f2ff", "chill": "#2b6cff", "spark": "#fff0c0"}
KNOBS = {"hurdles": Knob(1.0, 0.3, 1.4), "runner": Knob(1.0, 0.3, 1.4)}
PADS = {"hurdle": Pad("fire", "sodium"), "tuck": Pad("hold", "pale")}
LOOP = (1, 0, 4, 5, 7, 6, 2, 3)  # the ball's way round: every corner once, down a long side every other edge
HEIGHTS = (0.42, 0.58, 0.48, 0.74)
FROM = (("floor",), ("roof",), ("left", "right"), ("floor", "roof"), ("left",), ("roof",), ("right",),
        ("floor", "roof", "left", "right"))


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / 1.33
    q = np.sort(np.abs(p), axis=1)
    return {"growl": Hero("bass", 60, 300), "score": Score(), "x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "xyz": np.asarray(cube.xyz, np.float32),
            "corner": np.asarray(cube.corner_xyz), "legs": [(cube.posts | cube.corners) & (p[:, 2] > 0.6) & (p[:, 0] * k > 0.6) for k in (-1, 1)],
            "rail": [(p[:, 1] > 0.6) & (p[:, 0] * k > 0.6) & (q[:, 1] > 0.6) for k in (-1, 1)],
            "bars": [], "sent": 0, "stride": 0.0, "wait": 0.0, "swing": None, "streaks": [], "ball": 0.0, "was": False, "thud": 0.0}


def arrive(t):
    return -1.05 + 2.02 * np.minimum(t, 1.0) ** 1.35


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["growl"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st["bars"].clear(), st["streaks"].clear()
        st.update(swing=None, wait=0.0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm = s.storm if s.drops else 0.0
    wild = storm > (0.35 if st["was"] else 0.5) or f.pad["tuck"].held
    if wild and not st["was"]:
        st["bars"].clear()
        st["swing"] = None
    st["was"] = wild
    running = s.drive > 0.4
    act = min(3, s.opened // 32) if not s.drops else 3

    # --- send the next bar -------------------------------------------------------
    st["wait"] += beats
    n = st["sent"]
    if wild:
        send = ear.beat or s.drop
        travel = 1.5
    elif running:
        send = ear.beat and (act >= 2 or ear.beats % 2 == 0)
        travel = 2.0
    else:
        send, travel = st["wait"] > 4 and f.energy > 0.03, 5.0
    if send or f.pad["hurdle"].pressed:
        st["wait"] = 0.0
        if wild:
            sides = FROM[7 if s.drop else n % 8]
            axis = 1 if s.drops >= 2 and n % 2 else 0
            size = 0.95
        else:
            sides = ("roof",) if act >= 3 and n % 4 == 3 else ("floor",)
            axis, size = 0, HEIGHTS[n % 4] * (1 + 0.14 * act)
        spare = 0.50 - 0.56 * (n % 12) / 11  # by less and less
        st["bars"] = st["bars"][-5:] + [[0.0, size, sides, axis, spare, travel, False]]
        st["sent"] += 1

    # --- the bars ------------------------------------------------------------------
    lift, duck = 0.0, 0.0
    light = alive * s.light * f.knob["hurdles"]
    for b in st["bars"]:
        b[0] += beats / b[5] * (way or 1)
        t, size, sides, axis, spare, travel, landed = b
        along, over = (x, z) if axis else (z, x)
        late = max(0.0, t - 1) * travel  # beats since it reached the front
        at = arrive(t)
        behind = at - along
        thick = 0.10 + 0.10 * min(t, 1)
        block = np.abs(behind) < thick
        smear = (behind > 0) * np.clip(1 - behind / (0.25 + 0.55 * min(t, 1) * (running or wild)), 0, 1) ** 1.5
        where = np.zeros(len(x), bool)
        for side in sides:
            if side == "floor":
                where |= y < size - 1
            elif side == "roof":
                where |= y > 1 - size
            else:
                where |= over * (1 if side == "right" else -1) > 1 - size
        fade = np.exp(-late / 0.28) if t > 1 else min(1.0, 0.35 + t)
        if fade > 0.02:
            rgb += c["sodium"] * (where * block * fade * light * 1.15)[:, None]
            rgb += c["ember"] * (where * smear * ~block * fade * light * 0.85)[:, None]
        if not wild:
            off = abs((t - 1) * travel) / (0.62 if running else 2.2)
            hop = max(0.0, 1 - off**2)
            if sides == ("floor",):
                lift = max(lift, hop * (size + max(spare, 0.0) + 0.22))
            else:
                duck = max(duck, hop)
            if t >= 1 and not landed:
                b[6] = True
                if spare < 0.10:
                    st["swing"] = [0.0, size - 1 if sides == ("floor",) else 1 - size]
    st["bars"] = [b for b in st["bars"] if b[0] < 1 + 1.4 / b[5]]
    if st["swing"]:  # a clipped bar rocks on the front posts, one end up as the other goes down
        w = st["swing"]
        w[0] += beats
        left = np.exp(-w[0] / 1.6)
        tip = w[1] + x * 0.42 * left * np.sin(w[0] * np.pi * 1.5)
        rgb += c["spark"] * ((np.abs(y - tip) < 0.075) * (z > 0.6) * (np.abs(x) > 0.6) * left * light * (left > 0.1))[:, None]
        if w[0] > 3.5:
            st["swing"] = None

    # --- what rushes past overhead: one streak for each growl ----------------------------
    if h.note:
        st["streaks"] = st["streaks"][-3:] + [[0.0, len(st["streaks"]) % 2 if wild else st["sent"] % 2, 0.35 + 0.6 * h.pitch]]
    for k in st["streaks"]:
        k[0] += beats / (0.9 if running or wild else 2.5)
        gone = (1.1 - 2.9 * k[0]) - z  # from the front to the back
        dash = (gone < 0) & (gone > -k[2])
        if not wild:
            rgb += c["chill"] * (dash * st["rail"][k[1]] * alive * s.hero_light * (0.55 + 0.6 * h.level))[:, None]
    st["streaks"] = [k for k in st["streaks"] if k[0] < 1.1]

    show = alive * s.hero_light * f.knob["runner"]
    if not wild:
        # --- the runner --------------------------------------------------------------
        st["stride"] += beats * way * (1.0 if running else 0.25)
        ground = -0.70
        for j, leg in enumerate(st["legs"]):
            step = max(0.0, np.sin(np.pi * (2 * st["stride"] + j))) * 0.20 * (1 - min(1, 3 * lift))
            mid = ground + step + lift - 0.12 * duck
            tall = 0.20 * (1 - 0.45 * duck) * f.size
            body = leg & (np.abs(y - mid) < tall)
            rgb[leg & (np.abs(y - mid) < tall + 0.07)] = 0
            rgb += c["pale"] * (body * show * (0.85 + 0.3 * h.level))[:, None]
            air = leg & (y < mid - tall) & (y > mid - tall - 0.9 * lift)  # what it leaves under it as it leaps
            rgb += c["chill"] * (air * lift * show * 0.45)[:, None]
    else:
        # --- tucked into a ball ---------------------------------------------------------
        if s.drop:
            st["ball"] = 0.0
        st["ball"] += beats * way * (1.0 + 1.0 * h.level + 0.4 * ear.thump)
        for j in range(2 if s.drops >= 2 else 1):
            pos = (st["ball"] + 4 * j) % 8
            for back in (2, 1, 0):  # the streak first, then the ball itself
                leg = int(np.floor(pos)) - back
                a, b = LOOP[leg % 8], LOOP[(leg + 1) % 8]
                idx, along = f.cube.route(a, b)
                far = (pos % 1.0) + back - along
                tail = (far > 0) * np.clip(1 - far / (0.8 + 0.7 * h.level), 0, 1)
                rgb[idx] *= (1 - 0.9 * (tail > 0))[:, None]
                rgb[idx] += c["chill"] * (tail**1.3 * show * 1.1)[:, None]
            leg = int(np.floor(pos))
            a, b = st["corner"][LOOP[leg % 8]], st["corner"][LOOP[(leg + 1) % 8]]
            gap = np.linalg.norm(st["xyz"] - (a + (b - a) * (pos % 1.0)), axis=1)
            size = (0.36 + 0.14 * h.level) * f.size
            rgb[(gap > size) & (gap < size + 0.30)] = 0  # the gap it goes through
            rgb[gap <= size] = c["pale"] * show * 1.1
    f.light("hurdle", c["sodium"], 0.3 + 0.7 * ear.thump)

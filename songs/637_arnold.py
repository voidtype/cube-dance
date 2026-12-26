"""A bodybuilder's set on a sunset-pink stage. The hero is a chrome barbell: one whole rail for the bar and
a fat disc of plates on each end. Every note heaves it one notch up the posts, it sags between notes,
and near the top it shakes until it locks out and the whole top rail lights up. Another plate goes on each act.
The drop slams it to the floor: the discs bounce at both ends and the shock runs away round the floor.
After that the set goes on: heavy slams, alternating dumbbells on opposite sides, the bar passed round the
four sides, and a double-biceps pose where muscles swell on two top corners. The second drop has two
barbells crossing on one post. In a breakdown the striped sun sets behind and the bar lies on the floor, breathing."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Arnold", "artist": "Luke Million", "bpm": 109.39, "seconds": 249}
SWATCHES = {"chrome": "#e4eeff", "pink": "#ff2f7d", "sun": "#ff7416", "teal": "#00cfc4", "gold": "#ffb800",
            "red": "#ff1d24", "blue": "#1b4dff"}
KNOBS = {"stage": Knob(1.0, 0, 1.5)}
PADS = {"slam": Pad("fire", "chrome")}
PLATES = ("red", "gold", "blue", "teal")


def setup(cube):
    g = Place(cube)
    x, y, z = g.x.astype(np.float32), g.up.astype(np.float32), g.z.astype(np.float32)
    faces = []
    for deep, along in ((z, x), (x, z), (-z, x), (-x, z)):  # four sides to lift on
        back = (1 - deep) / 2                         # 0 on this side, 1 on the far one
        end = np.clip((1 - np.abs(along)) / 2, 0, 1)  # 0 at the ends of the bar, 0.5 in the middle
        near = np.flatnonzero((back < 0.44) & (end < 0.12))
        rail = np.flatnonzero((back < 0.13) & (end > 0.10) & ((y < 0.13) | (y > 0.87)))
        faces.append((near, y[near], back[near], rail, y[rail], along[rail]))
    muscle = [np.linalg.norm(cube.xyz - cube.corner_xyz[i], axis=1).astype(np.float32) for i in (2, 7, 3, 6)]
    return {"hero": Hero("stab", 330, 1600), "score": Score(), "at": g, "y": y, "faces": faces, "muscle": muscle,
            "floor": (y < 0.13) & ~(g.post), "rail_far": np.abs(g.arm).astype(np.float32),
            "h": 0.0, "speed": 0.0, "lock": 0.0, "rest": 0.0, "hit": 9.0, "clock": 0.0, "side": 0,
            "other": 0.0, "glint": 0.0, "shine": 0.0, "flex": 0.0, "sun": 0.0, "arm": 0}


def barbell(rgb, st, c, face, h, plates, power, glint):
    """The bar is the rail it touches. Its plates are round, so on the floor they spread along the sides too."""
    near, y, back, rail, ry, along = st["faces"][face]
    r = np.hypot(y - h, back)
    size = 0.105 + 0.075 * plates
    hub = np.clip((0.055 - r) * 60, 0, 1)
    rgb[near] += c["chrome"] * (hub * 1.25 * power)[:, None]
    for i in range(plates):
        a = 0.08 + 0.075 * i
        ring = np.clip((r - a) * 70, 0, 1) * np.clip((a + 0.06 - r) * 70, 0, 1)
        rgb[near] += c[PLATES[i]] * (ring * 1.05 * power)[:, None]
    rim = np.clip(1 - np.abs(r - size) * 70, 0, 1)
    rgb[near] += c["chrome"] * (rim * 0.9 * power)[:, None]
    held = np.clip((0.17 - np.abs(ry - h)) * 14, 0, 1)
    if held.any():
        shine = 0.45 + 0.9 * np.clip(1 - np.abs(along - glint) * 4, 0, 1)
        rgb[rail] += c["chrome"] * (held * shine * power)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, y = st["hero"], st["at"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(h=0.0, speed=0.0, lock=0.0, rest=0.0, hit=9.0, other=0.0, flex=0.0, sun=0.0, side=0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["hit"] += beats
    if h.note:
        st["shine"] = 1.0
        st["arm"] ^= 1
    st["shine"] *= np.exp(-beats / 0.6)
    st["glint"] = (st["glint"] + (-1 if f.reverse else 1) * beats * (0.25 + 1.6 * st["shine"]) + 1.3) % 2.6 - 1.3
    act = s.opened // 32
    raging = s.storm > 0.5
    plates = int(min(3, 1 + act)) if s.drops == 0 else 4 if s.scene % 2 == 0 else 3
    scene = -1 if not raging else (s.scene + 2 * (s.drops > 1)) % 4
    slam = s.drop or f.pad["slam"].pressed
    calm = s.calm > 3

    # --- the lift ----------------------------------------------------------------------
    if slam:
        st.update(h=1.0, speed=-1.5, lock=0.0, rest=0.0)
        st["side"] = 0
    if st["speed"] < 0:  # falling: it speeds up, then bounces
        st["speed"] -= 9 * beats
        st["h"] += st["speed"] * beats
        if st["h"] <= 0:
            st["h"], st["hit"], st["speed"], st["rest"] = 0.0, 0.0, 0.0, 1.4
            if scene == 2 or not raging:
                st["side"] = (st["side"] + 1) % 4 if scene == 2 else 0
    elif st["lock"] > 0:  # locked out, shaking
        st["lock"] -= beats
        st["h"] = 1.0
        if st["lock"] <= 0:
            st["speed"] = -0.01
    elif st["rest"] > 0:
        st["rest"] -= beats
    elif calm:
        st["h"] *= np.exp(-beats / 2)
    else:
        heave = 0.17 if raging else 0.13
        st["other"] += heave * h.note + 0.09 * ear.beat  # effort waiting to be used
        step = st["other"] * (1 - np.exp(-beats / 0.12))
        st["other"] -= step
        st["h"] = max(0.0, st["h"] + step - 0.05 * beats)
        if st["h"] >= 0.97:
            st["lock"], st["other"] = 2.0, 0.0
    strain = np.clip((st["h"] - 0.55) / 0.4, 0, 1)
    shake = 0.022 * strain * np.sin(st["clock"] * TAU * 5.3) * (st["speed"] >= 0)
    hop = 0.20 * np.exp(-st["hit"] / 0.8) * abs(np.sin(st["hit"] * TAU * 0.9)) if st["hit"] < 4 else 0.0

    # --- the stage and the sun behind it ----------------------------------------------------
    st["sun"] += ((1.0 if calm else 0.0) - st["sun"]) * (1 - np.exp(-beats / 6))
    k = f.knob["stage"] * alive
    away = g.quarter == (2 if st["side"] in (0, 1) else 0)  # the post furthest from the bar
    slats = ((y * 9 + st["clock"] / 8) % 1.0) > 0.25 + 0.6 * (1 - y)
    height = 0.30 + 0.62 * st["sun"]
    disc = (y < height) & slats & (away | (st["sun"] > 0.3) & (g.quarter % 2 == 1) & (y < height - 0.25))
    tone = c["pink"] * (1 - y[:, None]) + c["sun"] * y[:, None]
    rgb += tone * (disc * (0.38 + 0.25 * st["sun"]) * k * g.post)[:, None]
    # The shock: two bright ends of light run off along the floor from the slam
    gone = st["hit"]
    if gone < 3:
        d = (g.z, g.x, -g.z, -g.x)[st["side"]]
        reach = (1 - d) / 2
        wave = np.clip(1 - np.abs(reach - gone * 0.55) * 9, 0, 1) * (y < 0.13)
        rgb += c["pink"] * (wave * 1.3 * np.exp(-gone / 1.6))[:, None]
        dust = np.clip(((0.62 if raging else 0.3) * np.exp(-gone / 1.1) * (0.4 + 0.6 * g.lane) - y) * 25, 0, 1) * g.post
        rgb += c["sun"] * (dust * 1.0 * np.exp(-gone / 1.3))[:, None]
    pulse = 0.10 + 0.30 * ear.thump * s.drive + s.storm * (0.12 + 0.25 * ear.thump) + 0.9 * np.exp(-gone / 1.2) * raging
    rgb += c["pink"] * (st["floor"] * pulse * k * np.where(st["rail_far"] < 0.5, 1.0, 0.15 + 0.85 * np.exp(-gone / 2)))[:, None]

    # The pose: two biceps swell on opposite top corners, and swap arms on the notes
    st["flex"] += ((0.35 + 0.65 * h.level if scene == 3 else 0.0) - st["flex"]) * (1 - np.exp(-beats / 0.15))
    if st["flex"] > 0.03:
        for i in range(4):
            if i // 2 != ear.beats // 4 % 2:
                continue
            size = st["flex"] * (1.25 if i % 2 == st["arm"] else 0.75)
            d = st["muscle"][i]
            fibre = 0.35 + 0.65 * (np.sin(d * 26 - st["clock"] * 1.5) > -0.1)
            rgb += (c["sun"] * 0.7 + c["pink"] * 0.3) * (np.clip((size - d) * 20, 0, 1) * fibre)[:, None]
            rgb += c["chrome"] * np.clip(1 - np.abs(d - size) * 18, 0, 1)[:, None]
    rgb *= s.light

    # --- the barbell, last ---------------------------------------------------------------
    power = (0.62 + 0.38 * st["shine"]) * max(alive, 0.3) * s.hero_light
    if calm:
        power *= 0.75 + 0.25 * np.sin(st["clock"] * TAU / 8)
    at = st["h"] + shake + hop
    if scene == 1:  # one arm up while the other comes down, on opposite sides
        barbell(rgb, st, c, 0, at, 2, power, st["glint"])
        barbell(rgb, st, c, 2, 1 - at, 2, power, -st["glint"])
    elif scene == 3:
        barbell(rgb, st, c, 0, hop, plates, power * 0.6, st["glint"])
    else:
        barbell(rgb, st, c, st["side"], at, plates, power, st["glint"])
        if scene == 0:  # a training partner slams the same weight on the far side
            barbell(rgb, st, c, 2, at, plates, power, -st["glint"])
        if s.drops > 1 and scene == 2:
            barbell(rgb, st, c, (st["side"] + 1) % 4, 1 - at, 2, power, -st["glint"])
    f.light("slam", c["chrome"], 0.3 + 0.7 * st["h"])

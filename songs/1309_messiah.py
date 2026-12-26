"""One post stands dead straight in bone white and everything else bows to it.

Three uprights are rust-black rods. Each growl of the bass bends them from the waist: the top half
leaves its post and slides along the roof towards the white one, dragging an ember stain behind it.
In the long intro the white one never moves. At the drop it goes out and the bowed rods snap upright
in one blow. From then on the white turns up inside each of them in turn, a bar apiece, and the others
must turn and bow the other way. Kicks run along the floor from its foot, snares whip the rods straight.
Later acts have two whites at once, rods that writhe like rope, and rods that fold at both ends. Eight
bars in it all turns inside out: the rods are bone, and what they bow to is a black post in embers. The
second drop starts that way round.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Messiah", "artist": "Konflict", "bpm": 174.96, "seconds": 466}
SWATCHES = {"bone": "#fff0d8", "rust": "#c22c06", "ember": "#ff5a12", "dried": "#5a0c04"}

H = 1.3
POSTS = np.array([[-H, H], [H, H], [H, -H], [-H, -H]], np.float32)  # front left, front right, then the back
TURNS = (0, 1, 0, 2, 1, 0, 1, 3)  # where the white turns up, bar by bar: mostly in front


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "x": x, "z": z,
        "y01": np.clip((y + H) / (2 * H), 0, 1), "waist": np.clip(((y + H) / (2 * H) - 0.38) / 0.62, 0, 1) ** 1.4,
        "ankle": np.clip((0.62 - (y + H) / (2 * H)) / 0.62, 0, 1) ** 1.4,
        # sideways distances from every light to every post
        "dx": [x - p[0] for p in POSTS], "dz": [z - p[1] for p in POSTS],
        "roof": np.clip((y - 1.0) * 12, 0, 1), "floor": np.clip((-1.0 - y) * 12, 0, 1),
        "bend": np.zeros(4), "speed": np.zeros(4), "way": np.tile([1.0, 0.0], (4, 1)),
        "white": np.array([0.0, 1.0, 0.0, 0.0]), "beat": 0.0, "kick": 9.0, "snare": 9.0, "slam": 9.0, "sway": 0.0,
    }


def chosen(st, s, act):
    """Which posts are white now."""
    if not s.drops and s.storm < 0.5:
        return (1,)
    if s.since < 4:
        return ()  # it has gone out
    bar = int(st["beat"] // 4)
    if act == 1:
        return ((0, 2), (1, 3))[bar % 2]
    if act == 2:
        return (int(st["beat"] // 2) % 2,)
    if act == 3:
        return ((0, 1), (0,), (0, 1), (1,))[bar % 4]
    return (TURNS[bar % len(TURNS)],)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["bend"][:] = st["speed"][:] = 0
        st["kick"] = st["snare"] = st["slam"] = 9.0
    if s.drop:
        st["beat"], st["slam"] = 0.0, 0.0
        st["white"][:] = 0
    st["beat"] += beats
    st["sway"] += beats * (0.05 + 0.10 * s.drive)
    st["slam"] += beats
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap and st["snare"] > 0.8 else st["snare"] + beats
    alive = min(1.0, 4 * f.energy)
    drive = s.drive
    act = int(st["beat"] // 32) % 4 if drive > 0.5 else 0
    inverse = s.drops > 0 and drive > 0.5 and (act == 1) != (s.drops % 2 == 0)
    who = chosen(st, s, act)
    y, x, z = st["y01"], st["x"], st["z"]

    # --- how far each rod is bent ------------------------------------------------
    whip = np.exp(-st["snare"] / 0.30) * drive
    growl = h.level * (0.6 + 0.4 * h.pitch)
    fresh = np.exp(-st["slam"] / 1.2)
    for i in range(4):
        is_white = i in who
        st["white"][i] += (is_white - st["white"][i]) * (1 - np.exp(-beats / 0.16))
        slow = 0.42 + 0.30 * np.sin(6.283 * (st["sway"] + 0.21 * i))
        goal = (1 - drive) * (slow + 0.35 * growl) + drive * (0.20 + 0.95 * growl) * (1 - whip)
        goal = 0.0 if is_white else goal * (1 - fresh)
        stiff = 26.0 if drive > 0.5 else 5.0  # a spring, so it overshoots when it snaps up
        pull = np.clip((goal - st["bend"][i]) * stiff - st["speed"][i] * 1.3 * np.sqrt(stiff), -80, 80)
        step = min(beats, 0.12)
        st["speed"][i] += pull * step
        st["bend"][i] = np.clip(st["bend"][i] + st["speed"][i] * step, -0.25, 1.15)
        if who and not is_white:  # bow along the roof, towards the nearest white
            to = min((POSTS[j] - POSTS[i] for j in who), key=lambda v: abs(v).sum())
            aim = np.array([np.sign(to[0]), 0.0]) if abs(to[0]) > 0.1 else np.array([0.0, np.sign(to[1])])
            st["way"][i] += (aim - st["way"][i]) * (1 - np.exp(-beats / 0.25))

    # --- the rods -------------------------------------------------------------------
    rod, stain, hot = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
    white = np.zeros(len(y), np.float32)
    curve = st["waist"] + st["ankle"] if act == 3 and drive > 0.5 else st["waist"]
    thick = 0.30 + 0.05 * drive
    for i in range(4):
        dx, dz = st["dx"][i], st["dz"][i]
        w, ax, az = float(st["white"][i]), float(st["way"][i][0]), float(st["way"][i][1])
        if w < 0.98:
            u, v = dx * ax + dz * az, np.abs(dx * az - dz * ax)
            off = 1.75 * float(st["bend"][i]) * curve
            if act == 2 and drive > 0.5:  # rope
                off = off + 0.42 * h.level * np.sin(9 * y - 6.283 * st["beat"] / 2 + i)
            side = v < thick
            here = side * np.clip((thick - np.abs(u - off)) * 14, 0, 1)
            swept = side * (u > np.minimum(off, 0) - 0.2) * (u < np.maximum(off, 0)) * (np.abs(off) > 0.12)
            np.maximum(rod, here * (1 - w), out=rod)
            np.maximum(stain, swept * (1 - w), out=stain)
            # a glowing hinge at the waist and a hot head where it reaches the roof
            bent = min(1.0, abs(st["bend"][i]) * 1.6)
            np.maximum(hot, here * bent * (1 - w) * np.maximum(np.clip(1 - np.abs(y - 0.45) * 7, 0, 1), st["roof"]), out=hot)
        if w > 0.02:  # drawn up from the foot
            near = np.clip((0.33 - np.maximum(np.abs(dx), np.abs(dz))) * 14, 0, 1)
            np.maximum(white, near * np.clip((1.15 * w - y) * 12, 0, 1), out=white)

    punch = np.exp(-st["kick"] / 0.35) * drive
    # rust-black below the waist, until a kick climbs up from the foot
    climb = np.clip((0.12 + 0.9 * st["kick"] - y) * 10, 0, 1) * punch
    legs = np.clip((y - 0.36) * 9, 0, 1)
    if act == 3 and drive > 0.5:
        legs = np.maximum(legs, np.clip((0.2 - y) * 9, 0, 1))
    rod = rod * np.maximum(np.maximum(legs, climb), max(0.10, fresh))
    rods = alive * (0.42 + 0.20 * growl + 0.38 * drive * (0.4 * punch + 0.6 * whip) + 0.5 * fresh)
    if inverse:
        rgb += c["bone"] * (rod * rods * 0.85)[:, None] + c["rust"] * (stain * 0.13 * alive)[:, None]
    else:
        rgb += c["rust"] * (rod * (rods + 0.15))[:, None] + c["dried"] * (stain * (0.20 + 0.12 * growl) * alive)[:, None]
        rgb += c["ember"] * (hot * (0.35 + 0.65 * growl) * alive)[:, None]

    # --- the floor: a kick runs out from the white one's foot, both ways ----------------
    if drive > 0.3 and st["kick"] < 1.6:
        foot = POSTS[who[0]] if who else np.array([0.0, H])
        reach = np.abs(x - foot[0]) + np.abs(z - foot[1])
        front = 0.5 + 5.0 * st["kick"]
        run = (reach < front) * (reach > front - 1.7) * st["floor"]
        rgb += c["ember"] * (run * drive * np.exp(-st["kick"] / 0.9) * 0.9)[:, None]
    # --- the snare: the front of the roof is struck from the middle outwards --------------
    if whip > 0.03:
        struck = st["roof"] * (np.abs(x) < 0.45 + 3.0 * st["snare"]) * (z > 0.9)
        rgb += (c["bone"] if inverse else c["ember"]) * (struck * whip * 0.9)[:, None]
    # --- the drop: a blow from the floor up through all four, no white anywhere -------------
    if st["slam"] < 4:
        level = st["slam"] * 0.9
        rgb += c["ember"] * (np.clip((level - y) * 10, 0, 1) * (rod + 0.45 * (z > 0.9)) * np.exp(-st["slam"] / 2.5) * 0.9)[:, None]

    rgb *= s.light
    # --- the straight one, last ------------------------------------------------------------
    rgb *= (1 - white)[:, None]
    if inverse:
        rim = white * (0.35 + 0.65 * (np.abs(y * 9 - 4 * st["beat"]) % 1.0 < 0.22))
        rgb += c["ember"] * (rim * alive * s.hero_light * 0.9)[:, None]
    else:
        rgb += c["bone"] * (white * alive * s.hero_light * (0.92 + 0.08 * punch))[:, None]

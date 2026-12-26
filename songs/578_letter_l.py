"""A capital L with dancer's legs. One post and one floor edge in hot violet, hinged at the
corner: on the disco strings the floor leg kicks up and its foot flies up the far post, and
every four beats the letter steps round to the next corner. A second L in tangerine turns up
to shadow it upside down. The chorus gives it three tangerine partners. They clack into a
square on one side of the cube, always a hand's width from fitting, and spring apart onto
other corners; then they line up on the four posts and kick in turn like a chorus line.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Little L", "artist": "Jamiroquai", "bpm": 121.94, "seconds": 295}
SWATCHES = {"violet": "#a012ff", "tangerine": "#ff6408", "cream": "#ffe2b8", "plum": "#3a0070"}
ROUND = (5, 4, 0, 1)  # the floor corners in walking order


def setup(cube):
    # corner bits: 4 is x, 2 is up, 1 is z
    return {"hero": Hero("stab", 420, 1900), "score": Score(), "at": Place(cube),
            "pose": [(5, 2, 1)] * 4, "old": [(5, 2, 1)] * 4, "age": [9.0] * 4, "leg": np.zeros(4), "to": np.zeros(4),
            "beat": 0, "since": 0.0, "turn": 0, "kick": 9.0, "clack": 9.0}


def spring(x):
    """Shoots out, goes a little too far and settles."""
    return 1 - np.exp(-x / 0.13) * np.cos(7 * x) if x < 1.5 else 1.0


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["beat"], st["leg"][:], st["to"][:] = 0, 0, 0
    st["clack"] += beats
    st["since"] += beats
    party = s.storm > 0.6 and s.drops > 0
    if s.drop:
        st["beat"] = -1
    new = ear.beat
    if new:
        st["beat"] += 1
        st["since"] = 0.0
    n = max(0, st["beat"])
    lone = s.drive < 0.4                      # nobody else on the floor
    act = 0 if lone else (0, 1, 2, 1, 3, 2)[(s.opened // 32) % 6]
    scene = (0, 1, 0, 2)[int(s.scene) % 4] if party else -1

    def go(i, pose):
        if pose != st["pose"][i]:
            st["old"][i], st["pose"][i], st["age"][i] = st["pose"][i], pose, 0.0

    def dance(i, amount):
        st["to"][i] = max(st["to"][i], amount)

    # --- the steps ------------------------------------------------------------
    size, stiff = [1.0, 0.0, 0.0, 0.0], False
    if not party:
        k = 0 if act == 0 else (n // 4) % 4
        a, b = ROUND[k], ROUND[(k + 1) % 4]
        if act == 3:                          # standing on its head
            go(0, (a ^ 2, 2, a ^ b))
        else:
            go(0, (a, 2, a ^ b))
        if act >= 2:                          # the first partner, opposite and the other way up
            go(1, ((st["pose"][0][0] ^ 7), 2, a ^ b))
            size[1] = 0.62
        if h.note:
            dance(0, 0.45 + 0.55 * h.level)
            st["kick"] = 0.0
        if act >= 2 and new and n % 4 == 2:
            dance(1, 0.8)
    elif scene == 1:                          # a chorus line: one on each post, kicking in turn
        size = [0.80] * 4
        flip = n // 16 % 2
        for i in range(4):
            a, b = ROUND[i], ROUND[(i + (1 if flip == 0 else 3)) % 4]
            go(i, (a, 2, a ^ b))
        if new:
            dance(n % 4, 1.0)
        if h.note:
            dance((n + 2) % 4, 0.6)
    else:                                     # nearly a square
        fixed = (4, 1, 2, 4, 1, 2)[(n // 8) % 6]
        side = fixed * ((n // 8 + 1) % 2)
        arms = [v for v in (4, 2, 1) if v != fixed]
        inside = n % 8
        size = [0.44] * 4
        close = inside in (0, 1, 4, 5) if scene == 2 else inside < 4
        for i in range(4):
            at = side ^ (arms[0] * (i & 1)) ^ (arms[1] * (i >> 1))
            if close:
                go(i, (at, arms[0], arms[1]))
            else:                             # every one off to its own corner, elbows out
                hop = (fixed, 0, fixed, 0)[(i + inside // 2) % 4]
                go(i, (at ^ hop ^ arms[inside // 2 % 2], fixed, arms[(i + inside) % 2 if inside % 2 == 0 else (i + inside - 1) % 2]))
        stiff = close
        if close and new and inside in (0, 4) or s.drop:
            st["clack"] = 0.0
        if h.note and not close:
            dance(int(n * 3 + h.pitch * 4) % 4, 0.9)

    # --- draw them ---------------------------------------------------------------
    fall = np.exp(-beats / 0.50)
    st["leg"] += (st["to"] - st["leg"]) * (1 - np.exp(-beats / 0.09))
    st["to"] *= fall
    clap = max(0.0, 1 - st["clack"] / 0.9)
    pulse = (0.72 if party else 0.52) + 0.35 * ear.thump
    light = np.zeros((cube.n, 2), np.float32)  # violet, tangerine

    def arm(i, start, bit, long, power):
        if long <= 0.01:
            return
        idx, u = cube.route(start, start ^ bit)
        who = 0 if i == 0 else 1
        light[idx, who] = np.maximum(light[idx, who], np.clip((long - u) * 26, 0, 1) * power)

    for i in range(4):
        st["age"][i] += beats
        if size[i] <= 0:
            continue
        age = st["age"][i]
        long, (k, up, out) = size[i] * spring(age), st["pose"][i]
        if age < 0.35:
            was, x, y = st["old"][i]
            arm(i, was, x, size[i] * (1 - age / 0.35), 0.5)
            arm(i, was, y, size[i] * (1 - age / 0.35), 0.5)
        leg = 0.0 if stiff else float(st["leg"][i])
        power = pulse + 0.35 * leg + 0.5 * clap * stiff
        arm(i, k, up, long * (1 - 0.12 * leg), power)
        # the kicking leg: it lifts off its edge, and the foot goes up the far post
        arm(i, k, out, long * (1 - 0.72 * leg), power * (1 - 0.3 * leg))
        if leg > 0.05:
            idx, u = cube.route(k ^ out, k ^ out ^ up)
            foot = np.clip((0.12 + 0.05 * leg - np.abs(u - 0.92 * leg)) * 26, 0, 1)
            who = 0 if i == 0 else 1
            light[idx, who] = np.maximum(light[idx, who], foot * min(1.0, 3 * leg) * 1.2)
    np.minimum(light, 1, out=light)
    rgb += c["violet"] * (light[:, 0] * alive * 1.15)[:, None]
    rgb += c["tangerine"] * (light[:, 1] * (1 - np.minimum(light[:, 0], 1)) * alive)[:, None]

    # The clack: a cream spark in the four gaps that will never close
    if party and stiff and clap > 0:
        for i in range(4):
            k, x, y = st["pose"][i]
            for bit in (x, y):
                idx, u = cube.route(k, k ^ bit)
                rgb[idx] += c["cream"] * (np.clip((0.055 - np.abs(u - 0.5)) * 40, 0, 1) * clap**2 * alive * 0.6)[:, None]
    # Claps glint on the hinge of whoever is dancing
    hinge = cube.corner[st["pose"][0][0]]
    rgb[hinge] += c["cream"] * (0.45 * ear.crack * alive * (0.3 + 0.7 * s.drive))
    rgb *= (s.light + s.hero_light) / 2

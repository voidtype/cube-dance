"""Paris torn up by its own dance floor. Two blunt white soles hammer the bottom of the frame, left and right,
toe and heel, a stamp for every kick. Each stamp jolts a grey cobble loose: it skids along the floor and hops up
a post onto a lopsided barricade. When the full gabber lands a red flare is lobbed over the top of the frame, the
barricade shoots up and stamps back, every other stone jumping in turn, and smoke-pink light leaks through the
joints and drifts off along the top. In the quiet one sodium street lamp is left over a wall that crumbles.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "FNoize_vs_System_Overload_-_Gabbers_in_Pariz[www.MP3Fiber.com]", "artist": "", "bpm": 200.22,
        "seconds": 257}
SWATCHES = {"granite": "#7f95b8", "sole": "#f6f8ff", "sodium": "#ff8c12", "flare": "#ff1206", "smoke": "#ff3f94"}
ROWS = 9
TALL = np.array([0.62, 0.40, 0.45, 0.56])  # how high each post is piled: front left, front right, back left, back right


def setup(cube):
    g = Place(cube)
    face = np.where(np.abs(g.z) > 0.68, g.x, g.z)
    post = (np.abs(g.x) > 0.68) & (np.abs(g.z) > 0.68)
    column = (np.abs(g.x) > 0.86).astype(int) + (np.abs(g.z) > 0.86)
    course = (g.y + 1) / 2 * ROWS + 0.5 * (column % 2)     # laid like bricks, half a stone out of step
    along = (face + 1) / 2 * 11 + 0.5 * (g.y > -0.86)
    return {"hero": Hero("drums"), "score": Score(fade=False), "at": g, "face": face, "post": post,
            "pile_of": (g.x > 0) + 2 * (g.z < 0), "column": column, "course": course,
            "floor": (g.y < -0.7) & ~post, "ground": g.y < -0.7, "roof": g.y > 0.72, "along": along,
            "cobble": along % 1 > 0.22, "tone": cube.rng.random(64)[(along.astype(int) * 7 + column) % 64],
            "sky": np.flatnonzero((g.z > 0.4) & (g.y > 0)), "fast": 0.0, "slow": 0.0, "full": 0.3, "since": 99.0, "power": 0.5, "heavy": 0.0,
            "stamps": 0, "gap": 9.0, "feet": np.zeros(4), "stones": [], "height": np.full(4, 0.12), "jump": 0.0,
            "drift": 0.0, "fly": 0.0, "slams": 0, "pops": [], "swing": 0.0}


def weigh(f, m, span):
    """How heavy the music is next to the heaviest so far, and whether it just slammed back in."""
    dt, wave = f.dt, f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) > 32 else 0.3 * f.energy
    m["fast"] += (loud - m["fast"]) * (1 - np.exp(-dt / 0.2))
    m["slow"] += (loud - m["slow"]) * (1 - np.exp(-dt / 3.0))
    m["full"] = max(m["full"] * np.exp(-dt / 200), m["slow"], 1e-3)
    m["since"] += dt / span
    now = float(np.clip(m["fast"] / m["full"], 0, 1.1))
    m["power"] += (now - m["power"]) * (1 - np.exp(-dt / (0.08 if now > m["power"] else 0.5)))
    return m["fast"] > 1.28 * m["slow"] and now > 0.8 and m["since"] > 32


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    g = m["at"]
    s = m["score"].follow(f, m["hero"])
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["stones"].clear(), m["pops"].clear()
        m.update(since=99.0, slow=m["fast"])
    slam = weigh(f, m, s.span) and (ear.kick or ear.beat) or s.drop
    alive = min(1.0, 4 * f.energy)
    p = float(np.clip((m["power"] - 0.5) / 0.45, 0, 1))
    m["heavy"] += (p - m["heavy"]) * (1 - np.exp(-beats / (0.6 if p > m["heavy"] else 4)))
    heavy = m["heavy"]
    if slam:
        m["slams"] += 1
        m["since"] = m["fly"] = 0.0

    # --- a kick is a stamp, and a stamp knocks a stone loose ------------------------------------
    m["gap"] += beats
    m["feet"] *= np.exp(-beats / 0.45)
    m["jump"] *= np.exp(-beats / 0.4)
    if (ear.kick or ear.beat) and m["gap"] > 0.6 and alive > 0.2:
        m["gap"] = 0.0
        n = m["stamps"] = m["stamps"] + 1
        foot = n % 2
        m["feet"][foot * 2 + (n // 4) % 2] = 1.0  # two toes, then two heels
        m["jump"] = 1.0
        back = 2 * (n // 2 % 2)
        m["stones"] = m["stones"][-5:] + [[0.0, foot, foot + back]]
        m["height"][foot + back] += 0.035
    goal = TALL * (0.45 + 0.55 * heavy)
    m["height"] += (np.minimum(m["height"], goal) - m["height"]) * (1 - np.exp(-beats / 6))
    if m["since"] < 3:  # the wall shoots up as the flare goes over
        m["height"] += (goal - m["height"]) * (1 - np.exp(-beats / 0.5))

    # --- the barricade: stones on the posts, taking turns to jump --------------------------------
    top = m["height"][m["pile_of"]]
    course = m["course"] - 0.55 * m["jump"] * heavy * ((m["column"] + m["stamps"]) % 2)
    row, joint = course.astype(int), course % 1 < 0.17
    wall = m["post"] & (course / ROWS < top)
    turn = (row + m["column"] + m["stamps"]) % 2 == 0
    stone = wall & ~joint
    rgb += c["granite"] * (stone * np.where(turn, 0.24 + (0.30 + 0.45 * m["jump"]) * heavy, 0.085) * alive)[:, None]
    leak = heavy * (0.45 + 0.55 * ear.rumble) * alive
    rgb += c["smoke"] * ((wall & joint) * leak)[:, None]

    # --- cobbles across the floor --------------------------------------------------------------
    rgb += c["granite"] * ((m["floor"] & m["cobble"]) * (0.05 + 0.17 * (m["tone"] > 0.62)) * alive)[:, None]

    # --- the street lamp, swinging, until the flare outshines it -----------------------------------
    m["swing"] += beats / 16
    lamp = 0.22 * np.sin(2 * np.pi * m["swing"])
    calm = (1 - heavy) * alive
    if calm > 0.02:
        off = np.abs(g.x - lamp)
        front = g.z > 0.68
        rgb += c["sodium"] * ((m["roof"] & front & (off < 0.30)) * calm)[:, None]
        pool = m["ground"] & front & (np.abs(g.x + lamp) < 0.62)
        rgb += c["sodium"] * ((pool & m["cobble"]) * 0.35 * calm)[:, None]
        rgb += c["sodium"] * ((m["post"] & front & stone & (g.y > top * 2 - 1.35)) * 0.4 * calm)[:, None]

    # --- smoke, and the flare going over --------------------------------------------------------------
    m["drift"] += beats * 0.06
    m["fly"] += beats
    way = 1 if m["slams"] % 2 else -1
    if heavy > 0.05:
        puff = (np.sin(5.1 * m["face"] - 9 * m["drift"]) + np.sin(8.3 * m["face"] + 7 * m["drift"] + 4 * g.z + 2 * g.y))
        rgb += c["smoke"] * ((m["roof"] & (puff > 1.15)) * (0.22 + 0.25 * ear.crack) * heavy * alive)[:, None]
        for k in range(2 if m["slams"] >= 2 else 1):  # from the second one on they're thrown from both sides
            lap = (m["fly"] / 8 + 0.5 * k) % 1
            side = way * (1 - 2 * k)
            x = side * (-1.5 + 3.0 * lap)
            y = 0.25 + 1.05 * np.sin(np.pi * lap)
            sky = m["sky"]
            far = ball(f.cube.xyz[sky] - np.array([x, y, 1.15], np.float32), 0.0)
            tail = (far < 1.0) & ((g.x[sky] - x / 1.35) * side < 0)
            spit = 0.75 + 0.25 * np.sin(23 * m["fly"] + 40 * g.grain[sky])
            fire = (np.clip(1.0 - far, 0, 1) * tail * 0.8 + (far < 0.5)) * spit * heavy * alive
            rgb[sky] = (rgb[sky] * (1 - 0.85 * (far < 0.6))[:, None] + c["flare"] * fire[:, None]
                        + c["sole"] * ((far < 0.22) * 0.9 * heavy)[:, None])

    # --- a snare pops a stone off the top edge -----------------------------------------------------
    if ear.snap and heavy > 0.4 and (not m["pops"] or m["pops"][-1][0] > 0.9):
        m["pops"] = m["pops"][-2:] + [[0.0, float(f.cube.rng.uniform(-0.65, 0.65))]]
    for pop in m["pops"]:
        pop[0] += beats
        if pop[0] < 1.5:
            rgb += c["granite"] * ((m["roof"] & (np.abs(m["face"] - pop[1]) < 0.1)) * 1.1 * np.exp(-pop[0] / 0.5))[:, None]

    # --- loose stones: along the floor, up past the top of the pile and down onto it -------------------
    for one in m["stones"]:
        one[0] += beats
        age, foot, pile = one
        if age > 2.2:
            continue
        side = 2 * foot - 1
        if age < 0.6:
            here = m["floor"] & (np.abs(m["face"] - side * (0.2 + age)) < 0.09)
        else:
            rise = (age - 0.6) / 1.6
            y = -0.9 + (2 * m["height"][pile] + 0.1) * rise + 1.3 * rise * (1 - rise)
            here = m["post"] & (m["pile_of"] == pile) & (np.abs(g.y - y) < 0.09)
        rgb += (c["sole"] * 0.8 * (0.5 + 0.5 * heavy) * alive) * here[:, None]

    # --- the hero: the soles ---------------------------------------------------------------------------
    out = np.abs(m["face"])
    toe = m["ground"] & (out > 0.55)
    heel = m["ground"] & (out > 0.12) & (out < 0.48)
    right = m["face"] > 0
    lit = np.where(toe, np.where(right, m["feet"][2], m["feet"][0]), 0.0)
    lit = np.where(heel, np.where(right, m["feet"][3], m["feet"][1]), lit)
    rgb *= (1 - 0.7 * lit)[:, None]
    rgb += c["sole"] * (lit * (0.55 + 0.5 * heavy) * alive)[:, None]

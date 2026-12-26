"""A refinery at midnight. The four posts are flare stacks and everything between them is pipework.

Small sodium lamps tick along the pipes, blue gas streams through them towards the stacks, and a blue
pilot light flutters at the top of each. Every stab of the riff opens a valve: in the verses a stack only
coughs, in the drop it roars, up the post and out along the pipes overhead, blue at the foot, white in the
middle and ragged orange at the tip. The glare of each blast throws the pipework's black shadow in hard
bars across the rest of the frame.

Breakdown: lamps out, only gas and pilots, then the pressure rises, the gas thickens and races and the
pilots stretch into tall blue spears. The drop lights the stacks one, two, three, four. Every eight bars
it changes: one stack at a time, pairs across from each other, then a split pipe with fire running round
the top. In the second half all four burn together and reach for each other overhead.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fire Power (Original Mix)", "artist": "Wolfgang Gartner", "bpm": 128.0, "seconds": 416}
SWATCHES = {"sodium": "#ffc400", "gas": "#1450ff", "pilot": "#4aa0ff", "flame": "#ff5a00", "core": "#fff0a8", "glare": "#ff2a00"}


def add(rgb, tone, amount, among=None):
    """Add a colour only where there's something to add. ``among`` is the lights ``amount`` is about."""
    on = np.flatnonzero(amount)
    rgb[on if among is None else among[on]] += np.multiply.outer(amount[on].astype(np.float32), np.asarray(tone, np.float32))


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    stack = g.post | (np.minimum(np.abs(x), np.abs(z)) > 0.86)
    arm = (1 - np.minimum(np.abs(x), np.abs(z))).astype(np.float32)  # 0 at a stack, 1 halfway along a pipe
    burn = np.flatnonzero(stack | (y > 0.8))
    # How far the gas has to burn to get here: up the stack, then out along the pipes overhead
    path = np.where(stack, (y + 1) / 2, 1 + arm / 2).astype(np.float32)
    pipe = np.flatnonzero(~stack)
    glare = []
    for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        away = np.sqrt((x - sx) ** 2 + (z - sz) ** 2 + (0.6 * (y - 1)) ** 2)[pipe]
        turn = np.arctan2(z - 1.3 * sz, x - 1.3 * sx)[pipe]
        glare.append(((9 * away + 6 * turn).astype(np.float32), np.clip(1.25 - 0.42 * away, 0, 1).astype(np.float32)))
    cell = (np.floor(arm[pipe] * 3).astype(int) + 3 * g.edge[pipe] + 40 * (x[pipe] > 0) + 80 * (z[pipe] > 0))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "quarter": g.quarter[burn], "burn": burn,
            "path": path[burn], "lane": g.lane[burn].astype(np.float32), "pipe": pipe, "arm": arm[pipe],
            "lamp": np.abs((arm[pipe] * 3) % 1.0 - 0.5) < 0.10, "tick": (cell * 7) % 8, "glare": glare,
            "round": g.around[pipe].astype(np.float32), "upper": y[pipe] > 0, "fire": np.zeros(4), "due": [],
            "next": 0, "gap": 9.0, "flow": 0.0, "clock": 0.0, "press": 0.2, "runner": 0.0, "last": 0}


def render(f, rgb):
    st, c, h, dt = f.state, f.colour, f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats, fire = s.ear, dt / s.span, st["fire"]
    if f.discontinuity:
        fire[:] = 0
        st["due"].clear()
    alive = min(1.0, 4 * f.energy)
    calm = s.drive < 0.5
    storm = s.storm if s.drops else 0.0
    deck = f.track
    late = s.drops >= 3 or bool(deck and deck.elapsed and deck.duration and deck.elapsed > 0.42 * deck.duration)
    scene = s.scene % 3
    st["clock"] = clock = (st["clock"] + beats) % 960.0

    # --- valves ---
    fire *= float(np.exp(-beats / (0.95 if storm > 0.4 else 0.4)))
    st["gap"] += beats
    if s.drop:
        first = st["next"] % 4
        st["due"] = [[0.5 * k, (first + k) % 4, 1.5] for k in range(4)]
        st["gap"] = 0.0
    elif (h.note and st["gap"] > (0.70 if storm > 0.4 else 0.95) or storm > 0.4 and ear.beat and st["gap"] > 1.6) and not calm and s.since > 2.5:
        st["gap"] = 0.0
        st["next"] = q = (st["next"] + 1) % 4
        if storm > 0.4:
            strong = 1.0 + 0.35 * h.level
            st["due"].append([0.0, q, strong * (0.75 if scene == 2 else 1.0)])
            if scene == 1 or late:
                st["due"].append([0.0, (q + 2) % 4, strong])
        else:
            st["due"].append([0.0, q, 0.42])
    for one in st["due"]:
        one[0] -= beats
        if one[0] <= 0:
            fire[one[1]] = max(fire[one[1]], one[2])
            st["last"] = one[1]
    st["due"] = [one for one in st["due"] if one[0] > 0]
    if storm > 0.4 and not calm and s.since > 2:  # a lit stack never quite goes out
        ember = 0.34 + 0.12 * ear.rumble
        fire[:] = np.maximum(fire, ember if late else ember * (np.arange(4) == st["last"]))

    # --- lamps and gas ---
    pipe, arm = st["pipe"], st["arm"]
    want = 0.15 + 0.85 * ear.lift if calm else 0.35 + 0.25 * storm
    st["press"] += (want - st["press"]) * (1 - float(np.exp(-beats / 2)))
    press = st["press"]
    st["flow"] = (st["flow"] + beats * (0.25 + 1.3 * press)) % 60.0
    if not calm:
        ticking = st["lamp"] & ((st["tick"] + int(clock * 2)) % 8 < 2)
        add(rgb, c["sodium"], ticking * (alive * (0.85 - 0.45 * storm)), pipe)
    stream = (arm * 2.5 + st["flow"]) % 1.0 < 0.08 + 0.34 * press * calm + 0.05 * ear.rumble
    piped = stream & (st["upper"] | (press > 0.3))
    add(rgb, c["gas"], piped * (alive * (0.55 + 0.45 * press) * (1 - 0.7 * storm)), pipe)

    # --- the split pipe ---
    st["runner"] = (st["runner"] + beats / 8) % 1.0
    if storm > 0.4 and scene == 2:
        behind = (st["runner"] - st["round"] + 0.5 * ~st["upper"]) % 1.0
        length = 0.13 + 0.10 * ear.thump
        tongue = behind < length
        add(rgb, c["flame"], tongue * (1.1 * storm), pipe)
        add(rgb, c["core"], (behind < 0.4 * length) * (0.9 * storm), pipe)

    # --- the glare, and the black shadows of the pipes in it ---
    k = st["last"]
    strong = float(fire[k])
    if strong > 0.15:
        phase, reach = st["glare"][k]
        bars = np.sin(phase + 0.5 * float(np.sin(6.2832 * clock / 2)) - 2.0 * strong) > 0.25
        add(rgb, c["glare"], bars * reach * (0.85 * min(1.0, strong) ** 1.5 * (0.35 + 0.65 * storm)), pipe)
    rgb *= s.light

    # --- pilots and flames ---
    flutter = np.sin(6.2832 * (1.5 * clock + 7 * st["lane"])).astype(np.float32)
    path, quarter = st["path"], st["quarter"]
    spear = 0.10 + 0.05 * h.level + 0.80 * ear.lift**1.5 * calm
    pilot = (np.abs(path - 1.0 + 0.5 * spear) < 0.5 * spear + 0.03 * flutter)
    show = alive * (s.light if calm else s.hero_light) * (0.9 - 0.5 * storm)
    add(rgb, c["pilot"], pilot * show, st["burn"])
    if fire.max() > 0.05:
        tall = np.where(fire > 0.05, fire, 0.0) * (1.06 if late and storm > 0.4 else 0.92)
        tip = tall.astype(np.float32)[quarter]
        ragged = tip * (1 + 0.10 * flutter)
        lit = path < ragged
        inner = path < 0.55 * ragged
        foot = path < 0.10
        power = s.hero_light
        add(rgb, c["flame"], (lit & ~foot) * power, st["burn"])
        add(rgb, c["core"], (inner & ~foot) * (0.85 * power), st["burn"])
        add(rgb, c["gas"], (lit & foot) * power, st["burn"])
        # A scrap of flame torn off the top
        torn = np.abs(path - ragged - 0.10) < 0.03
        add(rgb, c["flame"], (torn & (tip > 0.3)) * (0.8 * power), st["burn"])

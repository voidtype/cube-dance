"""One unimpressed hen bird, a cool grey-blue dot on a front post, and three suitors showing off behind her.

A cock pheasant drags a long tail of copper scales round the front, a step a beat. A turkey opens a
fan of bronze feathers from the foot of the front face and rattles it on the kick. A white pigeon
puffs up on the snare and turns circles. They take turns in the verses and hold their breath before
a drop, when all three let go at full stretch. She swells a little as the singer sings, keeps a ring
of darkness round her, and on the hook she hops one post along. Nobody follows.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "That Don't Impress Me Much - Dance Mix", "artist": "Shania Twain", "bpm": 125, "seconds": 267}
SWATCHES = {"hen": "#3d8cf0", "copper": "#ff5a14", "rust": "#7a1602", "neck": "#00a060", "bronze": "#ffa21c",
            "umber": "#6e2a00", "tip": "#ffe2a0", "pigeon": "#ffe6ea", "lilac": "#b050ff"}


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32).T
    # Once round the square as the crowd sees it: 0-4, clockwise from the bottom left
    side = np.abs(x) > np.abs(y)
    lap = np.where(side, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                   np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)).astype(np.float32)
    # The lights the birds use: only the front in a verse, the back as well in a chorus
    parts = []
    for at in (np.flatnonzero(z > 0.72), np.flatnonzero(np.abs(z) > 0.72)):
        parts.append({"at": at, "x": x[at], "y": y[at], "z": z[at], "lap": lap[at], "front": z[at] > 0, "back": z[at] < 0,
                      "fan": np.arctan2(x, y + 1.25)[at].astype(np.float32), "reach": np.hypot(x, y + 1.25)[at].astype(np.float32)})
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "parts": parts,
            "head": 0.0, "goal": 0.0, "open": 0.4, "shake": 0.0, "turn": 0.0, "puff": 0.0,
            "strut": np.zeros(3), "hen": 0.0, "to": 0.0, "say": 0.0, "hooks": 0}


def perch(q):
    """The hen's way from the left post (0) to the right one (1), over the top of the front."""
    q = q * q * (3 - 2 * q)
    return float(np.interp(q, (0, 0.2, 0.8, 1), (-0.96, -0.96, 0.96, 0.96))), float(np.interp(q, (0, 0.2, 0.8, 1), (0.25, 0.96, 0.96, 0.25)))


def render(f, out):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    if f.discontinuity:
        st.update(goal=st["head"], hen=st["to"], open=0.4, hooks=0)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    alive = min(1.0, 4 * f.energy)
    big = s.storm > 0.6
    p = st["parts"][int(big)]
    x, y, z, front, back = p["x"], p["y"], p["z"], p["front"], p["back"]
    rgb = np.zeros((len(x), 3), np.float32)
    held = s.togo < 4 and s.since > 20  # breath held before a drop
    # Who's showing off: one leads and another tries from behind, all three in a chorus
    act = s.scene % 3
    want = np.ones(3) if big else np.array([(1, 0.8, 0), (0, 1, 0.9), (0.9, 0, 1)][act], float)
    if s.drive < 0.4:
        want = want * 0.65
    if held:
        want = want * 0.45
    st["strut"] += (want - st["strut"]) * (1 - np.exp(-beats / (0.12 if s.since < 1 else 1.0)))
    pheasant, turkey, pigeon = st["strut"] * alive

    # --- the turkey: feathers from the foot of the front face
    if ear.beat:
        st["shake"] = 1.0
        st["goal"] += 0.25 if not big else 0.5
    st["shake"] *= np.exp(-beats / 0.35)
    ease("open", 0.22 if held else 1.45 if big else 0.55 + 0.5 * s.drive, 0.15 if s.since < 1 else 0.8, 0.8)
    if turkey > 0.03:
        wide = st["open"] * (1 + 0.14 * st["shake"])
        u = p["fan"] / wide
        feather = np.abs((u * 5.5) % 1 - 0.5) < 0.29
        lit = (np.abs(u) < 1) & feather & front
        ring = (p["reach"] * 2.2 - 0.9 * st["shake"]) % 1
        lit = lit * turkey * 0.85
        rgb += (lit * (ring < 0.55))[:, None] * c["bronze"]
        rgb += (lit * ((ring >= 0.55) & (ring < 0.8)))[:, None] * c["umber"]
        rgb += (lit * (ring >= 0.8))[:, None] * c["tip"] * 0.8

    # --- the pheasant: a tail of scales round the front, a second one the other way behind
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 0.18))
    if pheasant > 0.03:
        far = (st["head"] - np.where(back, 4 - p["lap"], p["lap"])) % 4
        long = 1.0 if held else 2.4 if big else 1.7 + 0.5 * s.drive
        scale = (far * 5) % 1
        tail = (far < long) & (scale < 0.64)
        lit = tail * (1 - 0.45 * far / long) * pheasant * np.where(back, 0.5, 1.0)
        rgb *= (1 - 0.85 * ((far < long) & front) * pheasant)[:, None]  # he struts in front of the fan
        rgb += (lit * (scale / 0.64))[:, None] * c["copper"]
        rgb += (lit * (scale < 0.25))[:, None] * c["rust"]
        rgb += ((far < 0.16) & front)[:, None] * c["neck"] * pheasant

    # --- the pigeon: a puffed ball turning circles, with a sheen at its neck
    st["turn"] += beats * np.pi / (4 if big else 8)
    if ear.snap:
        st["puff"] = 1.0
    st["puff"] *= np.exp(-beats / 0.6)
    if pigeon > 0.03:
        r = (0.72 if big else 0.62) * (0.6 if held else 1.0) + 0.22 * st["puff"]
        for turn, flip in ((-st["turn"], 1.0), (st["turn"] + np.pi, -1.0))[:2 if big else 1]:
            gap = np.sqrt(np.square(x - 1.12 * np.cos(turn)) + np.square(y - 1.12 * np.sin(turn)) + np.square(z - flip))
            shape = np.clip((r - gap) / 0.04, 0, 1) * pigeon * (1.0 if flip > 0 else 0.5)
            rgb *= (1 - np.clip((r + 0.1 - gap) / 0.04, 0, 1) * min(1.0, pigeon))[:, None]
            neck = gap > r * 0.74
            rgb += (shape * ~neck)[:, None] * c["pigeon"] * 0.9
            rgb += (shape * neck)[:, None] * c["lilac"]

    rgb *= s.light

    # --- the hen, last. She hops on the drop and on every fourth bar of a chorus
    hook = int(s.since // 16) if big and s.since < 900 else 0
    if s.drop or hook > st["hooks"]:
        st["to"] = 1.0 - st["to"]
    st["hooks"] = hook
    step = beats / 1.0
    st["hen"] += float(np.clip(st["to"] - st["hen"], -step, step))
    ease("say", h.level if h.on else 0.0, 0.1, 0.5)
    hx, hy = perch(st["hen"])
    gap = np.sqrt(np.square(x - hx) + np.square(y - hy) + np.square(z - 0.96))
    size = 0.24 + 0.1 * st["say"]
    rgb *= np.clip((gap - size - 0.16) / 0.05, 0, 1)[:, None]
    rgb += (np.clip((size - gap) / 0.04, 0, 1) * (0.75 + 0.25 * st["say"]) * min(1.0, 0.25 + alive) * s.hero_light)[:, None] * c["hen"]
    out[p["at"]] = rgb

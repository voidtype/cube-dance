"""A letter being censored. By candlelight each sung syllable writes a word along the frame, a bright pen
tip leading it, and thick black bars slide over the lines one at a time.

When the band comes in there is a fire behind the page. The bars stay pure black and the light leaks
blood-orange round their edges: a kick knocks them to new places, the bass forces the cracks wider and
the snare slams them shut. A sung word burns through one bar in candle white, the word that was struck out.
The drop closes every bar at once, then blows them open. Later the bars march round the page, then shut
and open together like blinds, and after the second drop they pass each other in opposite directions.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Words", "artist": "Culprate/Madison Malone", "bpm": 162, "seconds": 201}
SWATCHES = {"candle": "#ffb45a", "blood": "#ff2a06", "ember": "#ff7a10", "white": "#fff0d2"}

WRAP = 1.45   # a bar slides this far past the middle of its edge before it comes back in
ORDER = (10, 2, 0, 1)   # the front edges in reading order: top, left post, right post, bottom


def setup(cube):
    at, rng = Place(cube), cube.rng
    pos = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(pos).argmin(axis=1)
    u = pos[np.arange(cube.n), axis].astype(np.float32)
    along = np.where(axis == 1, 1 - u, 1 + u) / 2      # lines are read left to right, posts top to bottom
    line = np.zeros(cube.n)
    for k, e in enumerate(ORDER):
        line[at.edge == e] = k
    # the back and the sides carry the same letter, showing through
    for e, k in ((5, 0), (6, 1), (4, 2), (8, 3), (3, 0), (9, 0), (11, 3), (7, 3)):
        line[at.edge == e] = k
    # words and the loops inside them, one line of writing for each edge
    ink = np.zeros((12, 256), np.float32)
    for e in range(12):
        i = 0
        while i < 256:
            word, gap = int(rng.integers(22, 52)), int(rng.integers(8, 14))
            ink[e, i:i + word] = 1
            i += word + gap
        ink[e] *= 0.55 + 0.45 * np.sin(np.arange(256) * 0.75 + 2 * np.sin(np.arange(256) * 0.11 + e))
    depth = np.clip((at.z + 1) / 2, 0, 1)
    return {
        "hero": Hero("voice", 260, 1200), "growl": Hero("bass", 50, 240), "score": Score(), "at": at,
        "u": u, "edge": at.edge, "read": (line + along).astype(np.float32),
        "word": ink[at.edge, np.clip(along * 255, 0, 255).astype(int)],
        "front": (0.13 + 0.87 * depth**1.6).astype(np.float32), "face": at.z > 0.75,
        "ink": np.zeros(cube.n, np.float32), "pen": 0.0, "to": 0.0,
        "c": np.tile([-0.55, 0.55], (12, 1)) + rng.uniform(-0.15, 0.15, (12, 2)),
        "goal": np.tile([-0.55, 0.55], (12, 1)) + rng.uniform(-0.15, 0.15, (12, 2)),
        "burn": np.zeros((12, 2)), "cover": np.zeros((12, 2)), "n": 0, "said": 0, "shut": 0.0, "wide": 0.2,
        "glow": 0.0, "fire": 0.0, "loud": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, rng = st["hero"], st["growl"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    g.hear(f.audio, ear, dt, s.span)
    alive, drive = min(1.0, 4 * f.energy), s.drive
    if f.discontinuity:
        st["ink"][:] = 0
        st["burn"][:] = 0
        st["cover"][:] = 0
        st["pen"] = st["to"] = 0.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    second, scene = s.drops >= 2, s.scene % 4
    # A lone voice at the start is loud enough to pass for the beat, so ask for real weight too
    wave = f.audio.wave
    ease("loud", float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2, 0.5, 4.0)
    drive *= float(np.clip((st["loud"] - 0.07) / 0.05, 0, 1))
    ease("fire", drive, 0.3, 2.0)
    fire = st["fire"]

    # --- the bars ----------------------------------------------------------------------
    goal, now = st["goal"], st["c"]
    pass_by = second and scene in (0, 2)
    march = scene == 1 and s.drops > 0
    blinds = scene == 2 and s.drops > 0 and not second
    if ear.beat:
        st["n"] += 1
        if drive > 0.4:
            if not (pass_by or march or blinds):
                # rails on one beat, posts on the next: two bars are knocked along to new places
                posts = np.isin(np.arange(12), (0, 2, 4, 6))
                turn = posts if st["n"] % 2 else ~posts
                mid = rng.uniform(-0.4, 0.4, 12)
                gap = rng.uniform(0.44, 0.62, 12)
                goal[turn] = np.stack((mid - gap, mid + gap), 1)[turn]
        elif st["n"] % 8 == 0:   # by candlelight one more line is struck out
            k = (st["n"] // 8) % 8
            st["cover"][ORDER[k // 2], k % 2] = 1.0
            if k == 0:
                st["cover"][list(ORDER)] = 0.0
                st["cover"][ORDER[0], 0] = 1.0
    if pass_by or march:
        speed = beats * (0.42 if pass_by else 0.32) * (0.4 + 0.6 * drive + 0.8 * ear.thump)
        way = np.array([1.0, -1.0]) if pass_by else np.where(np.isin(np.arange(12), (0, 1, 4, 8)), -1.0, 1.0)[:, None]
        step = np.broadcast_to(speed * way, (12, 2))
        now += step
        now[:] = (now + WRAP) % (2 * WRAP) - WRAP
        goal[:] = now
    else:
        if blinds:
            goal[:] = (-0.52, 0.52)
        now += (goal - now) * (1 - np.exp(-beats / 0.12))
    if s.drop:
        st["shut"] = 1.0
        st["glow"] = 1.0
    st["shut"] = max(st["shut"] * np.exp(-beats / 0.07), 0.0)
    st["glow"] *= np.exp(-beats / 1.6)
    half = 0.31 - 0.05 * s.storm - 0.03 * second - 0.10 * st["glow"] + 0.13 * ear.crack * drive + 0.9 * st["shut"]
    if blinds:
        half += 0.16 * (1 - ear.thump) - 0.10 * ear.thump
    e, u = st["edge"], st["u"]
    # in the candlelight the bars slide in from the side, so they start with no width
    st["cover"] += 0 if drive < 0.4 else (1 - st["cover"]) * min(1.0, beats)
    cover = st["cover"]
    size = half * np.where(cover > 0.02, fire + (1 - fire) * cover, 0)
    d0 = np.abs(u - now[e, 0].astype(np.float32)) - size[e, 0]
    d1 = np.abs(u - now[e, 1].astype(np.float32)) - size[e, 1]
    d, mine = np.minimum(d0, d1), (d1 < d0).astype(int)
    open_ = np.clip(d / 0.02, 0, 1)

    # --- the fire behind the page ------------------------------------------------------
    ease("wide", 0.05 + 0.20 * max(ear.rumble, g.level) + 0.10 * s.storm, 0.06, 0.3)
    crack = st["wide"] + 0.5 * st["glow"]
    leak = np.clip(1.25 - np.maximum(d, 0) / (2 * crack), 0, 1) ** 1.5 * open_
    hot = np.clip(1 - np.maximum(d, 0) / 0.09, 0, 1) * (0.35 + 0.65 * g.pitch)
    power = fire * (0.30 + 0.38 * s.storm + 0.32 * ear.thump + 0.25 * g.level + 0.8 * st["glow"])
    rgb += c["blood"] * (leak * power * st["front"])[:, None]
    rgb += c["ember"] * (leak * hot * power * 0.8 * st["front"])[:, None]

    # --- the writing --------------------------------------------------------------------
    if h.note:
        st["to"] += 0.17
    if h.on:
        st["to"] += 0.10 * beats
    st["to"] += 0.03 * beats * alive
    was = st["pen"]
    st["pen"] += (st["to"] - st["pen"]) * (1 - np.exp(-beats / 0.25))
    if st["pen"] >= 4:
        st["pen"] -= 4
        st["to"] -= 4
        was = 0.0
    read = st["read"]
    st["ink"] *= np.exp(-beats / 22)
    st["ink"][(read >= was - 0.005) & (read <= st["pen"])] = 1.0
    flicker = 0.82 + 0.18 * np.sin(5.1 * f.t + 2 * np.sin(3.3 * f.t))
    tell = st["ink"] * st["word"] * open_
    rgb += c["candle"] * (tell * flicker * alive * (0.75 - 0.35 * fire) * st["front"])[:, None]
    tip = np.clip(1.4 - np.abs(read - st["pen"]) / 0.035, 0, 1) * (1 - fire)
    rgb *= s.light

    # --- the voice: a pen by candlelight, a word burning through a bar in the fire --------
    rgb += c["white"] * (tip * st["front"] * alive * (0.35 + 0.65 * h.level) * s.hero_light)[:, None]
    if h.note:
        st["said"] += 1
        st["burn"][ORDER[(0, 1, 2, 3, 0, 2, 1, 3)[st["said"] % 8]], st["said"] // 4 % 2] = 1.0
        st["last"] = (ORDER[(0, 1, 2, 3, 0, 2, 1, 3)[st["said"] % 8]], st["said"] // 4 % 2)
    st["burn"] *= np.exp(-beats / 0.8)
    if h.on and "last" in st:
        st["burn"][st["last"]] = max(st["burn"][st["last"]], 0.8)
    if fire > 0.05:
        inside = np.clip(-(d + 0.05) / 0.02, 0, 1) * st["face"]
        word = inside * st["burn"][e, mine] * (0.25 + 0.75 * st["word"])
        rgb += c["white"] * (word * fire * s.hero_light)[:, None]

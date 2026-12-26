"""Held from all sides. One charged speck, rust orange and alone, jitters round the front of the cube and jolts
at every sung note. Long loose chains of cream beads hang back along the depth of the frame, then feel their
way forward round the corners: first one hand, then two from below, then two at the sides, and every grip
gives the speck less room and less speed. The drop is the last hand closing over the top: the rust goes out in
one breath, the beads join into a single ring, flush deep rose and rock, warm at the bottom, like something
asleep in someone's arms. The voice is the heart in the middle of it, and the beat is a soft squeeze.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Embrace", "artist": "PNAU", "bpm": 127.98, "seconds": 329}
SWATCHES = {"cream": "#ffe2b0", "rust": "#ff5208", "rose": "#ff0f55", "blush": "#ff7a96"}

GAP = 0.4  # between beads, so 20 make the ring
# Each hand comes from the back through a front corner, then this way round the front, and grips so far on.
# Going round the front: 0 bottom left corner, 2 bottom right, 4 top right, 6 top left. 1 is where it sleeps.
HANDS = ((6, 1, 1.1), (0, 1, 0.62), (2, -1, 0.62), (4, -1, 1.1), (0, -1, 0.6), (6, -1, 0.95), (4, 1, 0.95))
CALLED = np.array([1, 2, 2, 3, 3, 6, 6])  # how much of the hug it takes before each one comes


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T / 1.3
    front = z > 0.73
    face = np.flatnonzero(front)
    post = np.abs(x) >= np.abs(y)
    p = np.where(post, np.where(x > 0, 3 + y, 7 - y), np.where(y < 0, 1 + x, 5 - x)) % 8
    arms = []
    for corner, way, reach in HANDS:
        cx, cy = {0: (-1, -1), 2: (1, -1), 4: (1, 1), 6: (-1, 1)}[corner]
        rail = ~front & (np.abs(x - cx) < 0.4) & (np.abs(y - cy) < 0.4)
        along = ((p - corner) * way + 4) % 8 - 4
        ahead = front & (along > -0.3) & (along < 1.6)
        idx = np.flatnonzero(rail | ahead)
        arms.append((idx, np.where(front, along, z - 0.75)[idx].astype(np.float32), reach))
    deep = np.flatnonzero(~front & (np.abs(x) > 0.73) & (np.abs(y) > 0.73))
    return {"hero": Hero("voice", 300, 1250), "score": Score(fade=False), "at": at, "face": face, "arms": arms,
            "p": p[face].astype(np.float32), "low": (0.5 - 0.5 * y[face]).astype(np.float32),
            "deep": deep, "z": z[deep].astype(np.float32), "dice": cube.rng.random(256),
            "head": np.full(7, -1.3), "speck": 1.0, "dash": 1.0, "kick": 0.0, "roll": 0, "clock": 0.0,
            "hug": 0.0, "flush": 0.0, "raged": False, "heart": 0.0, "drift": 0.0}


def bead(gap, size):
    """A round bead, full in the middle and soft at its rim."""
    off = gap * (1 / size)
    return np.clip(1.7 - 1.7 * off * off, 0, 1)


def ring(p, turn, size):
    k = (p - turn) / GAP
    return bead((k - np.round(k)) * GAP, size)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, hug=0.0, flush=0.0, raged=False, kick=0.0, heart=0.0)
        st["head"][:] = -1.3
    storm = s.storm > 0.6
    if s.drop or storm != st["raged"]:
        st["clock"] = 0.0
    st["raged"] = storm
    st["clock"] += beats
    st["drift"] += beats
    clock, drift = st["clock"], st["drift"]
    alive = min(1.0, 0.35 + 3 * f.energy)
    p, face = st["p"], st["face"]

    # How many are holding on. The deck says when the last hand is due.
    if storm:
        hug = 6.0
    elif s.togo < 33:
        hug = 3.0 - np.floor(s.togo / 11)
    else:
        hug = float(min(3, int(clock // 12)))
    st["hug"] = hug
    st["flush"] += (float(storm) - st["flush"]) * (1 - np.exp(-beats / (0.45 if storm else 2.5)))
    flush = st["flush"]
    breath = 0.3 if s.togo < 2 else 1.0  # everything holds its breath
    st["heart"] += (h.level - st["heart"]) * (1 - np.exp(-beats / 0.15))
    out = np.zeros((len(face), 3), np.float32)

    # The chains
    for i, (idx, a, reach) in enumerate(st["arms"]):
        holding = hug >= CALLED[i]
        to = reach if holding else -1.0 + 0.45 * np.sin(drift * 0.35 + i * 2.1)
        st["head"][i] += (to - st["head"][i]) * (1 - np.exp(-beats / (0.25 if storm else 1.6)))
        if flush > 0.95:
            continue
        k = (st["head"][i] - a) / GAP
        n = np.round(k)
        size = np.where(n == 0, 0.17, 0.085)
        lit = bead((k - n) * GAP, size) * (n >= 0) * np.clip(1.05 - n * 0.075, 0, 1)
        pull = 0.6 + 0.4 * np.clip(1 - np.abs(n - (drift * 2) % 12) / 1.5, 0, 1)  # a ripple goes back down the arm
        shade = lit * (0.62 if holding else 0.45) * np.where(n == 0, 1.0, pull) * (1 - flush) * alive * breath
        rgb[idx] = np.maximum(rgb[idx], shade[:, None] * c["cream"])

    # The speck: hemmed in a little more by every grip
    if flush < 0.95:
        room, pace = (3.9, 2.1, 1.1, 0.5)[int(min(3, max(0, hug)))], (1.9, 1.2, 0.7, 0.35)[int(min(3, max(0, hug)))]
        if h.note:
            st["roll"] += 1
            st["kick"] = 1.0
            if st["dice"][st["roll"] % 256] < 0.55:
                st["dash"] = -st["dash"]
        st["kick"] *= np.exp(-beats / 0.4)
        st["speck"] += st["dash"] * beats * pace * (0.35 + 1.3 * st["kick"])
        if abs(st["speck"] - 1) > room:  # it bounces off whatever's there
            st["dash"] = -np.sign(st["speck"] - 1)
            st["speck"] = 1 - st["dash"] * room
            st["kick"] = max(st["kick"], 0.6)
        shiver = 0.05 * np.sin(drift * 23) * (1 - hug / 6)
        d = np.abs((p - st["speck"] - shiver + 4) % 8 - 4)
        core = bead(d, 0.2 + 0.09 * st["kick"])
        halo = np.clip(1 - d / 0.75, 0, 1) ** 2 * 0.4
        out += ((core + halo * (0.4 + 0.6 * st["kick"])) * (1 - flush) * alive * breath)[:, None] * c["rust"]
    else:
        st["speck"], st["kick"] = 1.0, 0.0

    # Held: one ring of beads, rocking
    if flush > 0.02:
        act = (int(clock // 32) + max(0, s.drops - 1)) % 4
        rock = np.sin(clock * np.pi / 4)
        squeeze = s.ear.thump * (0.3 + 0.7 * s.drive)
        size = 0.11 + 0.045 * squeeze
        lean = np.clip(0.5 - 0.5 * np.cos((p - 5 - 1.1 * rock) * np.pi / 4), 0, 1)  # weight rolls round the bottom
        if act == 0:  # rocked from side to side
            lit = ring(p, 0.8 * rock, size) * (0.3 + 0.7 * lean)
        elif act == 1:  # hugged: the beads bunch up at the bottom and top, and let go
            tight = 0.45 * (0.5 - 0.5 * np.cos(clock * np.pi / 2)) + 0.12 * squeeze
            lit = ring(p + tight * np.sin((p - 1) * np.pi / 2), 0.0, size * (1 + 0.5 * tight)) * (0.3 + 0.7 * np.abs(np.cos((p - 1) * np.pi / 4)) ** (1 + 4 * tight))
        elif act == 2:  # two arms stroke down either side and meet underneath
            side = np.abs((p - 5 + 4) % 8 - 4)  # 0 at the top, 4 at the bottom
            wave = (side - clock) % 4
            lit = ring(side, clock * 0.25, size) * (0.25 + 0.75 * np.clip(1 - wave / 2.4, 0, 1))
        else:  # two chains turning through each other
            one, two = ring(p, clock * 0.25, size), ring(p, -clock * 0.25, size * 0.75)
            turn = np.clip(0.5 + 0.9 * np.cos((p - clock * 0.5) * np.pi / 2), 0.08, 1)
            lit = one * turn
            out += (two * (1.05 - turn) * 0.7 * flush * breath)[:, None] * c["cream"]
        warm = np.clip(0.75 * st["heart"] * st["low"] + 0.25 * squeeze, 0, 1)[:, None]
        tint = c["rose"] + (c["blush"] - c["rose"]) * warm
        glow = np.exp(-max(0.0, s.since) / 3) * 0.45 if s.since < 20 else 0.0  # the flush going through it
        out += ((lit + glow * (0.3 + 0.7 * lean)) * flush * alive * breath)[:, None] * tint
        # The heart, asleep at the bottom. It glows with the voice.
        d = np.abs((p - 1 - 0.35 * rock + 4) % 8 - 4)
        heart = np.clip(1 - d / (0.28 + 0.3 * st["heart"]), 0, 1) * (0.25 + 0.75 * st["heart"])
        out += (heart * flush * alive)[:, None] * (c["blush"] * 0.6 + c["cream"] * 0.4)
        # The arms still reach back into the dark, breathing
        k = (st["z"] - 0.12 * rock) / GAP
        back = bead((k - np.round(k)) * GAP, 0.08) * np.clip(0.55 * np.cos((st["z"] - 1) * 1.3 + clock * np.pi / 4) + 0.15, 0, 1)
        rgb[st["deep"]] += (back * flush * alive * breath)[:, None] * c["rose"]
    rgb[face] += out
    np.clip(rgb, 0, 1, out=rgb)

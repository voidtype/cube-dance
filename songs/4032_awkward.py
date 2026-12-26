"""Waving back at someone who wasn't waving at you. Every post is a person: a foot on the floor rails, an arm
up the post and a big four-fingered hand wagging along the top rails on the da-da-das. Mint waves at front left,
coral answers at front right, then the wave flies straight past coral to lemon behind. Coral stalls, scratches an
ear, and slides down the post into a hot pink blush along the floor. At the drop all four wave at the wrong corner,
arms crossing, each stalling into an ear-scratch half a beat later. Then the mistake goes round the ring, one
person a beat, and in the third chorus the two front hands finally meet in the middle: a high five on every snare."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob

API = 1
SONG = {"title": "Awkward", "artist": "San Cisco", "bpm": 161.8, "seconds": 153}
SWATCHES = {"mint": "#28ffa0", "coral": "#ff5030", "lemon": "#ffd810", "lilac": "#6a50ff", "blush": "#ff0868",
            "five": "#fff0d8"}
KNOBS = {"keen": Knob(1.0, 0.5, 1.4), "blush": Knob(1.0, 0.0, 1.5)}

# front left, front right, back right, back left
WHO = ((-1, 1), (1, 1), (1, -1), (-1, -1))


def setup(cube):
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    x, y, z = p.T
    people = []
    for cx, cz in WHO:
        dx, dz = np.abs(x - cx) / 2, np.abs(z - cz) / 2  # 0 at this corner, 1 at the next
        near = np.minimum(dx, dz) < 0.22
        top = np.flatnonzero((y > 0.62) & near & (np.maximum(dx, dz) < 0.97))
        low = np.flatnonzero((y < -0.62) & near & (np.maximum(dx, dz) < 0.97))
        arm = np.flatnonzero((dx < 0.22) & (dz < 0.22))
        people.append({"top": top, "u": (dx - dz)[top].astype(np.float32),
                       "low": low, "v": (dx - dz)[low].astype(np.float32),
                       "arm": arm, "h": ((y[arm] + 1) / 2).astype(np.float32)})
    return {"hero": Hero("voice", 320, 1100), "score": Score(), "who": people,
            "arm": np.array([0.9, 0.2, 0.0, 0.0]), "wag": np.zeros(4), "ear": np.zeros(4), "red": np.zeros(4),
            "bright": np.zeros(4), "hand": np.full(4, 0.2),
            "side": 1.0, "pos": 0.0, "glow": 0.0, "clap": 0.0, "foot": 0.0, "fly": 9.0}


def bump(d, half, soft=0.05):
    """A band with hard sides."""
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def verse(q):
    """The misunderstanding, over 16 beats: how high each arm is, where it wags, who's stuck, who's red."""
    arm = [1.0, 0.25, 0.0, 0.0]
    ear, red, on = [0.0] * 4, [0.0] * 4, [1.0, 0.5, 0.0, 0.0]
    if q >= 3:  # coral is delighted
        arm[1], on[1] = 1.0, 1.0
    if q >= 7:  # but there's lemon, behind
        arm[2], on[2] = 1.0, 1.0
    if q >= 8:
        ear[1] = 1.0
    if q >= 11:  # down the post, burning
        arm[1], red[1] = 0.45, 1.0
    if q >= 15:
        arm[1], on[2] = 0.25, 0.3
    return arm, ear, red, on


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["pos"], st["fly"] = 0.0, 9.0
    before = st["pos"]
    st["pos"] += beats
    if ear.beat:  # stay on the beat that's heard
        st["pos"] += 0.5 * (round(st["pos"]) - st["pos"])
    if s.drop:
        st["pos"], st["side"] = 0.0, 1.0
        st["arm"][:], st["bright"][:], st["red"][:], st["ear"][:] = 1.0, 1.0, 0.0, 0.0  # all up at once
    pos = st["pos"]
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.45)
    st["foot"] = 1.0 if ear.beat else st["foot"] * np.exp(-beats / 0.5)
    st["glow"] = 1.0 if h.note else st["glow"] * np.exp(-beats / 0.8)
    # The wag goes over on each syllable, or with the beat when nobody's singing
    if h.note or (not h.on and int(before) != int(pos)):
        st["side"] = -st["side"]
    side = st["side"]
    chorus, act = s.storm > 0.6, 2 if s.drops >= 3 else (max(s.drops, 1) - 1 + int(s.scene)) % 3
    lone = s.drive < 0.4 and not chorus
    q = pos % 16
    soon = s.togo < 4
    five = 0.0

    if lone or soon:  # only the embarrassed one is left, still scratching
        arm, stuck, red, on = [0.35, 0.9, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0.35, 1.0, 0, 0]
        if s.drops == 0 and lone:  # nothing has gone wrong yet
            arm, stuck, red, on = [1, 0.2, 0, 0], [0] * 4, [0] * 4, [1.0, 0.4, 0, 0]
        aim = [0.3 + 0.24 * side, 0.1, 0, 0]
        if soon:
            on = [0, 0.8, 0, 0]
    elif not chorus:
        arm, stuck, red, on = verse(q)
        aim = [0.36 + 0.3 * side, 0.36 - 0.34 * side, 0.1 + 0.4 * side, 0]
        if int(before) != int(pos) and int(q) == 6:
            st["fly"] = 0.0  # mint's wave sets off, past coral
    else:
        arm, red = [1.0] * 4, [0.0] * 4
        p = pos % 2
        if act == 0:  # everyone at the wrong corner, then the penny drops
            reach = 0.72 if p < 1.25 else 0.12
            stuck = [float(p >= 1.25)] * 4
            aim = [reach, reach, -reach, -reach] if int(pos / 2) % 2 == 0 else [reach * 0.75, reach * 0.95, reach, reach]
            on = [1, 1, 0.8, 0.8]
            red = [0.0, float(q >= 12), 0.0, float(q >= 12)]
        elif act == 1:  # the mistake goes round the ring, one person a beat
            now = int(pos) % 4
            on, stuck, aim = [0.55] * 4, [1.0] * 4, [0.1] * 4
            for j, w in ((now, 1.0), ((now + 2) % 4, 0.9)):
                on[j], stuck[j], aim[j] = w, 0.0, 0.42 + 0.36 * side
            red = [float(j == (now + 1) % 4) for j in range(4)]
            on[0], on[1] = max(on[0], 0.8), max(on[1], 0.8)
        else:  # they get it right
            meet = 0.78 if int(pos) % 2 else 0.28
            aim = [meet, meet, meet, meet]
            stuck, on = [0.0] * 4, [1, 1, 0.75, 0.75]
            five = st["clap"] if int(pos) % 2 else 0.0

    def ease(name, to, slow):
        st[name] += (np.asarray(to, float) - st[name]) * (1 - np.exp(-beats / slow))

    ease("arm", arm, 0.35), ease("wag", aim, 0.16), ease("ear", stuck, 0.18), ease("bright", on, 0.3)
    ease("red", np.asarray(red) * min(1.0, k["blush"]), 0.7)
    big = 0.17 + (0.06 if chorus else 0) + 0.05 * st["clap"]
    ease("hand", np.full(4, big * k["keen"]), 0.12)
    st["fly"] += beats / 1.6
    names = ("mint", "coral", "lemon", "lilac")
    lively = min(1.0, 3 * f.energy)
    scratch = 0.045 * np.sin(2 * np.pi * pos * 2)

    for j, w in enumerate(st["who"]):
        on_ = st["bright"][j] * lively
        if on_ < 0.02:
            continue
        r, e, tall = st["red"][j], st["ear"][j], st["arm"][j]
        ink = c[names[j]] * (1 - r) + c["blush"] * r
        # The arm: a sleeve to the elbow, brighter above it, pumped by the bass
        hgt = w["h"]
        sleeve = np.clip((tall - hgt) / 0.03, 0, 1)
        elbow = (0.62 - 0.2 * ear.rumble) * tall  # the bass pumps the forearm longer
        level = sleeve * (hgt > elbow) * (0.4 + 0.4 * ear.rumble) * (1 - e)
        # An ear-scratch: the hand folded on to the post, going up and down
        level = np.maximum(level, e * bump(hgt - tall * 0.8 - scratch, 0.13) * (0.75 + 0.25 * st["glow"]))
        rgb[w["arm"]] += (on_ * level)[:, None] * ink
        # The hand, with gaps between its fingers
        if tall > 0.8 and e < 0.9:
            d = w["u"] - st["wag"][j]
            half = st["hand"][j]
            fingers = np.where(np.abs((d / half * 2) % 1 - 0.5) < 0.36, 1.0, 0.0)
            hand = bump(d, half) * fingers * (0.62 + 0.38 * max(st["glow"], st["clap"]))
            rgb[w["top"]] += (on_ * (1 - e) * hand)[:, None] * ink
        # The foot stamps on the kick, and a blush runs out over the floor
        step = 0.08 + 0.22 * st["foot"] if s.drive > 0.4 or chorus else 0.08
        floor = bump(w["v"], step) * np.clip(1.6 * st["foot"] - 0.4, 0, 1)
        floor = np.maximum(floor, r * bump(w["v"], 0.9 * r, 0.12) * (0.55 + 0.35 * ear.rumble))
        rgb[w["low"]] += (on_ * floor)[:, None] * ink

    if st["fly"] < 1.3 and not chorus:  # a wave that was never for coral: along the front, round the corner, to lemon
        for j, start in ((0, 0.0), (1, 1.0)):
            w, at = st["who"][j], st["fly"] * 2 - start
            u = w["u"] if j == 0 else -w["u"]
            rgb[w["top"]] += (bump(u - at, 0.16) * lively)[:, None] * c["mint"]
    if five > 0.02:
        w = st["who"][0]
        rgb[w["top"]] += (five * bump(w["u"] - 0.5, 0.1 + 0.3 * (1 - five)))[:, None] * c["five"]
    rgb *= max(s.light, 0.75 * s.hero_light if lone else 0)

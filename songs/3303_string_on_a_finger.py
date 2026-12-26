"""A string tied round a finger so as not to forget. One post alone is the finger, flesh-pink, with red thread wound
under its top corner and a bow lying along the two rails beside it. Every few bars the thread takes another turn, the
bow shrinks, and the fingertip goes plum and throbs on the bassline. Now and then a pale thought sets off along the
floor and goes out before it arrives. The drop is it coming back: the bow slips and shoots away down the rails, the
blood rushes home up the post in warm coral, and the loose thread writes loops in the air. Four bars on
the same thread is strung between two fingers as a cat's cradle that changes hands every bar, and the second drop
starts with that. Then it's forgotten again,
and tied round the next finger."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "07 - I Remember (Shiba San Remix)", "artist": "", "bpm": 123, "seconds": 335}
SWATCHES = {"skin": "#ff9c86", "plum": "#8c0f62", "thread": "#ff0a1e", "coral": "#ff5226", "warm": "#ffd9b8"}
FINGERS = (7, 3, 6, 2)  # top corners, each time the next one
# What the loose thread writes: closed walks from corner to corner, one for each eight bars
LOOPS = ((7, 3, 1, 5), (7, 6, 2, 3), (7, 5, 4, 6), (7, 3, 2, 0, 4, 5), (7, 6, 4, 0, 1, 3))
TURNS = 5


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    thin = (np.abs(xyz) > 1.25).sum(axis=1) >= 2  # only the outer line of each beam: a thread, not a rope
    diagonal = np.zeros(cube.n, bool)
    diagonal[np.flatnonzero(cube.diagonals)] = True
    way, line = {}, {}
    for a in range(8):
        for bit in (4, 2, 1):
            idx, along = cube.route(a, a ^ bit)
            way[a, a ^ bit] = idx[~diagonal[idx]], along[~diagonal[idx]].astype(np.float32)
            keep = thin[idx] & ~diagonal[idx]
            line[a, a ^ bit] = idx[keep], along[keep].astype(np.float32)
    turn = {}
    for top in FINGERS:
        idx, _ = way[top ^ 2, top]
        c = cube.corner_xyz[top] * (1.15 / np.abs(cube.corner_xyz[top]))
        turn[top] = (np.arctan2(xyz[idx, 2] - c[2], xyz[idx, 0] - c[0]) / (2 * np.pi)).astype(np.float32)
    return {"hero": Hero("bass", 45, 240), "score": Score(), "way": way, "line": line, "turn": turn,
            "finger": 0, "tight": 0.0, "wound": 0.0, "loose": 0.0, "free": 99.0, "walk": 0.0, "blood": [],
            "tap": 0, "tapped": 9.0, "thought": 9.0, "path": (5, 1, 0), "far": 0.6,
            "swap": 0.0, "pull": 0.0, "rest": 0.0, "tied": 0.0, "times": 0}


def lay(rgb, idx, tone, light):
    rgb[idx] += tone * light[:, None].astype(np.float32)


def write(rgb, line, loop, head, length, tone, tip, light):
    """The thread's loose end, running round a closed walk: a hard red line with a hot end."""
    n = len(loop)
    for leg in range(int(np.floor(head - length)), int(np.floor(head)) + 1):
        idx, along = line[loop[leg % n], loop[(leg + 1) % n]]
        behind = head - (leg + along)
        body = np.clip(behind * 30, 0, 1) * np.clip((length - behind) * 6, 0, 1)
        hot = np.clip(1 - behind / 0.09, 0, 1) * (behind > 0)
        lay(rgb, idx, tone, body * light)
        lay(rgb, idx, tip, hot * light)


def render(f, rgb):
    st, c = f.state, f.colour
    h, way, line = st["hero"], st["way"], st["line"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(loose=0.0, free=99.0, blood=[], thought=9.0, tapped=9.0, tight=0.0, wound=0.0, rest=0.0, tied=0.0)
        if f.track and f.track.duration and (f.track.elapsed or 0) > 0.4 * f.track.duration:
            st.update(times=1, tight=2.0, wound=3.0, tied=130.0)  # mixed in late: it's half remembered already
    # The weight coming back after a rest slips the knot, and so does a thread that's been tight for too long
    st["rest"] = max(st["rest"], s.calm)
    st["tied"] += beats * (s.ear.drive > 0.6)
    back = s.ear.drop or s.ear.beat and (st["rest"] > 4 and s.ear.drive > 0.45 or st["tied"] > 160)
    if s.drop or back and not st["loose"]:
        st["times"] += st["free"] > 4 or not st["loose"]
        st.update(loose=1.0, free=0.0, walk=0.0, blood=[], swap=0.0, pull=0.0)
    st["free"] = min(999.0, st["free"] + beats)
    if st["loose"] and (s.calm > 6 and st["free"] > 16 or st["free"] > 128):  # it's gone again: tie it round the next finger
        st.update(loose=0.0, finger=(st["finger"] + 1) % 4, tight=0.0, wound=0.0, thought=9.0, rest=0.0, tied=0.0)
    top = FINGERS[st["finger"]]
    root = top ^ 2
    post, up = way[root, top]
    level = h.level

    if not st["loose"]:
        # --- the finger, tied. A turn tighter every six bars while anything plays
        st["tight"] = min(TURNS - 1.0, st["tight"] + beats / 24 * (f.energy > 0.05))
        whole = np.floor(st["tight"]) + 1
        st["wound"] += (whole - st["wound"]) * (1 - np.exp(-beats / 0.8))
        wound, pinch = st["wound"], np.clip(st["wound"] / TURNS, 0, 1)
        knot = 0.86
        below = np.clip((knot - up) * 60, 0, 1)
        # Skin goes paler and thinner as it tightens, and the pulse only gets as far as the thread
        beat = np.exp(-np.square((up - knot * min(1.0, 1.3 * (1 - s.ear.thump))) / 0.10))
        skin = below * (0.30 - 0.12 * pinch + 0.25 * beat * s.drive * (up < knot))
        lay(rgb, post, c["skin"], skin)
        # Turns of thread, each one a slant round the post
        coil = (knot - 0.03 - up + 0.035 * st["turn"][top]) / 0.052
        on = (coil > 0) & (coil < wound) & (coil % 1.0 < 0.42)
        rgb[post[on]] = c["thread"] * (0.75 + 0.25 * s.ear.crack)
        # The bow: two loops along the rails, pulled smaller with each turn, twitching on the snare
        size = 0.46 - 0.24 * pinch + 0.03 * s.ear.crack
        for bit in (4, 1):
            idx, along = way[top, top ^ bit]
            thin, slim = line[top, top ^ bit]
            bulge = (along > size * 0.62) & (along < size)
            lay(rgb, idx, c["thread"], 0.85 * bulge)
            lay(rgb, thin, c["thread"], 0.85 * ((slim > 0.12) & (slim <= size * 0.62)))
        rgb *= s.light * (0.5 + 0.5 * min(1.0, s.ear.drive))
        # A thought sets off along the floor, gets a little further each time, and is gone
        if s.ear.beat and s.ear.beats % 8 == 0 and st["thought"] > 6:
            bits = f.cube.rng.permutation([4, 1])
            a = root ^ int(bits[0])
            st.update(thought=0.0, path=(root, a, a ^ int(bits[1])), far=0.7 + 0.25 * whole)
        if st["thought"] < 6:
            st["thought"] += beats
            at = st["far"] * (1 - np.exp(-st["thought"] / 1.6))
            fade = np.clip((5.5 - st["thought"]) / 1.5, 0, 1) * s.light
            for leg in (0, 1):
                idx, along = line[st["path"][leg], st["path"][leg + 1]]
                lay(rgb, idx, c["warm"], 0.8 * fade * np.clip(1.5 - np.abs(leg + along - at) / 0.035, 0, 1))
        # The other three fingers drum the table while it tries to remember
        if s.ear.beat and whole >= 2:
            st["tap"], st["tapped"] = (st["tap"] + 1) % 3, 0.0
        st["tapped"] += beats
        other = [t for t in FINGERS if t != top][st["tap"]]
        idx, along = way[other ^ 2, other]
        hit = 0.45 * np.exp(-st["tapped"] / 0.35) * s.light * (whole >= 2)
        lay(rgb, idx, c["skin"], hit * (along < 0.20))
        # The hero last: the tip fills with every bass note and can't let it go
        tip = np.clip((up - knot) * 60, 0, 1)
        hue = c["skin"] + (c["plum"] - c["skin"]) * pinch
        lay(rgb, post, hue, tip * (0.22 + (0.85 + 0.5 * pinch) * level) * s.hero_light)
        return

    # --- it comes back -----------------------------------------------------------------------
    t = st["free"]
    st["walk"] += beats * (1.0 + 1.0 * np.exp(-t / 6))
    if h.note:
        st["blood"] = st["blood"][-4:] + [[0.0, 0.5 + 0.5 * level]]
    rush = 2.4 * t  # how far up the blood has got: 1 is the tip, 2 is the end of both rails
    cradle = (st["times"] % 2 == 0) != (int(t // 16) % 2 == 1)
    ebb = 0.35 + 0.65 * np.exp(-t / 10)
    hands = (top, top ^ 5) if cradle else (top,)
    for hand in hands:
        idx, along = way[hand ^ 2, hand]
        full = np.clip((rush - along) * 20, 0, 1)
        front = np.clip(1.5 - np.abs(rush - along) / 0.08, 0, 1)
        lay(rgb, idx, c["coral"], full * (0.22 + 0.55 * np.exp(-t / 6) + 0.20 * level))
        lay(rgb, idx, c["warm"], front)
        glow = np.zeros(len(along), np.float32)
        for one in st["blood"]:  # the hero: each bass note goes home up the finger
            glow = np.maximum(glow, one[1] * np.clip(1.5 - np.abs(along - 1.25 * one[0]) / 0.11, 0, 1))
        lay(rgb, idx, c["coral"] * 0.5 + c["warm"] * 0.5, 1.1 * glow * s.hero_light)
    for one in st["blood"]:
        one[0] += beats
    # The blush goes on past the tip along both rails, then draws back
    for bit in (4, 1):
        idx, along = way[top, top ^ bit]
        reach = min(rush - 1, 0.18 + 0.85 * np.exp(-max(0.0, t - 2) / 5))
        lay(rgb, idx, c["coral"], 0.75 * ebb * np.clip((reach - along) * 25, 0, 1))
        if t < 2:  # and the bow is pulled away ahead of it
            idx, along = line[top, top ^ bit]
            lay(rgb, idx, c["thread"], np.clip(1.5 - np.abs(along - 0.25 - 0.9 * t) / 0.18, 0, 1))
    if not cradle:
        loop = LOOPS[(int(t // 32) + st["times"] - 1) % len(LOOPS)]
        turned = FINGERS[0] ^ top  # the same loops, started from this finger
        write(rgb, line, [k ^ turned for k in loop], st["walk"], min(3.2, 0.4 + st["walk"]), c["thread"], c["warm"], 1.0)
    else:
        # Thread held between two hands: one pair of rails above, the crossing pair below, then the other way
        if s.ear.beat and s.ear.beats % 4 == 0:
            st["swap"] = 1.0 - round(st["swap"])
            st["pull"] = 0.0
        st["pull"] = st["pull"] + beats
        pull = min(1.0, st["pull"] / 0.8)
        pull = pull * pull * (3 - 2 * pull)
        x, z = (4, 1) if round(st["swap"]) else (1, 4)
        strung = [(top, top ^ x), (top ^ 5, top ^ 5 ^ x), (root, root ^ z), (root ^ 5, root ^ 5 ^ z)]
        for a, b in strung:
            idx, along = line[a, b]
            lay(rgb, idx, c["thread"], 0.95 * np.clip((pull * 1.03 - along) * 25, 0, 1))
            lay(rgb, idx, c["warm"], np.clip(1.5 - np.abs(pull - along) / 0.04, 0, 1) * (pull < 1))
        for a in (top ^ x, top ^ 5 ^ x):  # and it drops from the top to the floor at the two empty corners
            idx, along = line[a, a ^ 2]
            lay(rgb, idx, c["thread"], 0.8 * (np.abs(along - 0.5) < 0.5 * pull))
    rgb *= s.light if t > 20 else 1.0

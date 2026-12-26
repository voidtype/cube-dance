"""The rubber pencil trick. One lemon stick with a pink eraser, held at one end, is wagged until it looks
soft: the light snakes between the chords of a front post and leaves the blurred fan the eye sees. The bass
does the wagging. When the beat is on, pairs of front sticks swap on every beat, and each snare cracks them
like glow sticks: a white break in the middle and lime running out of it both ways. The drop cracks the very
first stick, lime floods the whole frame from that break, and behind it a dozen sticks are wagging.
Later scenes snap every stick in two, with both halves flapping, or turn the liquid and the wood around.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "3578603_Wiggle_Sticks_Original_Mix", "artist": "", "bpm": 215.8, "seconds": 320}
SWATCHES = {"lemon": "#ffd900", "lime": "#4dff00", "eraser": "#ff4f8b", "crack": "#f4ffd8"}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    side = np.where(p >= 0, 1, -1)
    row = np.arange(cube.n)
    u = np.clip(0.5 + p[row, axis] / 2.7, 0, 1)
    # Wag sideways on posts and depth rails, up and down on rails that run across
    over = np.where(axis == 0, 1, 0)
    v = (p[row, over] - side[row, over] * 1.18) / 0.17
    other = np.where(axis == 2, 1, 2)
    kind = axis * 4 + (side[row, over] > 0) * 2 + (side[row, other] > 0)
    # stick: 0 left post, 1 right post, 2 bottom rail, 3 top rail, all at the front, then the eight behind
    order = {5: 0, 7: 1, 1: 2, 3: 3, 4: 4, 6: 5, 0: 6, 2: 7, 8: 8, 9: 9, 10: 10, 11: 11}
    stick = np.array([order[int(k)] for k in kind])
    flip = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1], bool)[stick]  # which end is held
    u = np.where(flip, 1 - u, u).astype(np.float32)
    first = np.array([-1.2, 0.0, 1.2], np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "u": u, "v": v.astype(np.float32),
            "stick": stick, "far": np.linalg.norm(p - first, axis=1).astype(np.float32),
            "on": np.zeros(12), "swing": np.zeros(12), "phase": np.arange(12) * 0.9, "lime": np.full(12, 9.0),
            "turn": 0, "bend": 0.5, "kick": 0.0, "flood": 99.0, "rested": False}


# which front pair wags on which beat, with the sticks behind it
PAIRS = np.array([[1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1]], float)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["lime"][:] = 9.0
        st["flood"] = 99.0
    alive = min(1.0, 4 * f.energy)
    loud = s.drive > 0.7
    # The weight came back after a rest: crack the first stick, whether or not the deck calls it a drop
    st["rested"] = st["rested"] or s.calm > 10
    burst = (s.drop or st["rested"] and loud and ear.beat) and st["flood"] > 24
    if burst:
        st["rested"] = False
    scene = s.scene % 4 if s.drops else s.opened // 32 % 2 * 2

    if ear.beat:
        st["turn"] += 1
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 0.45)
    goal = np.zeros(12)
    if st["flood"] < 8 or burst:
        goal[:] = 0.95
    elif loud:
        goal[:] = PAIRS[st["turn"] % 2]
        if scene == 1:  # all four at the front at once, the rest wait
            goal[:4], goal[4:] = 0.95, 0.0
        elif scene == 3:
            goal[:4] = 0.35 + 0.65 * goal[:4]
    else:  # one stick, then its partner
        goal[0] = 1.0
        goal[1] = 0.8 * (s.calm > 24)
    st["on"] += (goal - st["on"]) * (1 - np.exp(-beats / np.where(goal > st["on"], 0.08, 0.35)))

    if ear.snap and loud and st["lime"].min() > 0.8:
        hit = goal > 0.5
        st["lime"][hit] = 0.0
    st["lime"] += beats
    if burst:
        st["flood"] = 0.0
        st["lime"][:] = 9.0
    st["flood"] += beats

    # The bass bends it: louder is wider and quicker
    st["bend"] += (0.55 + 0.75 * h.level + 0.35 * st["kick"] - st["bend"]) * (1 - np.exp(-beats / 0.12))
    st["phase"] += np.pi * beats * (0.9 + 0.5 * h.level + 0.5 * loud) * np.where(np.arange(12) % 2, -1, 1)

    k, u, v = st["stick"], st["u"], st["v"]
    snapped = scene == 3 and loud and st["flood"] >= 8
    reach = 1 - np.abs(2 * u - 1) if snapped else u
    swing = st["bend"] * (0.15 + 1.3 * reach)
    bow = swing * np.sin(st["phase"].astype(np.float32)[k] - 5.2 * reach)
    on = st["on"].astype(np.float32)[k] * alive
    body = np.clip((0.56 - np.abs(v - bow)) / 0.14, 0, 1) * on
    blur = np.clip((swing + 0.35 - np.abs(v)) / 0.3, 0, 1) * on * 0.10
    if snapped:
        body = body * (reach < 0.93)
    tip = np.clip((u - 0.87) / 0.02, 0, 1) * (not snapped)

    # Lime out of the break, both ways along the stick
    age = st["lime"].astype(np.float32)[k]
    mid = np.abs(2 * u - 1)
    front = age * 2.6
    wet = np.clip((front - mid) / 0.1, 0, 1) * np.exp(-np.maximum(age - 0.3, 0) / 0.28)
    break_ = np.clip((0.13 - mid) / 0.04, 0, 1) * np.exp(-age / 0.22)

    wood, juice = (c["lime"], c["lemon"]) if scene == 2 and s.drops else (c["lemon"], c["lime"])
    power = 0.72 + 0.28 * max(h.level, st["kick"])
    stay = 1 - 0.8 * wet
    rgb += np.multiply.outer((body * power + blur) * (1 - tip) * stay, wood)
    rgb += np.multiply.outer((body * power + blur) * tip, c["eraser"])
    rgb += np.multiply.outer(wet * (0.35 + 0.6 * (np.abs(v) > 0.5)) * (on * 0.5 + 0.5) * alive, juice)

    if st["flood"] < 12:
        edge = st["flood"] * 1.7
        gap = edge - st["far"]
        pool = np.clip(gap / 0.12, 0, 1) * np.exp(-np.maximum(gap, 0) / 2.2) * np.exp(-st["flood"] / 5)
        rgb *= (1 - 0.75 * pool)[:, None]
        rgb += np.multiply.outer(pool * 0.95, c["lime"])
        lip = np.clip(1 - np.abs(gap - 0.1) / 0.16, 0, 1) * (st["flood"] < 3)
        rgb += np.multiply.outer(lip, c["crack"])
    rgb *= s.light
    rgb += np.multiply.outer(break_ * alive * s.hero_light, c["crack"])

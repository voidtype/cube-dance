"""A coat turned to its other side. Sober charcoal herringbone hangs on the front of the cube, and at one corner the cloth
lifts, shows tangerine lining, thinks, and drops back. In a breakdown each lift goes higher bar by bar until the crease runs
right across the diagonal, then it falls and another corner tries. The drop rips the coat open along that diagonal: tangerine
on one side of a white crease, petrol silk on the other, never one alone. Every eight beats the whole cut swings half a turn
so the two change places, and each kick shoves the crease across. The other faces fold over behind it, woven.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7584198_Turn_Over_Original_Mix", "artist": "", "bpm": 125.0, "seconds": 531}
SWATCHES = {"charcoal": "#5a6a80", "tangerine": "#ff5200", "satin": "#ffb060", "petrol": "#00d2b4", "thread": "#fff2d8"}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    half = float(np.abs(cube.corner_xyz).max())
    fx, fy, fz = (np.clip(.5 + v / (2 * half), 0, 1) for v in (x, y, z))
    front, back = z > half - .4, z < .4 - half
    left = ~front & ~back & (x < 0)
    right = ~front & ~back & (x >= 0)
    faces = []
    for mask, across in ((front, fx), (left, 1 - fz), (right, 1 - fz), (back, fx)):
        idx = np.flatnonzero(mask)
        u, v = across[idx], fy[idx]
        # Herringbone cut big enough to read from the back of the crowd
        weave = ((v * 5 + np.abs((u * 2.5) % 1 * 2 - 1)) % 1 < .42).astype(np.float32)
        faces.append((idx, u, v, weave))
    return {"hero": Hero("stab", 300, 2000), "score": Score(fade=False), "at": Place(cube), "faces": faces,
            "lift": np.zeros(4), "goal": np.zeros(4), "hold": np.zeros(4), "turn": np.full(4, -9.),
            "wait": np.full(4, 99.), "top": [0] * 4, "next": [1] * 4, "from": [0, 1, 0, 1],
            "fast": 0.0, "slow": 0.0, "usual": 0.0, "most": 1e-3, "quiet": 0.0, "heard": 0.0, "swing": 0.0, "goes": 0, "tries": 0,
            "busy": False, "hush": 1.0,
            "count": 0, "flash": 0.0, "rest": 0.0, "since": 999.0, "drops": 0, "pace": 4.0, "show": np.zeros(4)}


def cloth(c, which, weave, solid=False):
    if which == 0:
        return (weave * .60)[:, None] * c["charcoal"]
    if which == 1:
        return np.full((len(weave), 1), .80, np.float32) * c["tangerine"]
    return (np.ones_like(weave) if solid else weave)[:, None] * .90 * c["petrol"]


def fall(st, f, beats):
    """By ear: True as the full weight lands. It also keeps "busy", whether that weight is there now."""
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else .3 * f.audio.level
    for name, slow in (("fast", .3), ("slow", 2.), ("usual", 8.)):
        st[name] += (now - st[name]) * (1 - np.exp(-beats / slow))
    st["heard"] += beats * (f.energy > .05)
    st["most"] = max(st["slow"], st["most"] * np.exp(-f.dt / 300), .02)
    jump = st["fast"] > .85 * st["most"] and st["fast"] > 1.6 * st["usual"] and st["heard"] > 16
    landed = jump and (not st["busy"] and st["quiet"] > 3 or st["since"] > 32)
    if landed or not st["busy"] and st["slow"] > .85 * st["most"]:
        st["busy"] = True
    elif st["slow"] < .62 * st["most"] and st["since"] > 4:
        st["busy"] = False
    st["quiet"] = 0.0 if st["busy"] else st["quiet"] + beats
    return landed


def front(st, c, ear, h, beats):
    """The big square. Whole and sober in a breakdown but for one corner, cut in two along a diagonal with the beat."""
    idx, u, v, weave = st["faces"][0]
    if not st["busy"]:
        bar = st["quiet"] % 16 // 4                       # a quarter, a half, three quarters, right across
        st["tries"] = int(st["quiet"] // 16)
        goal = (0.0 if st["quiet"] % 16 > 15 else .28 + .24 * bar) + .05 * h.level
        st["lift"][0] += (goal - st["lift"][0]) * (1 - np.exp(-beats / .45))
        k = (0, 3, 1, 2)[st["tries"] % 4]
        d = ((u if k & 1 else 1 - u) + (v if k & 2 else 1 - v)) / 2
        q = .5 * min(1.0, st["lift"][0])
        base = cloth(c, 0, weave) * 1.05
        bare = d < q
        base[bare] = (c["tangerine"] + (c["satin"] - c["tangerine"]) * .45 * st["flash"]) * (.72 + .2 * st["flash"])
        gap = np.abs(d - q) if q > .02 else np.full(len(d), 9.0)
    else:
        st["swing"] += (st["goes"] - st["swing"]) * (1 - np.exp(-beats / .30))
        way = np.pi * (.25 + st["swing"])
        shove = (.05 + .13 * (st["count"] % 16) / 16) * ear.thump * (1 if st["count"] % 2 else -1)
        off = ((u - .5) * np.cos(way) + (v - .5) * np.sin(way)) * .7071 - .35 * shove
        loud = st["since"] < 64
        one = cloth(c, 1, weave, solid=True) * 1.15
        two = cloth(c, 2, weave, solid=True) if loud else cloth(c, 0, weave) * 1.3
        if not loud and st["count"] // 32 % 2:
            one = cloth(c, 2, weave, solid=True)
        base = np.where((off > 0)[:, None], one, two) * (.82 + .18 * ear.thump)
        one_side = off > 0
        base += (c["satin"] - base) * (.40 * st["flash"] * one_side)[:, None] * (loud or st["count"] // 32 % 2 == 0)
        gap = np.abs(off)
        torn = st["since"] / .7                           # ripped open from the crease outwards
        if torn < 1:
            base[gap > .06 + .5 * torn] = 0
    crease = np.clip(1.5 - gap / .016, 0, 1)[:, None]
    base += (c["thread"] - base) * crease * (.6 + .4 * st["flash"])
    return idx, base


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"]
    s.follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    lift, goal, hold, turn = st["lift"], st["goal"], st["hold"], st["turn"]
    wait, top, after = st["wait"], st["top"], st["next"]
    if f.discontinuity:
        lift[:] = goal[:] = hold[:] = 0
        turn[:], wait[:], top[:] = -9, 99, [0] * 4
        st["count"], st["rest"], st["since"], st["drops"] = 0, 0.0, 999.0, 0
        st["busy"], st["quiet"], st["heard"], st["fast"], st["slow"], st["usual"], st["most"] = False, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-3
    landed = fall(st, f, beats)
    busy = st["busy"]
    alive = min(1.0, (ear.rumble + ear.voice) / .30)     # the held breath before a drop goes dark
    st["hush"] += (alive - st["hush"]) * (1 - np.exp(-beats / (.05 if alive > st["hush"] else .3)))
    st["rest"] = 0.0 if busy else st["rest"] + beats
    st["since"] = 0.0 if landed else min(999.0, st["since"] + beats)
    loud = st["since"] < 64      # sixteen bars with the lining outward
    st["flash"] *= np.exp(-beats / .4)
    hold -= beats
    wait -= beats
    if landed:
        st["count"], st["pace"] = 0, 1.2     # straight over, no stopping to think
        st["drops"] += 1
        st["goes"] += 1
        after[:] = [1] * 4
        top[:] = [0] * 4
        turn[:], wait[:] = -9, (0, .5, .5, 1)
    elif not busy and st["rest"] > 2 and top[0] and turn[0] < 0 and wait[0] > 90:
        after[:] = [0] * 4                   # the beat has gone: sober side out again
        st["pace"] = 4.0
        wait[:] = 0
    elif ear.beat and busy:
        st["count"] += 1
        if st["count"] % (8 if loud else 16) == 0:
            st["goes"] += 1                  # the two sides change places
        n, every = st["count"], 8 if loud else 16
        if n % every == 0:
            for i in range(4):
                after[i] = (1 if top[i] == 2 else 2) if loud else (0 if top[i] else 1)
            st["pace"] = 7.0
            wait[:] = (0, 1, 2, 2) if n // every % 2 else (0, 2, 1, 2)
    # On the other faces each snare lifts a corner, higher as the eight bars go by
    climb = .42 + .50 * (st["count"] % 16) / 16
    if busy and ear.snap:
        goal[1:], hold[1:] = climb, .5
    if h.note:
        st["flash"] = 1.0
    goal[hold < 0] = 0
    lift[1:] += ((goal - lift) * (1 - np.exp(-beats / np.where(goal > lift, .09, .35))))[1:]
    start = wait <= 0
    turn[start], wait[start] = 0.0, 99
    turn[turn >= 0] += beats / st["pace"]
    # The front always hangs there. The sides turn over behind it after a drop, the back only on the hit.
    want = np.array([1.0, busy and loud, busy and loud, busy and st["since"] < 4])
    st["show"] += (want - st["show"]) * (1 - np.exp(-beats / .3))

    rest = .75 if loud else .60
    for i, (idx, u, v, weave) in enumerate(st["faces"]):
        if turn[i] >= 1:
            top[i], turn[i], goal[i] = after[i], -9, 0
            lift[i] *= i == 0
            st["from"][i] = (st["from"][i] + 1) % 4
        if i == 0:
            idx, base = front(st, c, ear, h, beats)
            rgb[idx] = base
            continue
        if st["show"][i] < .03:
            continue
        folding, t = turn[i] >= 0, turn[i]
        if folding:   # half over, a pause as a triangle, then the rest
            a, b = min(1.0, t / .3), np.clip((t - .7) / .3, 0, 1)
            q = .5 * a * a * (3 - 2 * a) + .5 * b * b * (3 - 2 * b)
        else:
            q = lift[i] * .5
        corner = st["from"][i]
        under = after[i] if folding else 1 if top[i] != 1 else 2 if loud else 0
        # Loud sides carry herringbone only, so the front stays the boldest
        base = cloth(c, top[i], weave, solid=False)
        if top[i] == 1:
            base = base * weave[:, None]
        base *= rest * (.8 + .35 * ear.thump * busy)
        two = loud and st["drops"] % 2 == 0 and not folding
        for k in (corner, corner ^ 3) if two else (corner,):
            if q < .01:
                continue
            a, b = u if k & 1 else 1 - u, v if k & 2 else 1 - v
            d = (a + b) / 2
            bare = d < q
            if folding:   # the old side slides off, so the pause is a solid half with nothing beside it
                base[~bare] *= max(0.0, 1 - t / .3)
            # Where the cloth has lifted, its lining
            lining = cloth(c, under, weave[bare], solid=False)
            if under == 1:
                lining = lining * weave[bare][:, None]
            base[bare] = lining * (1.1 if busy else .8)
            crease = np.clip(1.5 - np.abs(d - q) / .016, 0, 1)[:, None]
            base += (c["thread"] - base) * crease * (.55 + .45 * st["flash"])
        rgb[idx] = base * st["show"][i]
    rgb *= st["hush"] * s.light

"""A coat turned to its other side. Sober charcoal herringbone hangs on the cube, and at one corner the cloth lifts, shows
tangerine lining, thinks, and drops back. The lifts get higher through every eight bars, until the crease runs right across
the diagonal: the square stops there as a solid triangle with nothing beside it, then falls open on its other side, front
first and then face after face. A breakdown is one slow corner held up by the stabs. The drop turns the coat tangerine
side out, and from then on it flips between tangerine and petrol silk; every other drop lifts two corners at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7584198_Turn_Over_Original_Mix", "artist": "", "bpm": 125.0, "seconds": 531}
SWATCHES = {"charcoal": "#5a6a80", "tangerine": "#ff5200", "satin": "#ffb060", "petrol": "#00a08c", "thread": "#fff2d8"}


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
            "busy": False, "hush": 1.0, "breath": 99.0, "heavy": 0.0, "count": 0, "flash": 0.0, "rest": 0.0, "since": 999.0, "drops": 0, "pace": 4.0, "show": np.zeros(4)}


def cloth(c, which, weave, solid=False):
    if which == 0:
        return (weave * .60)[:, None] * c["charcoal"]
    if which == 1:
        return np.full((len(weave), 1), .80, np.float32) * c["tangerine"]
    return (np.ones_like(weave) if solid else weave)[:, None] * .80 * c["petrol"]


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
    # Full weight for half a beat is the drop. Out of a held breath, the first hit is enough.
    st["breath"] = 0.0 if st["hush"] < .35 else st["breath"] + beats
    st["heavy"] = st["heavy"] + beats if ear.drive > .85 else 0.0
    if st["heavy"] > .5 or st["breath"] < 3 and ear.drive > .7:
        st["busy"] = True
    elif ear.drive < .35:
        st["busy"] = False
    busy = st["busy"]
    alive = min(1.0, (ear.rumble + ear.voice) / .30)     # the held breath before a drop goes dark
    st["hush"] += (alive - st["hush"]) * (1 - np.exp(-beats / (.05 if alive > st["hush"] else .3)))
    # The beat coming back after eight quiet beats is the drop, whether or not a deck says so
    landed = busy and st["rest"] > 6
    st["rest"] = 0.0 if landed else st["rest"] + beats if not busy else max(0.0, st["rest"] - beats)
    st["since"] = 0.0 if landed else min(999.0, st["since"] + beats)
    loud = st["since"] < 64      # sixteen bars with the lining outward
    st["flash"] *= np.exp(-beats / .4)
    hold -= beats
    wait -= beats
    if landed:
        st["count"], st["pace"] = 0, 1.2     # straight over, no stopping to think
        st["drops"] += 1
        after[:] = [1] * 4
        top[:] = [0] * 4
        turn[:], wait[:] = -9, (0, .5, .5, 1)
    elif not busy and st["rest"] > 2 and top[0] and turn[0] < 0 and wait[0] > 90:
        after[:] = [0] * 4                   # the beat has gone: sober side out again
        st["pace"] = 4.0
        wait[:] = 0
    elif ear.beat and busy:
        st["count"] += 1
        n, every = st["count"], 8 if loud else 16
        if n % every == 0:
            for i in range(4):
                after[i] = (1 if top[i] == 2 else 2) if loud else (0 if top[i] else 1)
            st["pace"] = 7.0
            wait[:] = (0, 1, 2, 2) if n // every % 2 else (0, 2, 1, 2)
    # Each kick lifts a corner, higher as the eight bars go by. Snares lift the sides.
    climb = .42 + .50 * (st["count"] % 16) / 16
    if busy and ear.kick:
        goal[0], hold[0] = climb, .42
    if busy and ear.snap:
        goal[1:], hold[1:] = climb, .5
    if not busy:
        goal[0], hold[0] = .22 + .34 * h.held + .22 * h.level, .5   # it thinks
    if h.note:
        st["flash"] = 1.0
    goal[hold < 0] = 0
    lift += (goal - lift) * (1 - np.exp(-beats / np.where(goal > lift, .09 if busy else .9, .35 if busy else 1.2)))
    start = wait <= 0
    turn[start], wait[start] = 0.0, 99
    turn[turn >= 0] += beats / st["pace"]
    # The front always hangs there. The sides come in with the beat, the back only for a drop.
    want = np.array([1.0, busy, busy, busy and st["since"] < 16])
    st["show"] += (want - st["show"]) * (1 - np.exp(-beats / .3))

    rest = (.95 if loud else .85) if busy else .50
    for i, (idx, u, v, weave) in enumerate(st["faces"]):
        if turn[i] >= 1:
            top[i], turn[i], lift[i], goal[i] = after[i], -9, 0, 0
            st["from"][i] = (st["from"][i] + 1) % 4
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
        base = cloth(c, top[i], weave, solid=not i)
        if i and top[i] == 1:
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
            # Where the cloth has lifted, its lining: solid at the front, woven on the sides
            lining = cloth(c, under, weave[bare], solid=not i)
            if i and under == 1:
                lining = lining * weave[bare][:, None]
            if under == 1:
                lining = lining + (c["satin"] - lining) * (.45 * st["flash"] * (not i))
            base[bare] = lining * (1.1 if busy else .8)
            crease = np.clip(1.5 - np.abs(d - q) / .016, 0, 1)[:, None]
            base += (c["thread"] - base) * crease * (.55 + .45 * st["flash"])
        rgb[idx] = base * st["show"][i]
    rgb *= st["hush"] * s.light

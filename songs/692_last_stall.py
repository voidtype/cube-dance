"""The last stall at the market packs up. A string of warm bulbs hangs along the roof, and each time the voice
is heard one more is unscrewed: it flares white in the hand and goes out.

Drop: somebody lets go of the canvas. The frame is a striped awning, tobacco and teal, and a heavy hem of
darkness falls through it until one post is left lit, breathing with the bass. Then the job goes on, eight bars
at a time: poles slide down out of the corners and are laid along the floor, a loaded trolley lurches round the
bottom rail, the canvas is folded in half, and half again. The second time the canvas slips off one corner first
and it's the post next to it that stays lit, in cold teal.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "When I Go", "artist": "Ivy Lab", "bpm": 176, "seconds": 204}
SWATCHES = {"tobacco": "#a04a10", "bulb": "#ffa03c", "hot": "#fff0d4", "teal": "#0f7f86", "cold": "#7ff0e6"}
BULBS = 16
ROOF, FLOOR = (2, 3, 7, 6), (0, 1, 5, 4)


def setup(cube):
    ring = []
    for corners in (ROOF, FLOOR):         # a tape measure round the roof and one round the floor, 0 to 4
        u = np.full(cube.n, 99.0, np.float32)
        for k in range(4):
            idx, along = cube.route(corners[k], corners[(k + 1) % 4])
            keep = ~cube.corners[idx]
            u[idx[keep]] = k + along[keep]
        idx = np.flatnonzero(u < 90)
        ring.append((idx, u[idx]))
    idx, u = ring[0]
    j = np.floor(u * 4).astype(int) % BULBS
    glass = np.abs(u * 4 % 1 - 0.5) < 0.19    # each bulb is a hand's width of light
    poles = []
    for k in range(4):                    # down a post, then on along the floor
        a, y = cube.route(ROOF[k], FLOOR[k])
        b, x = cube.route(FLOOR[k], FLOOR[(k + 1) % 4])
        keep = ~cube.corners[b]
        poles.append((np.concatenate((a, b[keep])), np.concatenate((y, 1 + x[keep])).astype(np.float32)))
    at = Place(cube)
    posts = [cube.route(FLOOR[k], ROOF[k]) for k in range(4)]
    stripe = (at.around * 20 % 1 < 0.5)
    return {"hero": Hero("voice", 330, 900), "score": Score(), "at": at, "floor": ring[1],
            "glass": (idx[glass], j[glass]), "order": cube.rng.permutation(BULBS), "in": np.ones(BULBS),
            "flare": np.zeros(BULBS), "out": 0, "rest": 0.0, "poles": poles, "slid": np.zeros(4), "speed": np.zeros(4),
            "down": np.zeros(4, bool), "clank": np.zeros(4), "turn": 0, "posts": posts, "stripe": stripe,
            "fall": 99.0, "falls": 0, "begun": False, "scene": -1, "in_scene": 0.0, "cart": 0.0, "push": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["in"][:], st["flare"][:], st["out"], st["fall"], st["scene"], st["falls"] = 1, 0, 0, 99.0, -1, 0
        st["slid"][:], st["speed"][:], st["down"][:], st["begun"] = 0, 0, False, False
    alive = 0.2 + 0.8 * min(1.0, 3 * f.energy)
    voice = 0.45 + 0.65 * h.level

    # --- which job is being done
    if s.drops or s.opened > 64 or st["out"] >= BULBS and st["rest"] < -3:
        st["begun"] = True                # the bulbs are all out, so on to the poles
    packing = st["begun"]
    job = s.scene if packing else -1
    if job != st["scene"] or s.drop:
        again = packing and job % 4 == 0 and s.drive > 0.5 and st["fall"] > 16
        if s.drop or again:
            st["fall"] = 0.0
            st["falls"] += 1
        st["scene"], st["in_scene"] = job, 0.0
        st["down"][:] = False
        if job % 4 in (0, 2):
            st["in"][:], st["out"] = 1, 0     # next stall along
    st["in_scene"] += beats
    st["fall"] += beats
    job, t = (job % 4 if packing else -1), st["in_scene"]
    second = st["falls"] % 2 == 0 and st["falls"] > 0
    left = 1 if second else 2             # the post that stays
    lamp, lamp_hot = (c["teal"] * 1.4, c["cold"]) if second else (c["bulb"], c["hot"])

    # --- the poles: let go on the backbeat, land on the floor
    if job == 1 and ear.beat and ear.beats % 4 == 2:
        k = st["turn"] % 4
        st["down"][k] = not st["down"][k]
        st["turn"] += 1
    if job == 1:
        for k in range(4):
            was = st["slid"][k]
            if st["down"][k]:
                st["speed"][k] += 1.3 * beats
                st["slid"][k] = min(1.0, was + st["speed"][k] * beats)
                if was < 1 <= st["slid"][k]:
                    st["clank"][k] = 1.0
            else:
                st["speed"][k] = 0.0
                st["slid"][k] = max(0.0, was - 0.7 * beats)
            st["clank"][k] *= np.exp(-beats / 0.6)
            idx, u = st["poles"][k]
            v = u - st["slid"][k]
            pole = (v > 0.03) & (v < 0.97)
            ends = pole & ((v < 0.10) | (v > 0.90))
            moving = 0 < st["slid"][k] < 1
            rgb[idx[pole]] += c["tobacco"] * float((0.40 + 0.75 * moving + 0.7 * st["clank"][k]) * alive)
            rgb[idx[ends]] += c["bulb"] * float((0.35 + 0.65 * moving + 0.5 * st["clank"][k]) * alive)
    else:
        st["slid"][:], st["speed"][:] = 0, 0

    # --- the trolley, a shove on every beat
    if job == 2:
        if ear.beat:
            st["push"] = 1.0
        st["push"] *= np.exp(-beats / 0.5)
        st["cart"] = (st["cart"] + beats * (0.06 + 0.45 * st["push"])) % 4
        idx, u = st["floor"]
        v = (st["cart"] - u) % 4
        load = (v < 0.62) & (v * 6.45 % 1 < 0.72)
        rgb[idx[load]] += c["tobacco"] * float((0.8 + 0.6 * st["push"]) * alive)
        front = v < 0.10
        rgb[idx[front]] += c["cold"] * float((0.4 + 0.6 * st["push"]) * alive)

    # --- folding the canvas: half, half again
    if job == 3:
        n = int(min(3, t // 8))
        bend = np.clip((t - 8 * n) / 1.5, 0, 1) if n else 1.0
        bend = bend * bend * (3 - 2 * bend)
        size = 1.7 * (0.5**(n - 1) * (1 - bend) + 0.5**n * bend if n else 1.0)
        low = 0.85 - size
        sheet = f.cube.posts & (g.y < 0.85) & (g.y > low)
        tone = np.array([c["teal"], c["tobacco"], c["teal"], c["tobacco"]]) * float((0.55 + 0.45 * ear.rumble) * alive)
        rgb[sheet] += tone[g.quarter[sheet]]
        hem = f.cube.posts & (np.abs(g.y - low) < 0.035)
        rgb[hem] += c["cold"] * float(alive * (1.0 if bend < 1 else 0.6))

    # --- the last post, as tall as the bass is loud
    if job in (0, 2) or job == -1 and st["out"] >= BULBS // 2:
        idx, y = st["posts"][left]
        tall = (0.42 + 0.6 * ear.rumble) if st["fall"] > 6 else 1.1
        post = y < tall
        rgb[idx[post]] += lamp * float((0.5 + 0.35 * ear.rumble) * alive)
        rgb[idx[post & (y > tall - 0.07)]] += lamp_hot * 0.6

    # --- letting go of the canvas
    if st["fall"] < 6:
        fall = st["fall"]
        drop = 1.15 - 2.5 * (fall / 5.5) ** 2.0
        slope = 0.55 * (g.x + g.z) if second else 0.0
        if second:
            drop += 1.1 * (1 - fall / 5.5)
        hem = drop + slope + 0.10 * np.sin(5 * (g.x - g.z) + 3 * fall)
        gap = hem - g.y
        cloth = gap > 0
        fold = 0.75 + 0.25 * np.sin(9 * g.y + 4 * fall)     # it billows on the way down
        shade = (cloth * fold * (0.55 + 0.35 * np.exp(-fall / 1.2))).astype(np.float32)
        rgb[:] = np.where(cloth[:, None], 0, rgb)
        rgb += np.where(st["stripe"][:, None], c["teal"], c["tobacco"]) * (shade * 1.25)[:, None]
        rgb += c["cold"] * ((np.abs(gap) < 0.05) * 0.9)[:, None]
        idx, y = st["posts"][left]                          # the one nobody takes down
        rgb[idx] = lamp * 0.9

    rgb *= s.light
    # --- the bulbs, and the hand that takes them out one by one
    st["rest"] -= beats
    due = h.note or not packing and ear.beat and ear.beats % 2 == 0
    if due and st["rest"] < 0 and st["out"] < BULBS and st["fall"] > 6:
        k = st["order"][st["out"]]
        st["in"][k], st["flare"][k] = 0, 1.0
        st["out"] += 1
        st["rest"] = 0.9
    elif h.note and st["out"] >= BULBS:   # none left: the last one taken out still glows a bit at each word
        st["flare"][st["order"][-1]] = 0.8
    st["flare"] *= np.exp(-beats / 1.1)
    if job in (-1, 0, 2) and st["fall"] > 5:
        idx, j = st["glass"]
        flick = st["flare"][j]
        warm = st["in"][j] * 0.50 * voice
        rgb[idx] = (c["bulb"] * warm[:, None] + (c["hot"] * 1.2) * flick[:, None]) * (alive * s.hero_light)
    elif st["fall"] > 6:                  # with the string down, the voice lights the top of the last post
        idx, y = st["posts"][left]
        near = y > 1 - 0.30 * h.level
        rgb[idx[near]] = c["hot"] * float(min(1.0, 1.1 * h.level) * alive * s.hero_light)

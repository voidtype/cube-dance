"""The tube man outside a used-car yard. One corner of the cube is a fan, and a floppy canary column stands
in its wind: every kick flings him upright, then he folds at the waist, flops along the top of the frame and
now and then slaps the ground at the next corner over. The chords throw his two turquoise sleeves. When the
fan loses its puff in the breakdown he sags to his knees and only the sleeves twitch. Once the beat is
rolling a second man joins him across the front. The drop fills all four corners, all bowing the wrong way with their sleeves tangled. The second time half of them are red.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Big Fun (Remastered)", "artist": "Inner City", "bpm": 122.0, "seconds": 198}
SWATCHES = {"canary": "#ffc400", "sleeve": "#00e6c8", "red": "#ff1e28", "fan": "#1c3cff", "slap": "#fff3c4"}
FEET = (0, 1, 5, 4)  # the bottom corners in order round the cube


def setup(cube):
    at = Place(cube)
    paths = {}
    for p in range(4):
        for d in (0, 1):  # up the post, along the top, down the next post
            q = FEET[(p + (1 if d else -1)) % 4]
            u = np.full(cube.n, 9.0, np.float32)
            for k, (a, b) in enumerate(((FEET[p], FEET[p] + 2), (FEET[p] + 2, q + 2), (q + 2, q))):
                i, along = cube.route(a, b)
                u[i] = np.minimum(u[i], k + along)
            i = np.flatnonzero(u < 9)
            i = i[np.argsort(u[i], kind="stable")]  # in order along him, so a slice is a length of cloth
            thin = i[(at.run[i] % 2 == 1) & (u[i] > 0.4)]
            paths[p, d] = i, u[i], thin, u[thin]
    foot = [np.flatnonzero((at.gaps[:, c] < 0.21) & (at.up < 0.14)) for c in FEET]
    return {"hero": Hero("stab", 300, 1400), "score": Score(), "paths": paths, "foot": foot,
            "head": np.full(4, 0.2), "sleeve": np.zeros((4, 2)), "slap": np.zeros(4), "side": np.zeros(4, int),
            "since": np.full(4, 9.0), "reach": np.full(4, 0.4), "on": np.array([0, 0, 1.0, 0]), "air": 0.0,
            "arm": 0, "puff": 0.0, "wide": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["head"][:], st["sleeve"][:], st["slap"][:], st["since"][:] = 0.2, 0, 0, 9.0
    big = s.storm > 0.45
    scene = (s.scene + (2 if s.drops > 1 else 0)) % 4
    n = ear.beats

    # --- who is standing, and which way each one bows
    if s.drop:
        st["sleeve"][:] = 1.3
    if big:
        crowd = np.ones(4) if scene != 1 else np.array([1, 0.32, 1, 0.32])
    else:
        crowd = np.array([0, 0, 1.0, 0])  # one man, on the front corner
        if s.drive > 0.5 and s.opened > 16:
            crowd[1] = 1.0  # the beat is on, so the yard's other front fan is too
    st["on"] += (crowd - st["on"]) * (1 - np.exp(-beats / (0.12 if s.since < 2 else 0.8)))
    st["since"] += beats
    st["puff"] += (min(1.0, 0.25 + s.opened / 10) * (s.drive > 0.4) - st["puff"]) * (1 - np.exp(-beats / 0.8))
    if ear.beat and s.drive > 0.4:
        for p in range(4):
            if big and scene == 3 and n % 4 != p:
                continue  # flung in turn, the others left hanging
            st["since"][p] = 0.0
            step = n + (p if scene != 2 or not big else 0)  # out of step with each other
            st["reach"][p] = (-0.5, 0.85, -0.35, 1.95)[step % 4]  # to his knees, over the top, or flat on the ground
            turn = (n // 8) % 2
            if big and scene == 2:
                side, st["reach"][p] = (p + turn) % 2, (0.55, 0.3)[n % 2]  # pairs bow until their heads knock
            elif big:
                side = 1 - turn
            else:
                side = turn if p == 2 else 1 - turn  # the two at the front bow to each other, then away
            st["side"][p] = side
    held = 3.2 if big and scene == 3 else 1.0
    fold = np.clip((st["since"] - 0.28) / (0.55 * held), 0, 1)
    goal = 1.0 + st["reach"] * fold * fold * (3 - 2 * fold)
    sag = 0.36 + 0.10 * np.sin(f.t / s.span * 0.8 + np.arange(4)) + 0.25 * h.level
    goal = sag * (1 - st["puff"]) + goal * st["puff"]
    quick = np.where(goal < st["head"], 0.07, 0.05) if s.drive > 0.4 else np.full(4, 0.7)
    was = st["head"].copy()
    st["head"] += (goal - st["head"]) * (1 - np.exp(-beats / quick))
    st["slap"] *= np.exp(-beats / 0.3)
    st["slap"][(was < 2.75) & (st["head"] >= 2.75)] = 1.0

    # --- the chords throw the sleeves
    st["sleeve"] += (0.1 - st["sleeve"]) * (1 - np.exp(-beats / 0.7))
    if h.note:
        st["arm"] += 1
        for p in range(4):
            if not big or p % 2 == st["arm"] % 2:
                st["sleeve"][p, st["arm"] // 2 % 2] = 0.75 + 0.6 * h.pitch
    st["air"] += beats * (0.5 + 0.9 * st["puff"]) * (-1 if f.reverse else 1)

    for p in range(4):
        on = st["on"][p]
        if on < 0.03:
            continue
        head = max(0.12, st["head"][p] * min(1.0, on * 1.05))
        i, u = st["paths"][p, st["side"][p]][:2]
        stop = np.searchsorted(u, head)
        i, u = i[:stop], u[:stop]
        cloth = c["red"] if s.drops > 0 and s.drops % 2 == 0 and p % 2 else c["canary"]
        # Wrinkles run up him with the wind, and there's a crease where he folds
        body = np.where((2.5 * u - st["air"]) % 1.0 < 0.6, 1.0, 0.05)
        if head > 1.15:
            body = body * (np.abs(u - 0.5 * head) > 0.09)
            body *= 1 - 0.8 * min(1.0, 1.6 * (head - 1.15)) * (u < 0.85)  # the air has left his legs
        # The crown of his head is always full
        face = head - u
        crown = np.clip(1 - np.abs(face - 0.06) * 9, 0, 1)
        body = np.maximum(body, crown)
        power = alive * (0.82 + 0.18 * ear.thump) * (1 - 0.30 * h.shine)
        rgb[i] += (body * power).astype(np.float32)[:, None] * cloth
        if st["slap"][p] > 0.03:
            q = (p + (1 if st["side"][p] else -1)) % 4
            rgb[st["foot"][q]] += c["slap"] * (st["slap"][p] * alive * 0.9)
    # The fan itself, a blue breath at his feet
    for p in range(4):
        rgb[st["foot"][p]] += c["fan"] * (0.45 * alive * st["on"][p] * (0.35 + 0.65 * ear.rumble))
    rgb *= s.light

    # --- sleeves, over everything
    for p in range(4):
        on = st["on"][p] if st["on"][p] > 0.6 else 0.0
        if not on:
            continue
        for d in (0, 1):
            reach = st["sleeve"][p, d]
            if reach < 0.2 or d == st["side"][p] and st["head"][p] > 1.2:
                continue  # that arm is under him
            i, u = st["paths"][p, d][2:]
            start = min(1.0, st["head"][p]) - 0.06
            a, b = np.searchsorted(u, (start, start + reach))
            i, v = i[a:b], u[a:b] - start
            tip = np.clip(1 - (reach - v) * 9, 0, 1)
            a = np.maximum((2.5 * v - 1.6 * st["air"]) % 1.0 < 0.7, tip)
            a = (a * alive * s.hero_light * min(1.0, 1.8 * (reach - 0.15))).astype(np.float32)[:, None]
            rgb[i] = rgb[i] * (1 - a) + a * (c["sleeve"] + (c["slap"] - c["sleeve"]) * (0.45 * tip[:, None]))

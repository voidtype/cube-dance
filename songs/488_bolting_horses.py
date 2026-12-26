"""A fairground carousel whose horses have had enough. Cream and scarlet mounts bob on brass poles, carried
round under a scalloped canopy, and every note of the riff makes one of them rear. In the breakdown it winds down
to a night ride with its bulbs lit, then is cranked too fast. On the drop four bolts shear, one after another,
the poles are left bare, and the horses gallop off along the frame in every direction and over the top rail.
Later they find each other and run as one herd, then race in lanes. The second drop starts as the herd."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Animal Rights", "artist": "Deadmau5 & Wolfgang Gartner", "bpm": 128.0, "seconds": 374}
SWATCHES = {"cream": "#ffe2a8", "scarlet": "#ff1408", "brass": "#d98a14", "gold": "#ffc020", "night": "#1c2a9c"}

HORSES = 8
MOUNTS = 6  # on the carousel: with four poles, six are never all behind or all in front
HERD = (0, 1, 3, 2, 6, 7, 5, 4)  # once through every corner and home
LANES = ((0, 2, 6, 4), (5, 7, 3, 1))  # up a post, over the top rail, down, and back along the floor
POSTS = ((0, 2), (1, 3), (5, 7), (4, 6))  # foot and head of each pole


def setup(cube):
    at = Place(cube)
    poles = []
    for foot, head in POSTS:
        idx, along = cube.route(foot, head)
        x, _, z = cube.corner_xyz[foot]
        poles.append((idx, along, np.arctan2(z, x) / (2 * np.pi) % 1.0))
    return {"hero": Hero("lead", 330, 1300), "score": Score(), "at": at, "poles": poles,
            "roof": np.flatnonzero((at.up > 0.9) & ~at.post), "floor": np.flatnonzero((at.up < 0.1) & ~at.post),
            "turn": 0.0, "ride": 0.0, "speed": 0.0, "rear": np.zeros(HORSES), "leap": np.zeros(HORSES),
            "next": 0, "step": 1, "went": np.zeros(HORSES), "ways": [[0, 2, 6] for _ in range(HORSES)], "mode": -1}


def let_go(st, mode, rng):
    """Put the horses at the start of a new run."""
    st["mode"] = mode
    if mode == 0:  # two from each pole's foot, one behind the other, and then anywhere
        st["went"] = np.array([0.55, 0.05] * 4)
        st["ways"] = [[POSTS[i // 2][0], POSTS[i // 2][1]] for i in range(HORSES)]
    elif mode == 1:  # a herd, nose to tail
        st["went"] = 3.9 - 0.5 * np.arange(HORSES)
    else:  # four in each lane
        st["went"] = np.array([0.0, 1.0, 2.0, 3.0] * 2) + 0.4


def corner_of(st, i, leg, rng):
    """The corner a horse reaches after this many edges."""
    mode = st["mode"]
    if mode == 1:
        return HERD[leg % 8]
    if mode == 2:
        return LANES[i // 4][leg % 4]
    way = st["ways"][i]
    while len(way) <= leg:
        turns = [way[-1] ^ d for d in (4, 2, 1) if way[-1] ^ d != way[-2]]
        way.append(int(turns[int(rng.integers(2))]))
    return way[leg]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["rear"][:] = st["leap"][:] = 0
        st["mode"] = -1
    loose = s.storm > 0.6 and s.drops > 0
    night = (1 - s.drive) * (not loose)
    if h.note:
        st["next"] = (st["next"] + 3) % HORSES
        if not loose:  # the mount that is passing a pole, a different pole each time if there's a choice
            gaps = [min(abs((p[2] - st["turn"] - i / MOUNTS + 0.5) % 1.0 - 0.5) for p in st["poles"]) + 0.02 * st["rear"][i]
                    for i in range(0, MOUNTS, st["step"])]
            st["next"] = int(np.argmin(gaps)) * st["step"]
        st["rear"][st["next"]] = 1.0
        st["leap"][st["next"]] = 1.0
    st["rear"] *= np.exp(-beats / 0.55)
    kick = np.exp(-(f.audio.beat % 1.0) / 0.3) * s.drive

    if not loose:
        st["mode"] = -1
        # The motor: steady with the kick, half asleep without it, and cranked up before a drop
        goal = 0.045 + 0.055 * s.drive + 0.20 * ear.lift**2 * night
        st["speed"] += (goal - st["speed"]) * (1 - np.exp(-beats / 3))
        st["turn"] = (st["turn"] + way * st["speed"] * beats) % 1.0
        st["ride"] += way * beats * (0.25 + 0.25 * s.drive + 0.5 * ear.lift * night)
        act = 3 if s.drops or night > 0.5 else min(3, s.opened // 16)
        mounts = (2, 3, 6, 6)[act]
        step = st["step"] = MOUNTS // mounts
        # Bare brass, with a slow barber twist
        for idx, along, where in st["poles"]:
            twist = (along * 9 - 2 * st["ride"]) % 1.0 < 0.26
            rgb[idx] += c["brass"] * (twist * (0.20 + 0.16 * kick) * alive)[:, None]
            for i in range(0, MOUNTS, step):
                gap = abs((where - st["turn"] - i / MOUNTS + 0.5) % 1.0 - 0.5)
                there = min(1.0, max(0.0, (0.075 - gap) / 0.012))
                if there <= 0:
                    continue
                rear = st["rear"][i]
                high = 0.46 + 0.15 * np.sin(2 * np.pi * (st["ride"] + i / 2 + i // 2 / 4)) + 0.16 * rear
                off = along - high
                body = np.clip((0.15 + 0.06 * rear - np.abs(off)) * 40, 0, 1)
                saddle = np.abs(off - 0.015) < 0.022
                coat = c["scarlet"] if i // step % 2 else c["cream"]
                other = c["cream"] if i // step % 2 else c["scarlet"]
                power = there * alive * (0.55 + 0.65 * rear) * s.hero_light
                rgb[idx] = rgb[idx] * (1 - body * there)[:, None] + (body * power)[:, None] * np.where(saddle[:, None], other, coat)
        if act >= 1:  # hooves on the boards, so a horse is never quite gone between two poles
            idx = st["floor"]
            spot = np.abs(((g.around[idx] - st["turn"]) * mounts + 0.5) % 1.0 - 0.5) / mounts
            rgb[idx] += c["brass"] * ((spot < 0.017) * (0.35 + 0.4 * kick) * alive)[:, None]
        if act >= 2:  # the canopy: hard scallops, turning with the horses, and bulbs at night
            idx = st["roof"]
            scallop = ((g.around[idx] - st["turn"]) * 16) % 2.0
            deep = 0.42 * np.sin(np.pi * np.clip(scallop, 0, 1)) + 0.02
            red = (scallop < 1) & (np.abs(scallop - 0.5) < deep)
            rgb[idx] += c["scarlet"] * (red * (0.55 - 0.25 * night + 0.25 * kick) * alive)[:, None]
            bulb = np.abs(scallop - 1.5) < 0.13
            chase = 0.35 + 0.65 * ((np.floor((g.around[idx] - st["turn"]) * 8) + ear.beats) % 2)
            rgb[idx] += c["gold"] * (bulb * chase * (0.15 + 0.75 * night) * alive)[:, None]
        if night > 0.05:  # the fairground behind it goes dark blue at the feet
            for idx, along, _ in st["poles"]:
                rgb[idx] += c["night"] * ((along < 0.16) * 0.35 * night * alive)[:, None]
        rgb *= s.light
        return

    # --- loose ------------------------------------------------------------------------
    order = (0, 1, 2, 0) if s.drops % 2 else (1, 2, 0, 1)
    mode = order[s.scene % 4]
    if s.drop or mode != st["mode"]:
        let_go(st, mode, f.cube.rng)
    # A gallop is three quick hooves and a moment in the air
    phase = f.audio.beat % 1.0
    surge = 0.55 + 0.9 * np.sin(np.pi * phase) ** 2
    pace = (0.85, 1.0, 0.75)[mode]
    jump = st["leap"] * (1 - np.exp(-beats / 0.25))
    st["leap"] -= jump
    st["went"] = st["went"] + beats * pace * surge
    if mode == 0:
        st["went"] = st["went"] + 0.28 * jump
    lead_by = 0.10 * st["rear"] if mode == 2 else np.zeros(HORSES)

    # What they left behind: bare poles, and four bolts that let go one by one
    for i, (idx, along, _) in enumerate(st["poles"]):
        rgb[idx] += c["brass"] * (((along * 9) % 1.0 < 0.2) * (0.17 + 0.12 * kick))[:, None]
        fell = (s.since - 0.25 * i) / 1.6
        if 0 <= fell < 1:
            bolt = np.abs(along - (1 - fell * fell)) < 0.07
            rgb[idx] += c["gold"] * (bolt * 1.4)[:, None]
        if 0 <= fell < 0.18:
            rgb[f.cube.corner[POSTS[i][1]]] += c["gold"] * 0.9
    rgb *= s.light * (1 - 0.35 * h.shine)

    size = 0.40 if mode != 1 else 0.36
    for i in range(HORSES):
        nose = max(0.0, st["went"][i] + lead_by[i])
        rear = st["rear"][i]
        coat = c["scarlet"] if i % 2 else c["cream"]
        bright = (0.62 + 0.25 * kick + 0.6 * rear) * s.hero_light
        leg = int(nose)
        for k in (leg - 1, leg):
            if k < 0 or k < leg and nose - leg > size:
                continue
            idx, along = f.cube.route(corner_of(st, i, k, f.cube.rng), corner_of(st, i, k + 1, f.cube.rng))
            back = nose - k - along
            on = (back >= 0) & (back < size)
            # head, a dark notch for the neck, a body, and a tail streaming out
            part = np.where(back < 0.055, 1.2, np.where(back < 0.08, 0.0, np.where(back < 0.26, 1.0, 0.45 * (size - back) / (size - 0.26))))
            rgb[idx] = np.maximum(rgb[idx], coat * (on * part * bright)[:, None])
        if len(st["ways"][i]) > 60:  # forget the road behind
            keep = leg - 2
            if mode == 0 and keep > 0:
                st["ways"][i] = st["ways"][i][keep:]
                st["went"][i] -= keep

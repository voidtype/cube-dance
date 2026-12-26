"""Seven piglets and six places at the table. The sow is one long rose slab along the front of the floor, breathing, with six
cream points down her side. Seven hot-pink piglets shove along her: six fit, and the one squeezed off the end climbs the post,
runs over the roof and barges in at the other end, so everybody has to shuffle up again.
Each kick sends milk up the posts in cream beads, each clap makes the whole litter jump, and each squeal of the synth
lights one piglet up. Before a drop they huddle in the dark. On the drop the sow rolls over: the slab heaves up the front of
the cube and lands on the roof, and the piglets are flung out below her, bouncing on stretched white threads down
the posts and racing round the floor, and not one lets go. After that she rolls back, rocks and goes right round."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Share Our Mother's Health (Trentem Ller Remix)", "artist": "The Knife", "bpm": 128.0, "seconds": 217}
SWATCHES = {"sow": "#c8405a", "pig": "#ff0f7b", "squeal": "#ffc4e0", "milk": "#ffe9c0", "thread": "#f4f2ff"}
TEATS = np.array([-0.70, -0.42, -0.14, 0.14, 0.42, 0.70], np.float32)
PIGS = 7


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # A walk round a square face: 0 mid floor, 1 at the right corner, 3 the top of that post, 4 mid roof. Left is minus.
    level = np.abs(y) >= np.abs(x)
    walk = np.where(level & (y < 0), x, np.where(level, np.where(x < 0, -1, 1) * (4 - np.abs(x)), np.where(x < 0, -1, 1) * (2 + y)))
    faces = np.abs(z) > 0.80
    post = (np.abs(x) > 0.82) & (np.abs(z) > 0.82)
    return {
        "hero": Hero("lead", 380, 1050), "score": Score(), "at": at,
        "face": np.flatnonzero(faces), "walk": np.where(z > 0, walk, -walk)[faces].astype(np.float32),
        "seen": np.where(z > 0, 1.0, 0.6)[faces].astype(np.float32),
        "teat": np.abs(x[:, None] - TEATS).min(axis=1) < 0.05,
        "beads": post | ((3.0 * (x + z)) % 1.0 < 0.4), "post": np.flatnonzero(post), "corner4": at.quarter[post],
        "post_y": y[post], "floor": np.flatnonzero((y < -0.80) & ~post),
        "roll": 0.0, "slots": np.arange(PIGS) - 3.0, "turn": 0, "next": 0.0, "way": 1, "squeal": np.zeros(PIGS), "who": 0,
        "jump": 0.0, "heave": 0.0, "milk": [], "clock": 0.0, "yo": np.zeros(4), "yo_speed": np.zeros(4), "yo_goal": np.zeros(4),
        "lap": 0.0, "scene": 0, "fling": 0.0, "side": 0,
    }


def places(slots, squeeze):
    """Where on the walk each piglet is. Slots -3 to 3 lie along the sow, and the rest of the ring is the climb."""
    s = (slots + 3.5) % 7 - 3.5
    far = np.abs(s)
    # out to slot 2.5 is the rail. The last half slot at each end holds the whole climb over the roof.
    climb = 0.75 + (far - 2.5) * 3.25
    return np.sign(s) * np.where(far <= 2.5, far * 0.30 * squeeze, climb)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    b = min(0.12, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["milk"].clear()
        st.update(jump=0.0, heave=0.0, fling=0.0)
    busy = float(np.clip((s.drive - 0.35) / 0.4, 0, 1))
    hold = float(np.clip(1 - (s.togo - 1) / 11, 0, 1)) if s.togo < 12 else 0.0
    st["clock"] += b
    # 0 flung about under the roof, 1 the scrum on the floor, 2 flung the other way with her rocking, 3 she goes right round
    act = int(s.scene) % 4 if s.drops and s.storm > 0.45 else 1
    if s.drops % 2 == 0 and act in (0, 2):
        act = 2 - act
    if s.scene != st["scene"]:
        st["scene"], st["way"] = s.scene, -st["way"]
    st["fling"] += ((act in (0, 2)) - st["fling"]) * (1 - np.exp(-b / 0.35))
    fling = st["fling"]

    # --- what the drums do
    if ear.beat and busy > 0.3 and hold < 0.6:
        st["milk"] = st["milk"][-3:] + [0.0]
        st["heave"] = 1.0
        st["side"] ^= 1
        st["yo_goal"][:] = np.where(np.arange(4) % 2 == st["side"], -0.92, 0.15)  # one front post goes down, the other up
    if ear.snap and busy > 0.3:
        st["jump"] = 1.0
    st["heave"] *= np.exp(-b / 0.4)
    st["jump"] *= np.exp(-b / 0.35)
    st["squeal"] *= np.exp(-b / 0.45)
    if h.note:
        st["who"] = (st["who"] + 3) % PIGS
        st["squeal"][st["who"]] = 1.0

    # --- the sow
    if act == 3:
        st["roll"] += b * 2 * np.pi / 8
    else:
        goal = np.pi if act in (0, 2) else 0.0
        goal += 0.30 * np.sin(2 * np.pi * st["clock"] / 4) * (act == 2)
        # she only ever rolls by way of the front, so go back the way she came
        st["roll"] = (st["roll"] + 1.2) % (2 * np.pi) - 1.2
        st["roll"] += (goal - st["roll"]) * (1 - np.exp(-b / 0.55))
    ny, nz = -np.cos(st["roll"]), np.sin(st["roll"])
    under = at.y * ny + at.z * nz  # 1 on her side of the cube, -1 across from it
    breath = 0.05 * np.sin(2 * np.pi * st["clock"] / 8)
    back = -0.15 - 0.35 * st["heave"] * busy
    sow = (under > 0.80 - breath - 0.18 * st["heave"] * busy) & (at.z > back)
    glow = (0.22 + 0.12 * busy + 0.30 * st["heave"] * busy) * (1 - 0.6 * hold) * alive
    rgb += c["sow"] * (sow * glow)[:, None]
    points = sow & st["teat"] & (at.z > 0.8)
    rgb[points] = c["milk"] * (0.55 + 0.45 * st["heave"]) * alive * (1 - 0.6 * hold)

    # --- milk: beads that leave her on every kick
    milk = []
    for gone in st["milk"]:
        gone += b * 1.1
        if gone < 2.0:
            milk.append(gone)
            bead = (np.abs(1 - under - 0.15 - gone) < 0.085) & st["beads"] & ~sow
            rgb += c["milk"] * (bead * 0.75 * (1 - gone / 2.6) * alive)[:, None]
    st["milk"] = milk
    rgb *= s.light

    # --- the litter
    light = alive * s.hero_light
    st["next"] -= b
    if st["next"] <= 0:
        st["turn"] += st["way"]
        st["next"] = 2.0 if busy > 0.5 else 8.0
    want = np.arange(PIGS) - 3.0 + st["turn"]
    quick = 0.45 if busy > 0.5 else 2.0
    st["slots"] += np.clip((want - st["slots"]) * (1 - np.exp(-b / quick)), -0.9 * b / quick, 0.9 * b / quick)
    tone = c["pig"] + (c["squeal"] - c["pig"]) * np.minimum(1, st["squeal"] + 0.35 * st["jump"] * busy)[:, None]
    tone = tone * (0.72 + 0.28 * np.maximum(st["squeal"], st["jump"] * busy))[:, None]

    if fling < 0.97:
        spots = places(st["slots"], 1 - 0.45 * hold)
        spots = spots + 0.022 * np.sin(2 * np.pi * (st["clock"] * (0.5 + 1.0 * busy) + np.arange(PIGS) * 0.37))
        size = np.full(PIGS, 0.095 * (1 - 0.45 * hold))
        gap = np.abs((st["walk"][:, None] - spots.astype(np.float32) + 4) % 8 - 4)
        high = np.abs(spots) > 0.9  # the one that's climbing is easier to see if it's bigger
        size = size + (0.17 + 0.09 * st["squeal"] + 0.07 * st["jump"] * busy) * high
        who = (gap / size).argmin(axis=1)
        here = gap[np.arange(len(who)), who]
        body = here < size[who]
        rim = (here < size[who] + 0.06) & ~body  # dark between them, so they can be counted
        idx = st["face"]
        rgb[idx[rim]] *= 0.04
        rgb[idx[body]] = tone[who[body]] * (st["seen"][body] * light * (1 - fling))[:, None]
    if fling > 0.03:
        # four on threads, one to a post
        st["yo_speed"] += (26 * (st["yo_goal"] - st["yo"]) - 4.5 * st["yo_speed"]) * b
        st["yo"] = np.clip(st["yo"] + st["yo_speed"] * b, -1.0, 0.75)
        post, which, y = st["post"], st["corner4"], st["post_y"]
        pig_y, size = st["yo"][which], (0.17 + 0.09 * st["squeal"][:4] + 0.05 * st["jump"])[which]
        hang = (y > pig_y + size + 0.04) & ~sow[post]
        rgb[post[hang]] = c["thread"] * (0.42 + 0.35 * st["heave"]) * fling * light
        body = np.abs(y - pig_y) < size
        rgb[post[body]] = tone[which[body]] * fling * light
        # and three racing round the floor
        st["lap"] += st["way"] * b / (8 if act == 0 else 5)
        floor = st["floor"]
        behind = ((st["lap"] - at.around[floor]) * st["way"] * 3) % 1.0
        nose = behind < 0.24
        tail = ~nose & (behind < 0.52)
        lead = np.floor((st["lap"] - at.around[floor]) * 3).astype(int) % 3 + 4
        rgb[floor[nose]] = tone[lead[nose]] * fling * light
        rgb[floor[tail]] += c["pig"] * 0.18 * fling * light

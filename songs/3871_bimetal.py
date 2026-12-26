"""The strip inside an old thermostat, and nothing else for a long while. One top edge is copper and pale
silver bonded side by side, fixed at one end and stopping a hand short of a cold little contact in the
corner. Each sung word drops warmth in the middle. It creeps outwards, copper swallows silver and the
strip leans at the contact, almost, then cools and straightens. At the lift it leans the last hair's
width, one amber spark crosses, and a low glow runs down the post below and stays. After that a second
strip on the next edge leans in as well, answering word for word: something about us. When the chorus
comes back both touch, and the warmth runs on along the floor from their corner to the far one, then
climbs the other posts a little higher every eight bars. No bang anywhere."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Something About Us", "artist": "Daft Punk", "bpm": 99.98, "seconds": 232}
SWATCHES = {"copper": "#d2521c", "silver": "#a9bfe6", "amber": "#ff8a18", "spark": "#ffe2b0", "ember": "#a82a04", "cold": "#5d86ff"}


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    strips = []
    for start, across in ((3, z), (6, x)):  # both end in corner 7, top front right
        i, along = cube.route(start, 7)
        tall = (y[i] - 1.3) + (across[i] - 1.3)  # the outer, upper half is silver
        tall = np.argsort(np.argsort(tall, kind="stable")) / len(tall) * 2 - 1
        strips.append((np.array(i), np.array(along, np.float32), tall.astype(np.float32)))
    # How far heat has to run from the contact, in edges: down the post, over the floor, up the others
    post = np.hypot(x - 1.3, z - 1.3) < 0.2
    floor = y < -1.15
    run = np.full(cube.n, 99.0, np.float32)
    run[floor] = (1 + (np.abs(x - 1.3) + np.abs(z - 1.3)) / 2.6)[floor]
    run[post] = ((1.3 - y) / 2.6)[post]
    others = ~post & ~floor & (np.abs(x) > 1.15) & (np.abs(z) > 1.15) & (y < 1.12)
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "at": Place(cube), "strips": strips,
            "run": run, "others": others, "high": (y + 1.3) / 2.6, "tip": np.flatnonzero(np.hypot(np.hypot(x - 1.3, z - 1.3), y - 1.3) < 0.24),
            "heat": np.array([0.15, 0.1]), "cooling": [False, False], "warm": [[], []], "turn": 0,
            "flow": 0.0, "climb": 0.0, "touch": 9.0, "both": 0.0, "drift": 0.0, "bass": [], "late": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(heat=np.array([0.15, 0.1]), cooling=[False, False], warm=[[], []], flow=0.0, climb=0.0, touch=9.0, both=0.0, bass=[])

    closed = s.drops > 0 and s.storm > 0.75  # the chorus holds them together
    late = s.drops >= 2 or s.drops == 1 and closed and s.since > 20  # or a chorus that goes on
    st["late"] = late = late or st["late"] and s.drops > 0
    if s.drop:
        st["touch"] = 0.0
    st["touch"] += beats
    st["drift"] += beats * (-1 if f.reverse else 0 if f.freeze else 1)
    st["both"] += ((s.drops > 0) - st["both"]) * (1 - np.exp(-beats / 6))
    pair = 2 if s.drops else 1

    # --- the voice warms them, one word each in turn
    if h.note:
        st["turn"] = (st["turn"] + 1) % pair
        st["warm"][st["turn"]] = st["warm"][st["turn"]][-4:] + [0.0]
    for k in range(2):
        st["warm"][k] = [a + beats for a in st["warm"][k] if a < 2.6]
        warmth = 0.05 + 0.13 * h.level
        if closed and (k == 0 or late):
            st["heat"][k] += (1.0 - st["heat"][k]) * (1 - np.exp(-beats / 0.25))
            st["cooling"][k] = True
        elif st["cooling"][k]:
            st["heat"][k] -= beats * 0.14
            st["cooling"][k] = st["heat"][k] > 0.2
        else:
            st["heat"][k] = min(0.93, st["heat"][k] + beats * warmth)
            st["cooling"][k] = st["heat"][k] >= 0.92

    # --- the glow below the contact. It only starts once they have touched.
    if s.drops:
        goal = 3.05 if late else 1.02
        st["flow"] = min(goal, st["flow"] + beats * (0.45 if st["flow"] < 1 else 0.28))
        if late and st["flow"] > 2.9:
            st["climb"] = min(0.8, st["climb"] + beats * 0.8 / 96)
    if ear.kick and s.drops:
        st["bass"] = st["bass"][-3:] + [0.0]
    st["bass"] = [a + beats for a in st["bass"] if a < 3.4]
    if st["flow"] > 0.01:
        run = st["run"]
        lit = inside(run - st["flow"], 0.02)
        glow = 0.62 - 0.08 * np.minimum(run, 3)
        beads = np.zeros_like(run)
        for age in st["bass"]:  # each kick sends a slow bead of warmth down
            beads = np.maximum(beads, skin(run - age, 0.10) * (1 - age / 3.6))
        rgb += c["ember"] * (lit * glow * (0.85 + 0.15 * np.sin(1.3 * st["drift"])) * alive)[:, None]
        rgb += c["amber"] * (lit * beads * 0.75 * alive)[:, None]
        front = skin(run - st["flow"], 0.09) * (st["flow"] < (2.98 if late else 0.98))
        rgb += c["spark"] * (front * 0.8 * alive)[:, None]
    if st["climb"] > 0.01:
        up = st["high"] - st["climb"]
        rgb += c["ember"] * (st["others"] * (inside(up, 0.01) * 0.30 + skin(up, 0.03) * (0.5 + 0.5 * h.level)) * alive)[:, None]

    # --- the contact: a cold point until it's touched
    i = st["tip"]
    hot = float(max(st["heat"][0] >= 0.985, late and st["heat"][1] >= 0.985))
    rgb[i] += (c["cold"] * (0.45 * (1 - hot)) + c["amber"] * (0.6 * hot)) * max(alive, 0.3)

    # --- the strips
    for k, (i, along, tall) in enumerate(st["strips"]):
        show = (1.0 if k == 0 else st["both"]) * max(alive, 0.25)
        if show < 0.02:
            continue
        heat = float(st["heat"][k])
        end = 0.74 + 0.17 * heat + 0.12 * max(0.0, heat - 0.93) / 0.07  # just short, until the last hair's width
        metal = inside(along - end, 0.006)
        bow = 1 - np.square(2 * np.minimum(along / end, 1) - 1)
        copper = np.clip(0.5 + 3.5 * (1.7 * heat * bow - 0.45 - tall), 0, 1)[:, None]
        body = c["silver"] * (1 - copper) + c["copper"] * copper
        rgb[i] += body * (metal * (0.42 + 0.16 * heat) * show)[:, None]
        # warmth spreading from the middle
        off = np.abs(along - end / 2)
        core = inside(off - 0.5 * heat * end * 0.8, 0.02) * (1 - 1.6 * off)
        rgb[i] += c["amber"] * (metal * np.clip(core, 0, 1) * (0.18 + 0.55 * h.level * (k == st["turn"])) * show)[:, None]
        for age in st["warm"][k]:
            ring = skin(off - 0.02 - 0.24 * age, 0.05)
            rgb[i] += c["spark"] * (metal * ring * np.exp(-age / 1.1) * 1.1 * show)[:, None]

    # --- the one spark
    age = st["touch"]
    if age < 4:
        i, along, _ = st["strips"][0]
        jump = 0.88 + 0.14 * min(1.0, age / 0.5)
        rgb[i] += c["spark"] * (skin(along - jump, 0.05) * 1.3 * np.exp(-age / 1.2))[:, None]
        rgb[st["tip"]] += c["spark"] * (1.1 * np.exp(-age / 1.0))
        far = np.minimum(st["run"], 9)
        rgb += c["amber"] * (inside(far - 0.5 * age, 0.02) * 0.75 * np.exp(-age / 1.6) * (far < 3.1))[:, None]
    rgb *= 0.25 + 0.75 * alive

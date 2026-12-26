"""The hitchhiker's shadow. It's a wet slate-violet night, and every few bars a car goes by: its cream beams lie steady
across the near face, and one solid black figure, a post wide, walks through them the wrong way. It's long and wide while
the car is far off, narrow as it passes, and it's gone when the red tail-lamps go. Each car finds it a bit further on.
Each note of the electric piano is a raindrop landing on a post, high notes high.

The chorus is the car that stops. The beams fade over the last bar and die on the beat, and in the same beat the
dashboard comes up green over the whole near face: floor, both posts and top edge, with a white needle on the near post.
The shadow is sitting inside, one big gap in the green, not moving, while the wipers go. The next car that stops has two
shadows in it."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Riders on the Storm", "artist": "The Doors", "bpm": 104.12, "seconds": 432}
SWATCHES = {"beam": "#ffe2a0", "rain": "#6a62d8", "slate": "#2a2458", "tail": "#ff0c08", "dash": "#12ff7c", "drop": "#cfd4ff"}
PASS = 16  # beats from one car to the next


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T.astype(np.float32)
    up = cube.xyz01[:, 1].astype(np.float32)
    # The way round the cube from the near front post: -1 to 0 is the near face from left to right, 0 to 1 the right side
    way = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                    [(x - 1) / 2, (1 - z) / 2, 1 + (1 - x) / 2], -2 + (z + 1) / 2).astype(np.float32)
    face = z > 0.70
    posts = np.zeros(cube.n, bool)
    posts[np.flatnonzero(cube.posts)] = True
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = cube.rng.random(len(cube.runs)).astype(np.float32)
    front = np.flatnonzero(face)
    beam = np.flatnonzero(face | (np.abs(way) < 0.15) | (np.abs(way + 1) < 0.15))
    wet = np.flatnonzero(posts & (lane[run] < 0.30))  # only a few of the bars run with rain
    corner = [np.flatnonzero(posts & (np.abs((way - at + 2) % 4 - 2) < 0.3)) for at in (0, -1, 1, 2)]
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.87
    return {"hero": Hero("lead", 350, 1500), "score": Score(fade=False),
            "front": front, "fx": x[front], "fup": up[front], "fway": way[front], "bars": np.where(outer, 1.0, 0.88)[front].astype(np.float32),
            "lid": up[front] > 0.84, "beam": beam, "bway": way[beam], "bup": up[beam],
            "edge": np.clip(1.4 - np.abs(way[beam] + 0.5) / 0.95, 0, 1), "wet": wet, "wup": up[wet], "wway": way[wet],
            "lane": lane[run][wet] * 3.3, "floor": np.flatnonzero(face & (up < 0.16)), "floor_x": x[face & (up < 0.16)],
            "corner": corner, "cup": [up[k] for k in corner], "cway": (0, -1, 1, 2),
            "road": 0.0, "car": 0, "fall": 0.0, "drops": [], "count": 0, "inside": 0.0, "stops": 0, "needle": 0.0}


def figure(way, up, at, half):
    """A long coat, and the hat's brim: solid black from floor to lid."""
    return np.abs((way - np.float32(at) + 2) % 4 - 2) < np.float32(half) * np.where(up > 0.84, 1.25, 1.0)


def sitting(x, up, at):
    """One big shadow in the seat: wide at the shoulders, narrower where the head and hat cross the top edge."""
    return np.abs(x - np.float32(at)) < np.where(up > 0.5, 0.26, 0.40)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(drops=[], inside=0.0, road=0.0)
    if s.drop:
        st["stops"] += 1
        st["inside"] = 1.0
    elif st["inside"] and s.since > 16 and s.storm < 0.62:
        st.update(inside=0.0, road=0.70 * PASS)  # it pulls away, tail-lamps first
        st["car"] += 1
    st["fall"] += beats
    parked = bool(st["inside"])
    alive = min(1.0, 0.35 + 2 * f.energy)
    man, width = 9.0, 0.0  # where the figure is on its way round, and half its width

    if not parked:
        # --- a car goes by: a steady band of light, and one black gap walking through it
        st["road"] += beats
        if st["road"] >= PASS:
            st["road"] -= PASS
            st["car"] += 1
        p, n = st["road"] / PASS, st["car"]
        way_ = 1 if n % 2 == 0 else -1
        man = -0.5 + way_ * (1.9 * p - 0.95) + 0.08 * (n % 3 - 1)
        width = 0.10 + 0.12 * abs(2 * p - 1) ** 2
        coming = min(1.0, 5 * p, 5 * (1 - p))  # the band only breathes as one car hands over to the next
        breath = min(1.0, max(0.0, s.togo - 0.5) / 4)  # and goes out over the last bar
        power = (0.10 + 0.13 * coming + 0.04 * ear.rumble) * alive * (0.12 + 0.88 * breath)
        i = st["beam"]
        light = st["edge"] * ~figure(st["bway"], st["bup"], man, width)
        rgb[i] += c["beam"] * (light * np.float32(power))[:, None]
        if p > 0.62:  # two red lamps on the floor, going away together
            q = (p - 0.62) / 0.38
            gap = np.abs(np.abs(st["floor_x"] - np.float32(way_ * -0.35)) - np.float32(0.42 - 0.30 * q))
            red = np.clip(1.5 - gap / 0.05, 0, 1) * np.float32(min(1.0, 5 * q) * (1 - q) ** 0.5 * alive * breath)
            i = st["floor"]
            rgb[i] = rgb[i] * (1 - red)[:, None] + c["tail"] * red[:, None]
    else:
        # --- the car that stopped. The dashboard is up on the beat
        t = s.since
        x, up = st["fx"], st["fup"]
        rise = min(1.0, 0.70 + 0.6 * t)
        seats = (0.12,) if st["stops"] % 2 else (-0.42, 0.42)
        lit = np.ones(len(x), bool)
        for at in seats:
            lit &= ~(sitting(x, up, at) if len(seats) == 1 else np.abs(x - np.float32(at)) < np.where(up > 0.5, 0.19, 0.24))
        glow = (0.94 + 0.16 * np.exp(-t / 6) + 0.12 * ear.thump) * rise * alive
        tone = st["bars"] * (1.0 - 0.12 * up)
        if s.scene % 2 or t > 8:  # the wipers: a thin dark cut, there and back every four beats
            sweep = 0.92 * np.sin(np.pi * t / 2)
            tone = tone * np.where(st["lid"] & (np.abs(x - np.float32(sweep)) < 0.05), 0.0, 1.0)
        i = st["front"]
        rgb[i] += c["dash"] * (lit * tone * np.float32(glow))[:, None]
        # The needle on the near post goes up with the piano
        st["needle"] += (h.level - st["needle"]) * (1 - np.exp(-beats / 0.5))
        near, cup = st["corner"][0], st["cup"][0]
        spot = np.abs(cup - np.float32(0.25 + 0.5 * st["needle"])) < 0.022
        rgb[near[spot]] = c["drop"]

    # --- a few drops of rain, never on the figure
    fall = (st["wup"] + np.float32(0.45 * st["fall"]) * (0.8 + 0.4 * st["lane"]) + st["lane"]) % 1.0
    wet = np.clip(1 - fall / 0.09, 0, 1) * np.float32(0.14 + 0.30 * ear.air)
    dry = np.abs((st["wway"] - np.float32(man) + 2) % 4 - 2) > width + 0.02 if man < 9 else st["wway"] > 0.2
    rgb[st["wet"]] += c["rain"] * (wet * dry)[:, None]

    # --- the hero: each note of the piano is a drop that lands and runs down
    if h.note:
        st["count"] += 1
        st["drops"] = st["drops"][-3:] + [[0.0, (0, 1, 0, 2, 1, 0, 1, 3)[st["count"] % 8], 0.22 + 0.62 * float(np.clip(h.pitch, 0, 1))]]
    for one in st["drops"]:
        one[0] += beats
        if man < 9 and abs((st["cway"][one[1]] - man + 2) % 4 - 2) < width + 0.10:
            continue  # it's landing on him, and he's black
        k, cup = st["corner"][one[1]], st["cup"][one[1]]
        above = cup - np.float32(one[2] - 0.055 * one[0])
        tail = 0.03 + 0.07 * min(1.0, 2 * one[0])
        bead = np.clip((above + 0.018) * 90, 0, 1) * np.clip(1 - above / np.float32(tail), 0, 1)
        ring = np.clip(1.5 - np.abs(np.abs(cup - one[2]) - 0.26 * one[0]) / 0.014, 0, 1) * max(0.0, 1 - 1.6 * one[0])
        mark = np.maximum(bead, 0.8 * ring) * np.float32(np.exp(-one[0] / 1.6))
        rgb[k] = rgb[k] * (1 - mark)[:, None] + c["drop"] * (1.1 * mark)[:, None]
    st["drops"] = [one for one in st["drops"] if one[0] < 5]

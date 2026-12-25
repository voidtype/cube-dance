"""A miracle in a snow globe. Three hundred flakes are the only snow there is: they lie on the frame as a
drawn shape (a doorway, a hexagon crystal, a star on one corner, a Z), until the globe is shaken.

The voice is the glass: a gold ball blown larger by higher notes, seen only where the frame cuts its skin,
and it leans about like something held in two hands. Each syllable makes it ring. In the intro a few flakes
come down and draw one thin line, and more snow joins every eight bars. Until the first shake, and again in
a breakdown, one white bar of packed snow glides round the crystal's six edges (two, face to face, in a breakdown). In a breakdown the glass leans right
over to one side and only the snow inside it is lit, the rest hangs in the dark; as the drop comes the globe
is tipped over, so it all falls up to the ceiling.
On the drop the globe is shaken: all the snow is flung from wall to wall, one wall a beat, then swirls up
and settles as a shape nobody has seen yet, broken into sleds that run along it, one push a beat. The second
drop is flung corner to corner, in rose, and settles as mirrored pairs, and a second, blue glass answers the
gold one from the far side. Where glass cuts through snow it goes white. Every eight bars there's another shake and another shape.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Miracle", "artist": "Sub Focus, Culture Shock, Fragma", "bpm": 174, "seconds": 165}
SWATCHES = {"snow": "#d8f2ff", "ice": "#1e9dff", "deep": "#1420c8", "gold": "#ffa928", "rose": "#ff3f8e"}
KNOBS = {"glass": Knob(1.0, 0, 1.5), "snow": Knob(1.0, 0.3, 1.3)}
PADS = {"shake": Pad("fire", "snow"), "tip": Pad("hold", "ice")}
N, BINS, H = 300, 72, 1.3
SIDES = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], np.float32)

# Shapes as lines through corners, each corner written as signs of x, y, z
SHAPES = [
    ["--+ -++ +++ +-+"],                      # a doorway
    ["--+ -++ -+- ++- +-- +-+ --+"],          # the crystal: six edges, a hexagon from one corner
    ["+++ -++", "+++ +-+", "+++ ++-"],        # a star on one corner
    ["-++ +++ +-+ +-- ", "-++ -+-"],          # a broken Z round three sides
    ["-++ --+", "+++ +-+", "-+- ---"],        # three icicles
]
PAIRS = [
    ["+++ -++", "+++ +-+", "+++ ++-", "--- +--", "--- -+-", "--- --+"],  # two stars, corner to corner
    ["--+ -++ +++ +-+", "--- +--"],                     # a door and its step
    ["-++ --+ +-+", "+-- ++- -+-"],                     # two hooks that never touch
    ["--+ -++ -+- ++- +-- +-+ --+"],
]


def spread(lines, n):
    """n places evenly along the lines, in metres."""
    legs = []
    for line in lines:
        at = [np.array([1.0 if c == "+" else -1.0 for c in p]) * H for p in line.split()]
        legs += list(zip(at[:-1], at[1:]))
    u = (np.arange(n) + 0.5) / n * len(legs)
    k = u.astype(int)
    a, b = np.array([l[0] for l in legs])[k], np.array([l[1] for l in legs])[k]
    return (a + (b - a) * (u - k)[:, None]).astype(np.float32)


def bars(p):
    """Which edge each point is nearest, where along it (0-1), and how far off it is in metres."""
    i, flat = np.arange(len(p)), np.abs(p)
    axis = flat.argmin(axis=1)
    one, two = (axis + 1) % 3, (axis + 2) % 3
    edge = axis * 4 + 2 * (p[i, one] > 0) + (p[i, two] > 0)
    return edge, np.clip(p[i, axis] / (2 * H) + 0.5, 0, 0.999), np.hypot(flat[i, one] - H, flat[i, two] - H)


def setup(cube):
    rng = cube.rng
    edge, along, _ = bars(cube.xyz)
    mix = rng.permutation(N)
    floor = np.array([["--+ +-+ +-- --- --+"]])[0]
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "cell": edge * BINS + (along * BINS).astype(int),
        "xyz": np.array(cube.xyz, np.float32),
        "one": [spread(x, N)[mix] for x in SHAPES], "two": [spread(x, N)[mix] for x in PAIRS],
        "rail1": [(spread(x, 3000), sum(len(q.split()) - 1 for q in x)) for x in SHAPES],
        "rail2": [(spread(x, 3000), sum(len(q.split()) - 1 for q in x)) for x in PAIRS],
        "rank": (mix + 0.5) / N, "run": 0.0, "step": 0.0,
        "roof": spread(["-++ +++ ++- -+- -++"], N)[mix], "glide": 0.0, "guide": 0.0,
        "floor": spread(floor, N)[mix], "line": spread(["--+ +-+"], N)[mix],
        "p": spread(floor, N)[mix].copy(), "v": np.zeros((N, 3), np.float32),
        "seed": rng.random((N, 4)).astype(np.float32), "turn": 0.0, "many": 0.1,
        "shook": 99.0, "big": 0.0, "shape": 0, "scene": 0, "act": 0, "lean": np.zeros(3), "size": 0.3,
        "ring": 0.0, "kick": 0.0, "snap": 0.0, "flip": 0.0, "rose": 0.0, "fall": 0.0,
        "hollow": 0.0, "landed": 999.0, "drops": 0,
    }


def wall(side, seed):
    """Every flake against one wall, round its square rim."""
    u = seed[:, 0] * 4
    k, w = u.astype(int), (u % 1 * 2 - 1) * H
    a = np.choose(k, [w, H + 0 * w, -w, -H + 0 * w])
    b = np.choose(k, [H + 0 * w, -w, -H + 0 * w, w])
    out = np.empty((N, 3), np.float32)
    out[:, 1] = b
    if side[0]:
        out[:, 0], out[:, 2] = side[0] * H, a
    else:
        out[:, 2], out[:, 0] = side[2] * H, a
    return out


def star(corner, seed):
    """Every flake in one corner, a third along each of its edges."""
    out = np.tile(corner * H, (N, 1)).astype(np.float32)
    k = (seed[:, 0] * 3).astype(int)
    out[np.arange(N), k] *= 1 - 1.95 * seed[:, 1]
    return out


def sleds(rail, rank, run, each):
    """The same shape cut into long bars with short gaps, `each` to an edge, pushed `run` edges along it."""
    places, legs = rail
    x = rank * legs * each
    x = (np.floor(x) + 0.8 * (x % 1)) / each + run
    return places[(x % legs / legs * len(places)).astype(int) % len(places)]


def skin(gap, r, ring):
    return np.clip(1.6 - np.abs(gap - r) / (0.035 + 0.045 * ring), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"]
    s.follow(f, h)
    ear, dt, seed = s.ear, 0.0 if f.freeze else f.dt, st["seed"]
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        st["v"][:] = 0
        st.update(shook=99.0, big=0.0, scene=0, act=0, flip=0.0, hollow=0.0, landed=999.0, drops=0)
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.45)

    # --- who shakes the globe, and when ---
    act = min(3, s.opened // 32)
    st["shook"] += beats
    st["landed"] += beats
    # The last chorus comes back after only a few hollow beats, so the weight returning is a drop too
    back = st["hollow"] > 3 and st["drops"] and st["landed"] > 96 and ear.beat and ear.drive > 0.6
    st["hollow"] = min(8.0, st["hollow"] + beats) if ear.drive < 0.4 else max(0.0, st["hollow"] - beats)
    drop = back or s.drop and st["landed"] > 96
    if drop:
        st["drops"] += 1
        st["landed"] = st["hollow"] = 0.0
    if drop or f.pad["shake"].pressed:
        st.update(shook=0.0, big=1.0, scene=s.scene, shape=st["shape"] + 1)
    elif s.storm > 0.5 and s.scene != st["scene"] and st["landed"] > 24:
        st.update(shook=0.0, big=0.0, shape=st["shape"] + 1)
    elif not st["drops"] and act != st["act"]:
        st.update(shook=4.0, big=0.0, shape=st["shape"] + 1)
    st["scene"], st["act"] = s.scene, act
    late, shook = st["drops"] >= 2, st["shook"]
    st["rose"] = ease(st["rose"], float(late), 0.5)
    floating = s.calm > 3 and st["landed"] > 24
    tip = f.pad["tip"].held
    st["flip"] = ease(st["flip"], float(floating and s.togo < 20 or ear.lift > 0.5 and floating or tip), 0.3 if tip else 2.0)
    want = 1.0 if st["drops"] and not floating else 0.35 + 0.3 * st["flip"] if floating else 0.12 + 0.2 * act
    st["many"] = ease(st["many"], 1.0 if tip else want, 0.1 if tip or st["landed"] < 4 else 3.0)

    # --- where the snow wants to be ---
    p, flung = st["p"], 8.0 if st["big"] else 2.0
    st["turn"] += beats * (0.30 if floating else 0.75) * (-1 if f.reverse else 1)
    air = floating or flung <= shook < flung + (4 if st["big"] else 2)
    if tip and not floating:  # tipped by hand: every flake drops onto the ceiling and packs a solid square there
        air, goal, quick = False, st["roof"], 0.12 + 0.2 * seed[:, 2]
    elif air:
        a = st["turn"] * (0.7 + 0.6 * seed[:, 1]) + 6.283 * seed[:, 0]
        r = 1.45 + 0.4 * seed[:, 2]
        st["fall"] += beats * (0.05 if floating else -0.22)
        y = (seed[:, 3] - st["fall"] * (0.6 + 0.8 * seed[:, 2])) % 1.0
        if floating:  # tipped over, the snow drops to the ceiling
            y = y + (1 - y) * np.clip(st["flip"] * 1.6 - 0.6 * seed[:, 1], 0, 1)
        goal = np.stack((r * np.cos(a), (2 * y - 1) * H, r * np.sin(a)), 1)
        goal[:, [0, 2]] = np.clip(goal[:, [0, 2]], -H, H)
        quick = np.full(N, 0.6)
    elif shook < flung:
        k = int(shook)
        if late:
            q = [7, 0, 5, 2, 6, 1, 4, 3][k]
            goal = star(np.array([1 if q & b else -1 for b in (4, 2, 1)]), seed)
        else:
            goal = wall(SIDES[[0, 1, 2, 3, 1, 0, 3, 2][k]], seed)
        quick = 0.07 + 0.10 * seed[:, 2]  # the light flakes arrive after the heavy ones
    else:
        if st["drops"]:  # a quarter of an edge on every beat, so the shape itself is always running
            rails = st["rail2"] if late else st["rail1"]
            st["step"] += 0.25 * bool(ear.beat and not f.freeze)
            st["run"] = ease(st["run"], st["step"], 0.12)
            goal = sleds(rails[st["shape"] % len(rails)], st["rank"], st["run"], 1 + st["shape"] % 2 * 0.5)
            quick = np.full(N, 0.1 + 1.2 * max(0.0, 1 - (shook - flung - 4) / 4 if st["big"] else 0.0))
        else:
            goal = (st["line"], *st["one"][2::-1])[act]
            quick = 0.4 + 1.6 * (goal[:, 1] / (2 * H) + 0.5) + 0.4 * seed[:, 2]  # from the ground up
    p += (goal - p) * (1 - np.exp(-beats / quick))[:, None].astype(np.float32)

    # --- where the glass is ---
    if h.note:
        st["ring"] = 1.0
    st["ring"] *= np.exp(-beats / 0.6)
    st["size"] = ease(st["size"], np.clip(h.pitch, 0, 1), 0.25)
    t = st["turn"]
    lean = np.array([np.sin(t * 0.7), 0.5 * np.sin(t * 0.43), np.cos(t * 0.7)]) * (0.85 if floating else 0.42)
    st["lean"] = ease(st["lean"], lean, 0.5)
    away = st["xyz"] - st["lean"].astype(np.float32)
    gap = np.sqrt(np.einsum("ij,ij->i", away, away))
    r = 1.62 + 0.42 * st["size"] + 0.10 * st["ring"]

    # --- draw the flakes: hard little bars on the edge each is nearest ---
    edge, along, off = bars(p)
    shown = np.clip((st["many"] - seed[:, 3]) * 12 + 1, 0, 1) * np.clip(1.25 - off / 0.5, 0, 1)
    twinkle = 0.55 + 0.45 * np.sin(6.283 * (seed[:, 1] + st["turn"] * (0.5 + seed[:, 2])))
    shown = shown * (twinkle if floating else 0.75 + 0.25 * twinkle)
    line = np.zeros(12 * BINS + 2)
    spot = edge * BINS + (along * BINS).astype(int)
    for step in (range(-3, 4) if air else (-1, 0, 1)):
        np.maximum.at(line, np.clip(spot + step, edge * BINS, edge * BINS + BINS - 1), shown)
    snow = line[st["cell"]].astype(np.float32)
    if floating:  # only the snow inside the glass is lit
        snow *= np.where(gap < r, 1.0, 0.35 + 0.65 * st["flip"] ** 2).astype(np.float32)
    shut = 1.0 if shook < flung else 0.0
    white = max(shut, 0.85 * st["snap"] * s.drive, 0.12 * (not st["drops"]))
    cold = c["ice"] * 0.9 + (c["rose"] - c["ice"] * 0.9) * st["rose"]
    if not st["drops"]:  # held back in blue until the first shake
        cold = c["deep"] + (c["ice"] - c["deep"]) * 0.45
    if floating:
        cold = c["deep"] + (c["ice"] - c["deep"]) * (0.35 + 0.65 * st["flip"])
    pale = c["snow"] + (c["rose"] - c["snow"]) * 0.7 * st["rose"] * shut
    tone = cold + (pale - cold) * white
    push = (0.75 + 0.25 * st["kick"]) if not floating else 0.6 + 0.4 * st["flip"]
    push = max(push, 0.95 * shut)
    rgb += snow[:, None] * (tone * push * alive * f.knob["snow"] * (1 - 0.4 * h.shine * (1 - shut)))
    # --- one bar of packed snow gliding round the crystal while the rest is sparse ---
    st["glide"] += beats * 0.25 * (-1 if f.reverse else 1)
    st["guide"] = ease(st["guide"], float(floating or not st["drops"]) * (not tip), 0.06 if st["landed"] < 4 or tip else 0.5)
    if st["guide"] > 0.01:
        places, legs = st["rail1"][1]
        back = np.arange(0, 0.9, 0.01)
        if floating:
            back = np.concatenate((back, back + legs / 2))
        e, u, _ = bars(places[((st["glide"] - back) % legs / legs * len(places)).astype(int) % len(places)])
        line[:] = 0
        line[e * BINS + (u * BINS).astype(int)] = 1
        bar = line[st["cell"]].astype(np.float32) * st["guide"]
        rgb *= (1 - bar)[:, None]
        rgb += bar[:, None] * (c["snow"] * 0.85 * alive * f.knob["snow"])
        snow = np.maximum(snow, bar)
    rgb *= s.light

    # --- the voice: a ball of gold glass, there only where the frame cuts it ---
    glass = skin(gap, r, st["ring"])
    loud = min(1.0, h.level * h.shine * 1.2) * (0.6 + 0.4 * st["ring"]) * f.knob["glass"] * alive * s.hero_light
    rgb *= (1 - glass * min(1.0, loud))[:, None]
    cut = (glass * np.clip(2 * snow, 0, 1))[:, None]  # white where it cuts through the snow
    rgb += glass[:, None] * loud * (c["gold"] + (c["snow"] - c["gold"]) * cut)
    if late and not floating:  # the answer from the far side
        far = st["xyz"] + st["lean"].astype(np.float32)
        other = skin(np.sqrt(np.einsum("ij,ij->i", far, far)), r, st["ring"]) * (1 - glass)
        rgb *= (1 - other * min(1.0, loud))[:, None]
        rgb += other[:, None] * (c["ice"] * loud)

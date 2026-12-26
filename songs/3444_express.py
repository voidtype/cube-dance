"""Soup on platform two. The front of the cube is a red lacquer bowl: floor, lower posts and a hot rim at
waist height, full of amber broth that jumps with the kick. Every chord slurps cream noodles up the posts and
the broth sinks a notch, while a brass second hand ticks round the front and a train waits along the top with
its windows lit. Each phrase the slurping doubles, left post and right post by turns. At the drop the bowl is slapped upside down, its rim on the
floor, and the train goes: lit carriages tear round the top with one noodle still hanging out of the last door.
Later it dives down the front like a roller coaster, then an express passes it the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Kink  -  Express (Original Mix)", "artist": "", "bpm": 120.99, "seconds": 436}
SWATCHES = {"lacquer": "#e00812", "broth": "#ff8c14", "noodle": "#ffe6a6", "window": "#b4dcff", "brass": "#d99a1c"}
STRANDS = 6
RIM = -0.05


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unrolled: 0-1 along the front left to right, then the right side, the back and the left side
    big = np.abs(x) > np.abs(z)
    lap = np.where(big, np.where(x > 0, 1 + (1 - z) / 2, 3 + (1 + z) / 2), np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2)) % 4
    # The same round the front square: over the top, down the right, back along the floor, up the left
    tall = np.abs(y) > np.abs(x)
    loop = np.where(tall, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - y) / 2, 3 + (1 + y) / 2)) % 4
    front = z > 0.75
    st = {
        "hero": Hero("stab"), "score": Score(), "y": y, "lap": lap, "loop": loop,
        "front": np.where(front, 1.0, 0.0), "face": np.where(front, 1.0, 0.45),
        "post": np.where((np.abs(x) > 0.75) & (np.abs(z) > 0.75), 1.0, 0.0) * np.where(front, 1.0, 0.7),
        "top": np.where(y > 0.86, 1.0, 0.0), "floor": np.where(y < -0.86, 1.0, 0.0),
        "wave": 0.5 + 0.5 * np.sin(9 * y + 3 * x), "side": np.where(x > 0, 1, 0),
        "strand": np.full(STRANDS, 9.0), "which": np.zeros(STRANDS, int), "next": 0,
        "pos": 0.0, "speed": 0.0, "clock": 0.0, "level": 1.0, "slurps": 0, "kick": 0.0, "clap": 0.0,
        "tick": 0, "count": 0, "slap": 0.0, "chime": 0.0,
    }
    return {k: v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64 and k != "strand" else v
            for k, v in st.items()}


def carriages(u, head, length, size=4.0):
    """Lit windows, four to a carriage, on a train whose nose is at ``head`` edges along ``u``."""
    back = float(head % size) - u
    back -= size * np.floor(back / size)
    pane = back * 5
    n = np.floor(pane)
    glass = np.clip((0.33 - np.abs(pane - n - 0.5)) / 0.05, 0, 1) * (n % 5 != 4)
    return glass * (back < length), back


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span, y = s.ear, s.span, st["y"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["strand"][:] = 9.0
        st["level"], st["slurps"], st["speed"] = 1.0, 0, 0.0
    beats = dt / span
    st["clock"] += beats
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1 - 0.5) * (1 - np.exp(-dt / 0.12))
    storm = s.storm > 0.6
    moving = min(1.0, max(0.0, (s.storm - 0.4) * 2))
    hold = float(np.clip(s.togo / 8, 0, 1))
    st["kick"] = 1.0 if ear.kick or ear.beat and s.drive > 0.5 else st["kick"] * np.exp(-beats / 0.38)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.4)
    st["slap"] = 1.0 if s.drop else st["slap"] * np.exp(-beats / 2.0)
    st["chime"] *= np.exp(-beats / 1.5)

    # Slurp. On the chords, and twice as often each phrase, on the beat
    whole = int(np.floor(st["clock"] * 2))
    pulse, st["tick"] = whole != st["tick"], whole
    every = (4, 2, 2, 1)[(s.opened // 32) % 4] if not storm else 4 if s.scene % 2 else 2
    due = pulse and s.drive > 0.5 and whole % every == 0
    if (h.note or due) and alive > 0.3 and st["strand"].min() > (0.45 if every == 1 or storm else 0.9):
        k = st["next"]
        st["strand"][k], st["which"][k] = 0.0, k % 2
        st["next"] = (k + 1) % STRANDS
        st["slurps"] += 1
        if st["slurps"] % 16 == 0:
            st["chime"] = 1.0
    st["strand"] += beats
    sunk = 1.0 - (st["slurps"] % 16) / 16
    st["level"] += (sunk - st["level"]) * (1 - np.exp(-dt / 0.12))

    # --- the bowl, the right way up or slapped on the floor ---
    kick = st["kick"] * (0.35 + 0.65 * s.drive)
    face = st["face"]
    if not storm:
        shell = (y < RIM) * (0.35 + 0.45 * kick) * np.maximum(st["front"], (kick - 0.3) * (y < -0.6))
        rim = np.clip(1.6 - np.abs(y - RIM) / 0.05, 0, 1) * face  # the lip shows all the way round
        top = -0.95 + 0.62 * st["level"] + 0.30 * kick
        soup = (y < top) * (st["floor"] < 0.5) * st["front"]
        rgb += (shell * (1 - 0.85 * soup) * alive * (0.45 + 0.55 * hold))[:, None] * c["lacquer"]
        rgb += (soup * alive * (0.42 + 0.58 * kick) * (0.3 + 0.7 * hold))[:, None] * c["broth"]
        rgb += (rim * alive * (0.7 + 0.3 * kick))[:, None] * (0.8 * c["lacquer"] + 0.2 * c["noodle"])
    else:
        lip = st["floor"] * np.maximum(st["front"], kick) * (0.25 + 0.75 * kick)
        flip = (y > -1 + 0.95 * st["slap"]) * (y < -1 + 1.9 * st["slap"]) * st["post"]
        rgb += ((lip * face + flip) * alive)[:, None] * c["lacquer"]

    # --- the train ---
    act = s.scene % 4 if storm else 0
    goal = 0.5 if storm else 0.0
    st["speed"] += (goal - st["speed"]) * (1 - np.exp(-beats / (1.2 if storm else 3.0)))
    st["pos"] += st["speed"] * beats
    if not storm and st["speed"] < 0.06:  # it stops with its nose at the front's right corner
        st["pos"] += (np.round(st["pos"] / 4) * 4 + 1 - st["pos"]) * (1 - np.exp(-beats / 4))
    pos = st["pos"]
    if storm and act == 1:
        glass, back = carriages(st["loop"], pos, 2.9)
        where = st["front"]
        glass = glass + carriages(st["lap"], pos, 2.9)[0] * st["top"] * (1 - st["front"])
    else:
        glass, back = carriages(st["lap"], pos, 3.1 if storm else 2.0)
        where = st["top"]
    shine = (0.62 + 0.38 * st["clap"]) if storm else (0.28 + 0.3 * s.drive * st["clap"]) * (back / 2 < 0.05 + hold)
    light = np.minimum(1, glass * np.maximum(where, (1 - st["front"]) * st["top"] if act == 1 and storm else 0)) * shine
    rgb += (light * alive * max(moving, 0.0 if storm else 1.0))[:, None] * c["window"]
    if storm and act >= 2:  # the express on the other line, down on the floor
        other, _ = carriages(-st["lap"], pos * 1.0 + 1, 3.0)
        lane = st["floor"] if act == 2 else np.abs(y + 0.1) < 0.35
        rgb += (other * lane * shine * alive)[:, None] * c["window"]
    if storm:  # one noodle, caught in the last door
        tail = (back > (2.9 if act == 1 else 3.1)) * (back < 3.75) * where
        rgb += (tail * alive * s.storm * (0.6 + 0.4 * h.level))[:, None] * c["noodle"]

    # --- the second hand, ticking once a beat round the front ---
    if not storm:
        n = np.floor(st["clock"])
        hand = (n + min(1.0, 5 * (st["clock"] - n)) - 1) / 8 % 4
        gap = np.abs((st["loop"] - float(hand) + 2) % 4 - 2)
        rgb += (st["front"] * np.clip((0.09 - gap) / 0.02, 0, 1) * alive)[:, None] * c["brass"]
        rgb += (st["front"] * st["top"] * st["chime"] * alive * 0.7 * hold)[:, None] * c["brass"]
    rgb *= s.light

    # --- noodles, last, so they stay on top ---
    draw = np.zeros(len(y), np.float32)
    start = RIM - 0.1 if not storm else -1.0
    for age, w in zip(st["strand"], st["which"]):
        if age > 2.2:
            continue
        nose = start + 1.9 * age ** 0.85  # up it goes, all its length behind it, and off the top
        tail = nose - 0.7
        both = 1.0 if storm and s.scene % 2 == 0 else np.where(st["side"] == w, 1.0, 0.0)
        draw = np.maximum(draw, (y < nose) * (y > max(tail, start)) * both * (1 - 0.15 * age))
    strand = draw * st["post"] * (0.62 + 0.38 * st["wave"]) * alive * (0.75 + 0.25 * h.level) * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(1, strand))[:, None]
    rgb += strand[:, None] * c["noodle"]

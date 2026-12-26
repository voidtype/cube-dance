"""A glassblower's rod. The top front edge is the rod, and a molten gob of rose and aqua turns at each end,
sagging down the front post below, longer and longer, and caught just in time by the kick. Each bass growl
blows it into a bubble: nothing inside, only thin bright rims sliding along all the edges at once
as the wobbling skin cuts through the frame, rose on one side and aqua on the other.

The drop drops it. The gobs fall the length of the posts, hit the floor, and splinters race out from
there and stop dead: slanted pieces of glass hanging mid-fall, each pulsing its own colour to its own
part of the drums. From then on each kick lets another gob fall down a front post, left then right, to shatter along the
front of the floor, and the snare makes the rod glow orange. The growl keeps blowing, and pieces flash hot as the rim goes past. Every other
scene the pieces trade places, and from the second drop a second bubble sits inside the first.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "KOAN Sound - Prism Pulse", "artist": "", "bpm": 101.0, "seconds": 250}
SWATCHES = {"rose": "#ff2c5e", "aqua": "#00e0c4", "plum": "#7a1cff", "heat": "#ff8a2a", "clear": "#e8f6ff"}
KNOBS = {"breath": Knob(1.0, 0.3, 1.5), "pieces": Knob(1.0, 0, 1.4), "wobble": Knob(1.0, 0, 2.0)}
PADS = {"drop it": Pad("fire", "rose"), "blow": Pad("hold", "aqua")}
FLOOR, ROD = 5, 7      # the gob hangs from corner 7 and lands on corner 5
PER = 2                # pieces on each edge


def setup(cube):
    rng = cube.rng
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = rng.random()
    edges = []
    apart = lambda a: bin(a ^ FLOOR).count("1")
    for a in range(8):
        for bit in (1, 2, 4):
            b = a ^ bit
            if apart(a) < apart(b):
                idx, along = cube.route(a, b)
                edges.append((idx, along.astype(np.float32) + 0.10 * (lane[idx] - 0.5), apart(a), a & b & 1))
    n = len(edges)
    spot = (np.arange(PER) + 0.5) / PER + rng.uniform(-0.13, 0.13, (n, PER))
    p = np.asarray(cube.xyz, np.float32).copy()
    rod = (p[:, 1] > 1.05) & (p[:, 2] > 1.05)
    posts = [(side * p[:, 0] > 1.02) & (p[:, 2] > 1.02) for side in (1, -1)]
    return {"hero": Hero("bass", 45, 300), "score": Score(fade=False), "p": p, "edges": edges, "spot": spot, "goal": spot.copy(),
            "size": rng.uniform(0.04, 0.10, (n, PER)), "sill": (p[:, 1] < -1.02) & (p[:, 2] > 1.02), "falls": [9.0, 9.0], "next": 0, "part": rng.permutation(np.arange(n * PER) % 4).reshape(n, PER),
            "tint": rng.permutation(np.arange(n * PER) % 3).reshape(n, PER), "hot": np.zeros((n, PER)),
            "rod": rod.astype(np.float32), "post": posts[0] | posts[1], "posts": posts,
            "turn": np.arctan2(p[:, 2] - 1.3, np.abs(p[:, 0]) - 1.3),
            "breath": 0.0, "sag": [0.3, 0.6], "fall": 99.0, "spin": 0.0, "beats": np.zeros(4), "moves": 0,
            "fast": 0.0, "slow": 0.0, "peak": 1e-3, "age": 0.0, "armed": 0.0, "drops": 0, "broken": False, "odd": False, "hit": 1.0}


def landed(f, st, ear, beats):
    """This song's drops are plain to hear: suddenly half as loud again as the last bars. True on the beat it lands."""
    if f.audio.wave is None or not beats:
        return False
    loud = float(np.sqrt(np.square(np.asarray(f.audio.wave).mean(axis=1)).mean()))
    st["age"] += beats
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-f.dt / (0.10 if loud > st["fast"] else 0.3)))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 6))
    st["peak"] = max(st["slow"], st["peak"] * np.exp(-f.dt / 300))
    st["armed"] -= beats
    if st["age"] > 10 and st["fall"] > 32 and (not st["drops"] or st["slow"] < 0.75 * st["peak"]) and st["fast"] > max(1.5 * st["slow"], 0.75 * st["peak"], 0.2):
        st["armed"] = 1.2
    if st["armed"] > 0 and st["fast"] > 0.21 and (ear.beat or ear.kick):
        st["armed"], st["hit"] = 0.0, st["fast"]
        return True
    if 4 < st["fall"] < 6 and st["broken"] and st["slow"] < 0.42 * st["hit"] and st["fast"] < 0.6 * st["hit"]:
        st["broken"], st["fall"], st["age"] = False, 99.0, -16.0     # only one loud hit: back on the rod, caught in time
        st["drops"] = max(0, st["drops"] - 1)
    if st["broken"] and st["fall"] > 16 and st["slow"] < 0.55 * st["peak"]:
        st["broken"] = False          # gone quiet: melted down and back on the rod
    elif not st["broken"] and st["age"] > 20 and st["slow"] > max(0.2, 0.7 * st["peak"]):
        st["broken"] = True           # came in halfway through
    return False


def bubble(st, size, spin, wobble, at):
    """Metres-ish from every light to the skin of a wobbling, turning, squashed bubble."""
    q = turned(st["p"], spin, 0.45 * np.sin(spin * 0.7), 0.3 * np.cos(spin * 0.53), at)
    a, b = 1 + 0.16 * wobble * np.sin(spin * 2.1), 1 - 0.13 * wobble * np.sin(spin * 1.7 + 1)
    r = np.sqrt((q[:, 0] / a) ** 2 + (q[:, 1] / b) ** 2 + q[:, 2] ** 2)
    return r - size, q[:, 0] / np.maximum(r, 0.1)


def render(f, rgb):
    st, k, c, p = f.state, f.knob, f.colour, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda rate: 1 - np.exp(-beats * rate)
    if f.discontinuity:
        st.update(breath=0.0, sag=[0.3, 0.6], falls=[9.0, 9.0], fall=99.0, fast=0.0, slow=0.0, age=0.0, armed=0.0, broken=False)
    st["fall"] += beats
    if landed(f, st, ear, beats) or f.pad["drop it"].pressed:
        st["drops"] += 1
        st["broken"] = True
        st["fall"] = 0.0
        st["goal"][:] = st["spot"]
    t = st["fall"]
    broken, scene = st["broken"], int(min(t, 990) // 32)
    st["spin"] += beats * (0.22 + 0.5 * h.level)
    blow = 1.0 if f.pad["blow"].active else h.level * (0.45 + 0.55 * h.pitch)
    if st["broken"]:              # only the open growls blow glass once it's loud
        blow = np.clip((blow - 0.25) / 0.6, 0, 1.1)
    st["breath"] += (blow - st["breath"]) * ease(7 if blow > st["breath"] else 2.2)
    breath = st["breath"] * k["breath"]

    # --- the pieces, hanging where they were thrown ------------------------------------------
    if broken and t > 0.5:
        # two sets take turns on the kick, one answers the snare, one the growl
        hit = np.array([ear.kick and not st["odd"], ear.kick and st["odd"], ear.snap, h.note], float)
        st["odd"] ^= bool(ear.kick)
        st["beats"] = np.maximum(hit, st["beats"] * np.exp(-beats * 1.9))
        if scene % 2 and ear.beat and ear.beats % 2 == 0:       # trade places, half of them at a time
            st["moves"] += 1
            some = (st["part"] % 2) == st["moves"] % 2
            st["goal"][some] = np.roll(st["goal"], 1, axis=1)[some]
        st["spot"] = st["spot"] + (st["goal"] - st["spot"]) * ease(6)
        tones = np.stack((c["rose"], c["aqua"], c["plum"]))
        longer = 1.0 + 0.25 * (st["drops"] > 1)
        slip = 0.03 * np.sin(st["spin"] * 0.8 + st["part"])
        for i, (idx, along, far, front) in enumerate(st["edges"]):
            out = np.clip((t - 0.5 - 0.35 * far) / 0.4, 0, 1)
            if out <= 0:
                continue
            for j in range(PER):
                at = (st["spot"][i, j] + slip[i, j]) * (1 - (1 - out) ** 2)
                on = np.abs(along - at) < st["size"][i, j] * longer * (1.7 if front else 1.1)
                fresh = np.exp(-max(0.0, t - 0.5 - 0.35 * far) * 0.9)
                low = 0.24 if front else 0.09
                v = (low + (1 - low) * max(st["beats"][st["part"][i, j]] ** 1.4, fresh)) * k["pieces"]
                rgb[idx[on]] += v * (tones[st["tint"][i, j]] * (1 - 0.25 * fresh) + c["clear"] * 0.25 * fresh)

    # --- the fall ----------------------------------------------------------------------------
    drip = (1.3 - p[:, 1]) / 2.6            # 0 at the rod, 1 on the floor
    if t < 0.9:
        head = np.clip(t / 0.5, 0, 1) ** 2 * 1.05
        gob = st["post"] * (drip < head) * (drip > head - 0.42 + 0.3 * (t > 0.5))
        rgb += (gob * np.clip((0.9 - t) / 0.35, 0, 1))[:, None] * c["clear"]
        rgb += (st["post"] * (drip < head) * 0.6 * np.clip(0.9 - t, 0, 1))[:, None] * c["rose"]
        rgb += (st["rod"] * np.clip(1 - t, 0, 1))[:, None] * c["heat"]
        splash = (p[:, 1] < -1.05) * (np.hypot(np.abs(p[:, 0]) - 1.3, p[:, 2] - 1.3) < max(0.0, t - 0.45) * 5)
        rgb += (splash * 0.8)[:, None] * c["aqua"]
    elif not broken:
        # --- the gob on the rod: it sags until a kick turns it back up -----------------------------
        heat = 0.35 + 0.65 * float(np.clip((st["fast"] - 0.06) / 0.16, 0, 1))      # louder is hotter
        st["sag"] = [min(0.92, v + beats * 0.085 * (1.0 + v)) for v in st["sag"]]
        if ear.kick or (ear.beat and ear.beats % 2 == 0):       # the longer one is caught
            one = int(st["sag"][1] > st["sag"][0])
            st["sag"][one] = max(0.32, st["sag"][one] - 0.24)
        long = np.where(p[:, 0] > 0, *st["sag"]) + 0.05 * np.sin(st["turn"] * 2 + st["spin"] * 4)
        swirl = np.sin(st["turn"] * 2 + drip * 9 - st["spin"] * 6) > 0
        body = st["post"] * (drip < long)
        rim = st["post"] * (np.abs(drip - long) < 0.035)
        rgb += (body * ~rim * swirl * heat * 0.85)[:, None] * c["rose"] + (body * ~rim * ~swirl * heat * 0.6)[:, None] * c["aqua"]
        rgb += (rim * heat)[:, None] * c["clear"]
        band = np.sin(p[:, 0] * 5 + 1.6 * np.abs(p[:, 1] - 1.2) - st["spin"] * 5) > 0.1    # hot bands roll along the rod
        rgb += (st["rod"] * np.where(band, 0.5 + 0.4 * ear.thump, 0.10) * heat)[:, None] * c["heat"]
    # --- while it's loud, a gob falls on each kick and shatters along the front of the floor -----------
    if broken and t > 2:
        if ear.kick or (ear.beat and ear.beats % 4 == 0 and min(st["falls"]) > 1.5):
            st["next"] ^= 1
            st["falls"][st["next"]] = 0.0
        for n, tone in enumerate((c["rose"], c["aqua"])):
            st["falls"][n] += beats
            age = st["falls"][n]
            if age > 2.2:
                continue
            if age < 0.75:
                head = 0.12 + 1.3 * (age / 0.6) ** 2
                i = np.flatnonzero(st["posts"][n] & (drip < head) & (drip > head - 0.45))
                tip = (drip[i] > head - 0.14)[:, None]
                rgb[i] = tip * c["clear"] + ~tip * tone
            if age > 0.45:
                gap = 1.3 - p[:, 0] if n == 0 else p[:, 0] + 1.3      # metres from the corner it landed on
                far = 1.7 * (1 - np.exp(-(age - 0.45) * 5))
                i = np.flatnonzero(st["sill"] & (gap < far) & (((gap * 3.2 + 0.4 * p[:, 1]) % 1.0) < 0.62))
                rgb[i] += np.exp(-(age - 0.45) * 1.5) * (0.8 * tone + 0.3 * c["clear"])
        i = np.flatnonzero(st["rod"])
        rgb[i] += 0.95 * st["beats"][2] * c["heat"]
    rgb *= 1 - 0.45 * min(1.0, breath) * (t > 2)
    rgb *= s.light if t > 1 else 1.0

    # --- the breath: thin rims sliding along the frame ----------------------------------------------
    if breath > 0.1 and t > 0.9:
        show = np.clip(breath * 5 - 0.5, 0, 1)
        if broken:
            for n in range(2 if st["drops"] > 1 else 1):
                size = 1.15 + 1.0 * min(1.2, breath) - 0.35 * n
                d, side = bubble(st, size, st["spin"] * (1 - 1.7 * n), k["wobble"], (0.42 - 0.8 * n, 0.15, 0.36 - 0.7 * n))
                rim = np.clip(2 - np.abs(d) / np.where(p[:, 2] > 0.95, 0.05, 0.026), 0, 1) * show
                mix = np.clip(0.5 + 2.2 * side, 0, 1)[:, None]
                i = np.flatnonzero(rim)
                rgb[i] += rim[i, None] * (c["rose"] * mix[i] + c["aqua"] * (1 - mix[i]) + 0.3 * c["clear"])
        else:                     # still on the rod: a small one round each end
            d = np.sqrt((np.abs(p[:, 0]) - 1.3) ** 2 + (p[:, 1] - 1.3) ** 2 + (p[:, 2] - 1.3) ** 2) - 0.35 - 0.9 * breath
            rim = np.clip(2 - np.abs(d) / 0.03, 0, 1) * show * ~st["post"]
            rgb += (rim * 0.9)[:, None] * c["aqua"]

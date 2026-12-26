"""A cartoon round bomb. Four hands wait at the four corners of the front: red, gold, green
and red. The bomb is a black ball with a lime rim and a yellow wick spitting sparks, and each ragga shout
throws it round the front to another hand, which grabs it with three fingers. Before a drop it swells
and blinks. Then it goes off in mid-air: fat red, gold and green wedges fly out from the middle in chunks,
the smoke clears to four sooty corners, and somebody lights another. While the drums play every kick pops a smaller
burst out of one hand, two hands clap on the snare, the bass lights scorched wedges behind them, and later slices of colour turn round the cube like a sound system's parasol.
From the second drop there are two bombs to juggle and they pop in pairs."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ragga Bomb", "artist": "Skrillex", "bpm": 174, "seconds": 258}
SWATCHES = {"lime": "#9cff10", "wick": "#ffe04a", "red": "#ff1a10", "gold": "#ffae00", "green": "#00c832", "soot": "#5c2a10"}
HANDS = (1, 7, 5, 3)                        # the corners of the front face, where the crowd is
SIZE = 0.52


def setup(cube):
    p, rng = cube.xyz.astype(np.float32), cube.rng
    corners = np.asarray(cube.corner_xyz, np.float32)

    def wedges(middle, count):
        """Cut space into fat wedges from a point: how far out each light is, and in which wedge."""
        off = p - np.asarray(middle, np.float32)
        far = np.linalg.norm(off, axis=1)
        ways = rng.standard_normal((count, 3)).astype(np.float32)
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        return far, (off / (far[:, None] + 1e-4) @ ways.T).argmax(axis=1)

    far, which = wedges((0.25, -0.2, 0.3), 26)
    reach = np.stack([np.linalg.norm(p - corners[k], axis=1) for k in HANDS])
    pace = 0.75 + 0.5 * rng.random(26)
    axis = np.abs(p[None] - corners[list(HANDS)][:, None]).argmax(axis=2)
    turn = np.arange(4)[:, None]
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "p": p, "corners": corners,
            "far": far, "wedge": which, "pace": pace[which].astype(np.float32), "reach": reach,
            "part": (np.floor(reach / 0.24).astype(int) + axis) % 3,
            "long": (0.72 + 0.14 * ((axis + turn) % 3)).astype(np.float32), "block": np.floor(far / 0.24) % 3 > 0,
            "step": (np.floor(far / 0.16) * 0.16).astype(np.float32),
            "around": (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)).astype(np.float32), "y": p[:, 1],
            "grain": rng.random(cube.n).astype(np.float32),
            "bombs": [[0, 0, 0, 9.0], [2, 2, 2, 9.0]], "grab": np.zeros(4), "pops": [], "last": 9.0, "who": 0,
            "blink": 0.0, "slice": 0.0, "lit": 9.0, "spit": 0.0, "clap": 0, "busy": 0.0}


def lit(rgb, tone, power):
    on = np.flatnonzero(power > 0.004)
    rgb[on] += power[on].astype(np.float32)[:, None] * np.asarray(tone, np.float32)


def where(st, bomb):
    """The middle of a bomb: up and over two edges, slowing at the top."""
    a, via, b, t = bomb
    A, V, B = (st["corners"][k] for k in (HANDS[a], via, HANDS[b]))
    if t >= 1 or a == b:
        return B
    if via == HANDS[b]:                                       # straight along one edge
        return A + (B - A) * (t + 0.08 * np.sin(2 * np.pi * t))
    go = 2 * (t + 0.08 * np.sin(2 * np.pi * t))
    return A + (V - A) * go if go < 1 else V + (B - V) * (go - 1)


def throw(st, bomb, rng, taken):
    a = bomb[2]
    b = int(rng.choice([k for k in range(4) if k != a and k != taken]))
    bits = [k for k in (4, 2, 1) if (HANDS[a] ^ HANDS[b]) & k]
    ways = [HANDS[a] ^ k for k in bits]
    via = max(ways, key=lambda k: (k & 2, rng.random()))      # over the top if there's a way
    bomb[:] = [a, via, b, 0.0]


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    hands = (c["red"], c["gold"], c["green"], c["red"])
    if f.discontinuity:
        st["pops"].clear()
        st["lit"] = 9.0
    two = s.drops >= 2
    if s.drop:
        st["lit"] = -5.0                                     # nothing to throw till somebody lights another
        st["pops"].clear()
    st["lit"] += beats
    st["last"] += beats
    st["spit"] += beats * 5
    st["grab"] *= np.exp(-beats / 0.9)
    out = st["lit"] < 0
    storm = s.storm if s.since > 4 else 0.0
    act = s.scene % 3 if s.drops else 0
    st["busy"] += (float(s.drive > 0.5) - st["busy"]) * (1 - np.exp(-beats / 0.5))
    busy = st["busy"] * (s.since > 2)
    power = busy * max(0.8 if s.drops else 0.55, storm)                      # smaller until it has gone off
    st["clap"] += int(ear.snap)

    # --- the bass lights scorched wedges, torn in blocks, a new set each scene -------------------
    if busy > 0.05 and act != 2:
        pick = (st["wedge"] + 3 * s.scene) % 12
        for j in range(3):
            lit(rgb, hands[j], st["block"] * (pick == j) * (0.24 + 0.6 * ear.rumble) * power * alive)

    # --- the hands, sooty after a blast ------------------------------------------------------
    for k in range(4):
        r = st["reach"][k]
        grab = st["grab"][k]
        if out and s.since > 1.5:
            ash = (r < 0.75) * (0.35 + 0.65 * ((st["grain"] * 31 + np.floor(st["spit"] / 3) * 0.17) % 1))
            lit(rgb, c["soot"], ash * 1.3 * min(1.0, s.since - 1.5))
        else:                                                 # three fingers, reaching out as it lands
            clap = ear.crack * busy * ((k + st["clap"]) % 2 == 0)
            tip = SIZE + 0.16 + 0.55 * max(grab, clap)
            lit(rgb, hands[k], (r > SIZE + 0.08) * (r < tip) * (0.30 + 1.0 * max(grab, 0.8 * clap)) * alive)

    # --- kicks pop bursts out of the hands -------------------------------------------------------
    if ear.kick and busy > 0.4 and st["last"] > 0.9 and act != 2:
        st["last"], st["who"] = 0.0, (st["who"] + 1) % 4
        st["pops"] = st["pops"][-3:] + [[st["who"], 0.0]]
        if two:
            st["pops"].append([(st["who"] + 2) % 4, 0.0])
    for pop in st["pops"]:
        pop[1] += beats
        k, t = pop
        if t > 2.5:
            continue
        r = st["reach"][k]
        size = (1.25 + 0.7 * storm) * (1 - np.exp(-t / 0.35))
        part = st["part"][k]                                  # torn into blocks as it goes
        reach = size * st["long"][k]
        on = np.flatnonzero((r < reach) & (r > size * min(0.9, 0.55 * t)) & (part > 0))
        shade = part[on] + (r[on] > 0.75 * reach[on])         # 1, 2 or 3: which of the three colours
        tones = np.array([hands[(k + j) % 3] for j in range(3)], np.float32)
        fade = min(1.0, max(0.0, 1.9 - 0.75 * t)) * alive * (0.35 + 0.75 * power)
        rgb[on] += tones[shade - 1] * np.float32(fade)
    st["pops"] = [pop for pop in st["pops"] if pop[1] <= 2.5]

    # --- slices of a parasol, turning a notch on each beat ---------------------------------------------
    if act == 2 and busy > 0.05:
        if ear.beat:
            st["slice"] += 1
        notch = st["slice"] - 1 + min(1.0, f.audio.beat * 3)
        lean = st["around"] + 0.045 * st["y"]
        cell = np.floor((lean + notch / 24) * 12) % 12
        part = ((lean + notch / 24) * 12) % 1
        glow = (0.35 + 0.65 * ear.thump) * power * alive
        for j, tone in enumerate((c["red"], c["gold"], c["green"])):
            lit(rgb, tone, (cell % 6 == 2 * j) * (part < 0.8) * glow)

    # --- it goes off -----------------------------------------------------------------------------------------
    if s.since < 5:
        t = s.since
        front = 2.9 * (1 - np.exp(-t / 0.45)) + 0.55
        r, w = st["step"], st["wedge"]
        lead = front * st["pace"]
        tail = 0.5 + 2.4 * np.clip((t - 1.5) / 3.5, 0, 1)             # the back of each wedge burns away
        left = (r < lead) * (r > tail * (1.6 - 0.55 * st["pace"]))
        fade = np.clip((5 - t) / 2, 0, 1) * (1.0 + 0.4 * np.exp(-t))
        for j, tone in enumerate((c["red"], c["gold"], c["green"])):
            lit(rgb, tone, left * (w % 4 == j) * fade)
        rim = np.abs(st["far"] - 0.5 - 2.6 * t) < 0.10
        lit(rgb, c["wick"], rim * (t < 1.0) * 1.2)

    rgb *= (1 - 0.20 * h.shine) * s.light

    # --- the bomb, last so it stays on top ---------------------------------------------------------------------
    bombs = st["bombs"][:2 if two else 1]
    if h.note and not out:
        rest = [b for b in bombs if b[3] >= 1]
        if rest:
            b = rest[int(rng.integers(len(rest)))]
            throw(st, b, rng, next((o[2] for o in bombs if o is not b), -1))
    due = np.clip(1 - s.togo / 16, 0, 1) if s.togo < 16 else 0.0
    st["blink"] += beats * (0.25 + 0.5 * due)
    if out:
        return
    p, show = st["p"], alive * s.hero_light * min(1.0, st["lit"] * 2)
    for b in bombs:
        was = b[3]
        b[3] += beats / (1.6 if s.drive > 0.5 else 2.2)
        if was < 1 <= b[3]:
            st["grab"][b[2]] = 1.0
        spot = where(st, b)
        flying = b[3] < 1
        size = (0.36 if flying else SIZE) + 0.42 * due + 0.05 * ear.thump
        off = p - spot
        far = np.sqrt(np.einsum("ij,ij->i", off, off))
        rgb[far < size + 0.05] *= 0.0                          # black, whatever is behind it
        on = 1.0 if due == 0 or st["blink"] % 1 < 0.6 else 0.25
        rim = np.abs(far - size) < 0.10 + 0.03 * flying
        lit(rgb, c["lime"], rim * (0.85 + 0.6 * h.shine) * on * show)
        if due > 0.05:                                          # about to blow, it glows red from inside
            lit(rgb, c["red"], (far < size * due) * 0.7 * on * show)
        long = 0.32 + 0.35 * h.level + 0.45 * flying
        spark = (far > size + 0.05) * (far < size + long)
        spark = spark * ((st["grain"] * 61 + np.floor(st["spit"]) * 0.618) % 1 < 0.42 * (1 - (far - size) / long))
        lit(rgb, c["wick"], spark * 1.3 * show)

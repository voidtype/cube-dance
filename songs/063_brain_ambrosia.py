"""A brain seen thinking, and the nectar that turns its head.

The corners are nerve cells and the edges are the fibres between them, cut into beads. A signal
never slides: it HOPS bead to bead, as real nerves do, and forks wherever it meets a cell.
- The lead is the train of thought. Each note bursts one cell and its branches white, then hops
  down a fibre to the cell where the next note will go off. High notes pull it up the frame.
- The intro is a mind at rest: near dark, one cell answering each kick with a short reach.
- The groove has four ways to think, eight bars each: a fork that branches to the far corner, two
  halves of the brain arguing across the bridge between them, a worry going round and round the
  same bent loop, and a memory that comes back every bar with one more piece filled in.
- Bass swells the fibres round the busy cell and its opposite. With no beat, slow sleep waves roll through.
- The ambrosia is gold. Early on it only stains the cells the lead has touched, and a few keep it.
  On the drop the brain goes silent but for one cell, and the idea spreads from it a cell a beat
  until all eight have it. After that the colours are swapped: they all think it, together, in
  pairs, and the old violet thoughts only flicker at the edges. A second drop starts from two ends.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brain Ambrosia", "artist": "Hedflux", "bpm": 108, "seconds": 327}
SWATCHES = {"rest": "#3a12c8", "spark": "#28e0d0", "nectar": "#ff9a08", "flesh": "#ff2458", "white": "#fff4dc"}
KNOBS = {"thought": Knob(1.0, 0, 1.5), "nerves": Knob(1.0, 0.2, 1.5)}
PADS = {"idea": Pad("fire", "nectar"), "forget": Pad("fire", "rest")}
BEADS = 6
CELL = 12 * BEADS  # signals live on 72 beads and then 8 cells
NEVER = 1e6


def setup(cube):
    at = Place(cube)
    ends = [(a, a ^ d) for a in range(8) for d in (4, 2, 1) if a < a ^ d]
    edge_of = {e: i for i, e in enumerate(ends)}
    spot = CELL + at.near.astype(int)
    bead = np.zeros(cube.n, np.float32)
    sheath = np.full(cube.n, 9.0, np.float32)  # how far along the fibre from the nearest cell
    for i, (a, b) in enumerate(ends):
        idx, p = cube.route(a, b)
        keep = ~cube.corners[idx]
        idx, p = idx[keep], p[keep]
        p = np.clip((p - p.min()) / np.ptp(p), 0, 0.9999)
        spot[idx] = i * BEADS + (p * BEADS).astype(int)
        inside = np.abs(p * BEADS % 1 - 0.5) * 2
        bead[idx] = np.clip((0.68 - inside) * 6, 0, 1)
        sheath[idx] = np.minimum(p, 1 - p) * 2
    c = cube.corners
    tip = np.linalg.norm(cube.xyz - cube.corner_xyz[at.near], axis=1)
    bead[c] = (1 - 0.6 * tip / tip[c].max())[c]
    dist = np.array([[bin(a ^ b).count("1") for b in range(8)] for a in range(8)])
    k = (np.arange(BEADS) + 1) / (BEADS + 1)
    fork = np.zeros((8, CELL + 8), np.float32)  # when a signal from each cell gets everywhere, in edges
    for s in range(8):
        for i, (a, b) in enumerate(ends):
            fork[s, i * BEADS:(i + 1) * BEADS] = dist[s, a] + k if dist[s, a] < dist[s, b] else dist[s, b] + 1 - k
        fork[s, CELL:] = dist[s]
    half = np.zeros(CELL + 8, int)  # which half of the brain, 2 for the bridge
    side = (cube.corner_xyz[:, 0] > 0).astype(int)
    half[CELL:] = side
    for i, (a, b) in enumerate(ends):
        half[i * BEADS:(i + 1) * BEADS] = side[a] if side[a] == side[b] else 2
    # The bent loop: six edges that never lie flat, round one pair of opposite cells
    loop, a = np.full(CELL + 8, NEVER, np.float32), 1
    for j, d in enumerate((2, 1, 4, 2, 1, 4)):
        b = a ^ d
        i = edge_of[min(a, b), max(a, b)]
        loop[CELL + a] = j
        loop[i * BEADS:(i + 1) * BEADS] = j + (k if a < b else 1 - k)
        a = b
    # The memory: eight pieces, each a cell and some of the beads around it
    order = cube.rng.permutation(8)
    piece = np.stack([(fork[c] < 0.45) | (cube.rng.random(CELL + 8) < 0.07) for c in order])
    return {"hero": Hero("lead", 300, 800), "score": Score(), "at": at, "ends": edge_of, "spot": spot,
            "bead": bead, "sheath": sheath, "fork": fork, "half": half, "loop": loop, "piece": piece,
            "corner": c, "up": (cube.corner_xyz[:, 1] > 0),
            "pulses": [], "cell": 0, "was": -1, "pitch": 0.5, "idea": np.zeros(CELL + 8, np.float32),
            "stain": np.zeros(CELL + 8, np.float32), "burst": np.zeros(CELL + 8, np.float32),
            "spread": 99.0, "from": [0], "beat": 0, "kick": 0.0, "turn": 0.0, "sleep": 0.0, "calm": 0.0,
            "argue": np.zeros(2), "recall": np.zeros(8, np.float32), "clock": 0.0, "step": -1}


def send(s, times, speed, power, fade):
    """Start a signal. ``times`` says when it gets to each bead, in edges."""
    s["pulses"] = s["pulses"][-9:] + [[0.0, times, speed, power, fade]]


def path(s, a, b):
    """The hop along one fibre."""
    times = np.full(CELL + 8, NEVER, np.float32)
    i = s["ends"][min(a, b), max(a, b)] * BEADS
    times[i:i + BEADS] = s["fork"][a, i:i + BEADS]
    times[CELL + b] = 1.0
    return times


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, rng = m.ear, f.cube.rng
    beats = f.dt / m.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["pulses"].clear()
        for name in ("idea", "stain", "burst"):
            s[name][:] = 0
        s.update(spread=99.0, beat=0, sleep=0.0, calm=0.0)
        s["recall"][:] = 0
    nerves = f.knob["nerves"] * alive
    won = m.drops > 0 or s["spread"] < 90

    # --- the idea takes hold ---------------------------------------------------------
    if m.drop or f.pad["idea"].pressed:
        s["pulses"].clear()
        s["from"] = [s["cell"], s["cell"] ^ 7] if m.drops > 1 else [s["cell"]]
        s["spread"], won = 0.0, True
        s["idea"][:] = 0
        s["stain"][:] = 0
    if f.pad["forget"].pressed:
        s["spread"], won, m.drops = 99.0, False, 0
        s["idea"][:] = 0
    s["spread"] += beats
    # The first cell takes its three whole branches at once, then it's a cell a beat
    reach = np.maximum(0, np.min(s["fork"][s["from"]], axis=0) - 0.9)
    since = s["spread"] - reach  # beats since the idea got to each bead
    if won:
        s["idea"] = np.maximum(s["idea"], (since >= 0) * 1.0)
    else:
        s["idea"] *= np.exp(-beats / 40)
        kept = min(3, m.opened // 64)  # the cells that already have a taste for it
        for j in range(kept):
            near = s["fork"][(0, 6, 5)[j]] < 0.3
            s["idea"][near] = np.maximum(s["idea"][near], 0.8)
    s["stain"] *= np.exp(-beats / 3)
    s["burst"] *= np.exp(-beats / 0.45)
    s["kick"] *= np.exp(-beats / 0.4)
    s["argue"] *= np.exp(-beats / 0.45)
    s["recall"] *= np.exp(-beats / 0.6)
    s["clock"] += beats
    grooving = float(np.clip(m.drive * 1.6 - 0.4, 0, 1))
    s["calm"] += ((1 - grooving) - s["calm"]) * (1 - np.exp(-beats / 2))
    act = m.opened // 32
    spreading = won and s["spread"] < 4
    scene = -1 if act < 1 and not won else m.scene % 4

    # --- the lead: a thought moving cell to cell ----------------------------------------
    if h.note:
        a = s["cell"]
        s["burst"][:] = np.maximum(s["burst"], np.clip(1.15 - 1.3 * s["fork"][a], 0, 1) * (s["fork"][a] < 0.62))
        s["stain"] = np.maximum(s["stain"], s["fork"][a] < 0.3)
        want_up = h.pitch > s["pitch"] + 0.04 or h.pitch > 0.75
        turns = [a ^ d for d in (4, 2, 1) if a ^ d != s["was"]]
        lift = [b for b in turns if s["up"][b] != s["up"][a]]
        flat = [b for b in turns if s["up"][b] == s["up"][a]]
        pick = lift if lift and want_up != s["up"][a] else flat or turns
        b = int(pick[rng.integers(len(pick))])
        s["thought"] = [0.0, path(s, a, b)]
        s["was"], s["cell"] = a, b
        s["pitch"] = h.pitch
    elif h.on:  # a held note holds its cell
        hold = s["fork"][s["was"]] < 0.35 if s["was"] >= 0 else s["fork"][s["cell"]] < 0.35
        s["burst"][hold] = np.maximum(s["burst"][hold], 0.75 * h.level)

    # --- the groove: four ways to think ----------------------------------------------------
    if ear.beat and grooving > 0.2:
        n = s["beat"]
        s["beat"] += 1
        s["kick"] = 1.0
        if scene == -1:
            send(s, np.where(s["fork"][n % 4 * 3 % 8] < 0.8, s["fork"][n % 4 * 3 % 8], NEVER), 1.6, 0.9, 0.4)
        elif scene == 0 and not spreading:
            if n % 2 == 0 or won:
                a = (n // 2 * 3) % 8 if not won else n * 3 % 8
                both = np.minimum(s["fork"][a], s["fork"][a ^ 7]) if won else s["fork"][a]
                send(s, both, 2.0, 1.0, 0.45)
        elif scene == 1 and not spreading:
            side = n % 2
            s["argue"][side] = 1.0
            # and the answer hops over the bridge
            over = np.full(CELL + 8, NEVER, np.float32)
            start = 4 * side
            bridge = s["half"] == 2
            over[bridge] = np.min(s["fork"][[start, start + 1, start + 2, start + 3]], axis=0)[bridge]
            send(s, over, 1.3, 0.9, 0.25)
    if scene == 3 and grooving > 0.2 and not spreading:
        step = int(s["clock"] * 2)
        if step != s["step"]:
            have = 3 + min(5, int(ear.beats % 32) // 5)
            if step % 8 < have:
                s["recall"][step % 8] = 1.0
        s["step"] = step

    glow = np.zeros(CELL + 8, np.float32)  # a signal's coloured tail
    head = np.zeros(CELL + 8, np.float32)  # and its white tip
    for p in s["pulses"]:
        p[0] += beats * p[2]
        late = p[0] - p[1]
        here = (late >= 0) * p[3]
        glow = np.maximum(glow, here * np.exp(-np.maximum(late, 0) / p[4]) - 0.04)
        head = np.maximum(head, here * np.exp(-np.maximum(late, 0) / 0.10))
    s["pulses"] = [p for p in s["pulses"] if p[0] < 6]
    if scene == 1:
        left_right = np.append(s["argue"], 0.0)[s["half"]]
        ripple = 0.55 + 0.45 * np.cos(np.pi * 3 * (s["fork"][0] - 1.5 * s["clock"]))
        glow = np.maximum(glow, left_right * ripple)
    elif scene == 2:
        s["turn"] += beats * (1.5 if won else 1.0)
        behind = (s["turn"] - s["loop"]) % (2 if won else 3)
        on = s["loop"] < 99
        # Moves in steps, so it hops
        glow = np.maximum(glow, on * (behind < 0.9) * np.exp(-behind / 0.42) * (0.55 + 0.45 * s["kick"]))
        head = np.maximum(head, on * (behind < 0.16) * 0.8)
        glow[CELL + np.array([0, 7]) if s["loop"][CELL] > 99 else []] = s["kick"] * 0.8
    elif scene == 3:
        glow = np.maximum(glow, (s["piece"] * s["recall"][:, None]).max(axis=0))
    glow, head = glow * grooving, head * grooving

    # Asleep: slow bands roll out from wherever the thought is
    if s["calm"] > 0.02:
        wave = np.cos(np.pi * (0.9 * s["fork"][5] - 0.25 * s["clock"]))
        glow = np.maximum(glow, s["calm"] * 0.42 * np.clip(wave, 0, 1) ** 2)
    rest = 0.10 * np.clip(np.sin(0.4 * s["clock"] + 2.4 * np.arange(CELL + 8)) - 0.45, 0, 1)  # a few beads idle
    rest[CELL:] += 0.10

    # --- colour: violet and teal thoughts, or gold ones -----------------------------------------
    gold = np.clip(s["idea"] + 0.8 * s["stain"], 0, 1)[:, None]
    hot = np.clip(glow, 0, 1)[:, None]
    old = c["rest"] + (c["spark"] - c["rest"]) * hot**1.5
    new = c["flesh"] + (c["nectar"] - c["flesh"]) * hot**0.7
    tone = old + (new - old) * gold
    glow = glow * (1 + 0.35 * grooving)
    power = rest + 0.10 * s["stain"] + 1.25 * glow
    power = np.where(power > 0.09, power, 0)  # a bead is on or it's off
    light = tone * power[:, None] + c["white"] * (0.55 * head)[:, None]
    if won and s["spread"] < 9:
        fresh = (since >= 0) * np.exp(-np.maximum(since, 0) / 0.9)
        tip = (since >= 0) * np.exp(-np.maximum(since, 0) / 0.22)
        gone = np.where(since >= 0, 1.0, 0.0)[:, None]
        light = light * gone + c["nectar"] * (1.4 * fresh)[:, None] + c["white"] * (0.9 * tip)[:, None]
    spot = s["spot"]
    rgb += light[spot] * (s["bead"] * nerves)[:, None]

    # The bass swells the fibres outward from the cell
    swell = ear.rumble * grooving * (0.35 + 0.35 * min(act, 2) / 2 + 0.35 * m.storm * won)
    fibre = np.clip((swell - s["sheath"]) * 9, 0, 1) * (0.26 + 0.30 * s["kick"])
    shade = c["rest"] + (c["flesh"] - c["rest"]) * gold
    awake = (since >= 0) if spreading else np.ones(CELL + 8)
    # but only the cells that are thinking of something
    awake = awake * (s["fork"][[s["cell"], s["cell"] ^ 7]].min(axis=0) < 1)
    rgb += (shade * (awake * nerves)[:, None])[spot] * fibre[:, None]

    rgb *= (1 - 0.42 * h.shine * min(1.0, f.knob["thought"])) * m.light

    # --- the thought itself, on top ---------------------------------------------------------------
    # In the quiet a thought is one tight point. The groove lets it fill whole branches.
    now = np.clip(s["burst"] - 0.40 * s["calm"], 0, 1) ** 1.3 * (1 - 0.25 * s["calm"])
    spark = 0.0 * now
    if "thought" in s:
        t = s["thought"]
        t[0] += beats * 2.2
        late = t[0] - t[1]
        spark = (late >= 0) * np.exp(-np.maximum(late, 0) / 0.30)
    top = c["white"] * (1.35 * now)[:, None] + c["nectar"] * (0.9 * spark + 0.35 * s["burst"])[:, None]
    solid = 0.25 + 0.75 * s["bead"]  # the burst fills the gaps too
    rgb += top[spot] * (solid * f.knob["thought"] * alive * m.hero_light)[:, None]
    f.light("idea", c["nectar"], 0.3 + 0.7 * s["kick"])

"""A chameleon trying on feelings. It grips one post, tail coiled round the foot of it, and its two eyes
swivel along the roof edges each in its own time. A block of moss, plum or rust slides up from the edge
beside it and soaks into the skin in hard-sided patches. The singer is its pulse: each syllable is a pale
band that runs down the body from the head. When the beat goes, so does most of the animal: only its eyes and scraps of skin stay.

The drop shoots its tongue: one thin pink line round three edges to the far corner of the cube, where a
fly is buzzing. It sticks, snaps back, and the skin flushes the colour of what it ate. After that it
hunts, vanishes and turns up on another post, hides as a shadow in a patterned skin that covers all the
posts, and meets a second one whose tongue crosses its own.
Once the drums are going the feeling is catching: a second one grips the other front post, the pattern of its skin spreads
along every rail as wide as the bass is loud and jumps on at each kick, and each snare is a pale shiver that runs from the
middle of the rails out to the posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "How You Gonna Feel", "artist": "Commix/Steve Spacek", "bpm": 174, "seconds": 378}
SWATCHES = {"moss": "#4f9a10", "plum": "#7a1590", "rust": "#e04a08", "tongue": "#ff4f9a", "eye": "#ffe9a0"}
KNOBS = {"skin": Knob(1.0, 0.3, 1.5), "nerves": Knob(1.0, 0.3, 2.0)}
PADS = {"tongue": Pad("fire", "tongue"), "vanish": Pad("hold", "plum")}
MOODS = ("moss", "plum", "rust")
FEET = (5, 4, 5, 4)                                    # the floor corner of each post it can sit on: the crowd's two, once turned


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    # Patches with hard sides: a few long waves folded together
    patch = sum(np.sin(cube.xyz @ rng.normal(0, 4.2, 3) + rng.uniform(0, 6)) for _ in range(4))
    patch = (np.argsort(np.argsort(patch)) / cube.n).astype(np.float32)
    posts = []
    for foot in FEET:
        near = np.hypot(cube.xyz[:, 0] - cube.corner_xyz[foot][0], cube.xyz[:, 2] - cube.corner_xyz[foot][2])
        idx = np.flatnonzero(near < 0.42)
        posts.append({"idx": idx, "y": (cube.xyz[idx, 1] / 1.3).astype(np.float32), "patch": patch[idx], "foot": foot,
                      "tail": [cube.route(foot, foot ^ d) for d in (4, 2, 1)],
                      "eyes": [cube.route(foot ^ 2, foot ^ 2 ^ d) for d in (4, 1)]})
    outer = (np.abs(cube.xyz) > 1.2).sum(axis=1) >= 2     # the outermost strip of each edge: a thin line
    beasts = [{"post": n, "next": n, "seen": 0.0, "mood": 2 * n, "soak": 1.0, "loan": 0.0, "look": np.array([0.2, 0.4]),
               "aim": np.array([0.3, 0.5]), "wait": np.array([1.0, 2.5]), "tongue": None, "way": (4, 2, 1), "reach": 3.0}
              for n in (0, 1)]
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "posts": posts, "outer": outer, "patch": patch,
            "allposts": np.flatnonzero(at.post), "beasts": beasts, "bands": [], "coil": 0.0, "step": 0.0,
            "buzz": 0.0, "last": -1, "rails": np.flatnonzero(~at.post), "railpatch": patch[~at.post], "side": np.abs(at.z[~at.post]).astype(np.float32),
            "near": (at.x[~at.post] > 0.7).astype(np.float32) * 0.025, "bass": 0.0, "hop": 0.0, "to": 0.0, "shiver": 9.0, "kick": 9.0}


def add(rgb, where, tone, much):
    """Add a colour to those of the lights in ``where`` that get any."""
    lit = np.flatnonzero(much > 0.004)
    rgb[where[lit]] += (tone if tone.ndim == 1 else tone[lit]) * much[lit, None].astype(np.float32)


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        st["bands"].clear()
        st["shiver"] = st["kick"] = 9.0
        for beast in st["beasts"]:
            beast["tongue"] = None
    alive = min(1.0, 3 * f.energy)
    run, storm, thump = s.drive, s.storm, ear.thump * s.drive
    st["coil"] += beats * (0.05 + 0.10 * run)
    st["step"] += beats * run
    st["buzz"] += beats
    scene = s.scene % 4 if storm > 0.5 else 0
    if s.drops % 2 == 0 and storm > 0.5:
        scene = (2, 3, 0, 1)[scene]
    if h.note:
        st["bands"] = st["bands"][-3:] + [0.0]
    st["bands"] = [b + beats * 0.55 for b in st["bands"] if b < 1.9]
    fire = s.drop or f.pad["tongue"].pressed
    calm = run < 0.5
    pair = storm > 0.5 and scene == 2 or run > 0.6 and s.opened >= 16 and not (scene == 1 and storm > 0.5) or calm and s.calm > 4 and s.drops > 0
    new_scene = storm > 0.5 and s.scene != st["last"]
    st["last"] = s.scene if storm > 0.5 else -1
    licking = 0.0

    # --- the skin it hides in: all four posts wear the pattern, and the animal is a hole in it ---
    hiding = scene == 1 and storm > 0.5
    if hiding:
        idx = st["allposts"]
        wave = (st["patch"][idx] + 0.05 * st["coil"]) % 1.0
        for n, mood in enumerate(MOODS):
            on = np.abs(wave - (n + 0.5) / 3) < 0.075 + 0.03 * thump
            add(rgb, idx, c[mood], on * 0.85 * alive * k["skin"])

    # --- the feeling spreads: the same patches along all the rails, as strong as the drums are ---
    go = run * alive
    st["bass"] += (ear.rumble * run - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["shiver"] += beats
    st["kick"] += beats
    if (ear.kick or s.drop) and st["kick"] > 0.6:
        st["kick"], st["to"] = 0.0, st["to"] + 0.11
    if ear.snap and not ear.kick and st["shiver"] > 1.5:
        st["shiver"] = 0.0
    st["hop"] += (st["to"] - st["hop"]) * (1 - np.exp(-beats / 0.10))
    if go > 0.08:
        idx = st["rails"]
        wave = (st["railpatch"] + float((0.05 * st["coil"] + st["hop"]) % 1)) % 1.0
        grown = min(1.0, 0.45 + s.opened / 48)
        width = float((0.035 + 0.045 * st["bass"]) * grown) + st["near"]
        first = st["beasts"][0]["mood"]
        for n in (0, 1):  # the feeling it has, and the one it's about to have
            on = np.flatnonzero(np.abs(wave - 0.25 - 0.5 * n) < width)
            rgb[idx[on]] += c[MOODS[(first + n) % 3]] * ((0.62 + 0.30 * thump + 0.25 * storm) * go * k["skin"])
        if st["shiver"] < 1.2:
            spot = 1.05 * st["shiver"] / 1.1
            hit = idx[np.flatnonzero(np.abs(st["side"] - spot) < 0.13)]
            rgb[hit] = c["eye"] * (0.95 * go * min(1.0, 2.4 - 2 * st["shiver"]))

    for n, beast in enumerate(st["beasts"]):
        if n and not pair:
            beast["seen"], beast["tongue"] = 0.0, None
            continue
        # --- where it is. It never walks across: it vanishes in patches and turns up elsewhere ---
        if s.drop:                                                        # out of nowhere, in full view
            beast["post"] = beast["next"] = n
            beast["seen"] = 1.0
        elif new_scene and s.since > 4 or n and new_scene:
            beast["next"] = (beast["post"] + (1 if n == 0 else 0)) % 4
        if n and not s.drop:
            beast["next"] = (st["beasts"][0]["next"] + 1) % 4   # always on the post across from the first
        gone = beast["next"] != beast["post"] or f.pad["vanish"].held or calm and s.calm > 4
        full = 1.0 if s.opened >= 16 or s.drops else 0.45
        want = 0.0 if gone else full
        if calm and s.calm > 4 and beast["next"] == beast["post"] and not f.pad["vanish"].held:
            want = 0.42 + 0.25 * h.level * h.shine      # not quite gone: scraps of skin that fill in as the voice sings
        beast["seen"] += np.clip(want - beast["seen"], -beats / 2.5, beats / 3)
        if beast["seen"] <= 0.001 and beast["next"] != beast["post"]:
            beast["post"] = beast["next"]
        seen = beast["seen"]
        post = st["posts"][beast["post"]]
        foot, idx, y = post["foot"], post["idx"], post["y"]
        head = foot ^ 2

        # --- a new feeling, borrowed from the edge beside it ---
        if beast["loan"] <= 0 and beast["soak"] >= 1 and beast["tongue"] is None:
            beast["loan"] = 0.001
        if beast["loan"] > 0:
            beast["loan"] += beats / 12
        if beast["loan"] >= 1:
            beast["loan"], beast["soak"] = 0.0, 0.0
            beast["mood"] += 1
        beast["soak"] = min(1.0, beast["soak"] + beats / 5)
        now, was, soon = (c[MOODS[(beast["mood"] + j) % 3]] for j in (0, -1, 1))
        if beast["loan"] > 0 and seen > 0.2:
            edge, out = post["tail"][(0, 2)[beast["mood"] % 2]]
            slide = 0.86 - 0.80 * np.clip(beast["loan"] * 1.6 - 0.6, 0, 1) ** 2
            add(rgb, edge, soon, (np.abs(out - slide) < 0.11) * 0.9 * alive * min(1.0, beast["loan"] * 6))

        # --- the body: it rocks forward and back, the way they do, before it dares a step ---
        rock = 0.09 * np.sin(np.pi * st["step"] / 2 + n) + 0.05 * thump
        top, low = 1.12, float(-0.50 + rock - 0.18 * np.sin(np.pi * st["step"] / 16))
        body = (y < top) & (y > low) & (post["patch"] < seen * 1.02)
        depth = (top - y) / (top - low)                                    # 0 at the head, 1 at the tail
        soaked = depth + 0.35 * (post["patch"] - 0.5) < 1.4 * beast["soak"] - 0.2
        ribs = (depth * 5 + 0.06 * st["coil"] + 0.6 * post["patch"]) % 1.0 > 0.26 - 0.12 * storm  # dark markings across it
        tone = np.where(soaked[:, None], now, was)
        glow = body * ribs * alive * k["skin"] * (0.55 + 0.45 * h.level * h.shine + 0.25 * thump + 0.55 * storm)
        if hiding:
            rgb[idx[np.flatnonzero((y < top) & (y > low))]] = 0           # a chameleon-shaped hole
        else:
            add(rgb, idx, tone, glow)
        for band in st["bands"]:                                          # each syllable runs down it
            lit = (np.abs(depth - band) < 0.045) & (y > low) & (y < top)
            add(rgb, idx, (tone * 0.7 + c["eye"] * 0.6), lit * alive * s.hero_light * (0.35 + 0.65 * max(seen, 0.3)))
        age = beast["tongue"]
        if age is not None and age > 1.6:                                 # what it caught goes down in one pink lump
            lump = np.abs(depth - (age - 1.6) * 1.2) < 0.10
            rgb[idx[np.flatnonzero(lump & (y > low) & (y < top))]] = c["tongue"] * alive
        # the tail: a spiral over the three edges that meet at its foot, wound tighter by the bass
        for arm, (edge, out) in enumerate(post["tail"]):
            long = 0.46 + 0.30 * storm - 0.10 * thump
            turn = (out / 0.17 + arm / 3 + st["coil"]) % 1.0
            coil = (turn < 0.42) & (out < long * (0.4 + 0.6 * seen)) & (seen > 0.05) & ~((arm == 1) & (out > 0.18))
            add(rgb, edge, now, coil * (1.1 - 0.7 * out) * (0.7 + 0.4 * storm) * alive * (not hiding or 0.5))

        # --- the tongue ---
        if fire and (not n or pair):
            beast["tongue"], beast["way"], beast["reach"] = 0.0, ((4, 2, 1), (1, 2, 4))[(s.drops + n) % 2], 3.0
        hunt = storm > 0.6 and ear.beat and s.since > 3 and (ear.beats - s._began) % (16 if hiding else 4 if s.since < 17 else 8) == (2 if n and s.since < 17 else 4 if n else 0)
        if hunt and not gone and beast["tongue"] is None:
            beast["tongue"] = 0.0
            beast["way"] = tuple(int(v) for v in cube.rng.permutation([4, 2, 1]))
            if beast["way"][0] == 2:
                beast["way"] = beast["way"][1:] + (2,)                     # not down its own post
            beast["reach"] = float(cube.rng.choice([1.6, 2.4, 3.0]))
        tip, reach = -1.0, beast["reach"]
        if beast["tongue"] is not None:
            beast["tongue"] += beats
            age = beast["tongue"]
            tip = reach * (1 - (1 - min(1.0, age / 0.9)) ** 2.5) if age < 1.6 else reach * max(0.0, 1 - ((age - 1.6) / 0.8) ** 2)
            licking = max(licking, float(np.clip(2.8 - age, 0, 1)))
            if age > 2.4:
                beast["tongue"], tip = None, -1.0
                beast["mood"] += 1                                         # it tastes of something
                beast["soak"], beast["loan"] = 0.05, 0.0
        beast["draw"] = (head, tip)
        # the fly it's after, buzzing where the tongue will land
        if storm > 0.3 or s.togo < 24:
            at = head
            for leg, d in enumerate(beast["way"]):
                if reach - leg <= 1.0001:
                    edge, out = cube.route(at, at ^ d)
                    spot = min(0.93, reach - leg) + 0.05 * np.sin(5.1 * st["buzz"]) * np.sin(2.3 * st["buzz"])
                    if beast["tongue"] is None or beast["tongue"] < 0.8:
                        add(rgb, edge, c["eye"], (np.abs(out - spot) < 0.022) * alive * (0.6 + 0.4 * np.sin(9 * st["buzz"])))
                    break
                at ^= d

        # --- the eyes, each minding its own business ---
        beast["wait"] -= beats * k["nerves"] * (1 if run > 0.5 else 0.5)
        for e in (0, 1):
            if beast["wait"][e] < 0:
                beast["aim"][e] = cube.rng.uniform(0.17, 0.80)
                beast["wait"][e] = cube.rng.choice([1.0, 2.0, 3.0, 5.0])
        beast["look"] += (beast["aim"] - beast["look"]) * (1 - np.exp(-beats / 0.16))
        for e, (edge, out) in enumerate(post["eyes"]):
            gap = np.abs(out - beast["look"][e])
            ring = (gap < 0.075) & (gap > 0.026)                           # a bright ring, a dark pupil
            rgb[edge[np.flatnonzero(gap <= 0.12)]] = 0
            add(rgb, edge, c["eye"], ring * 0.85 * alive)

    if licking > 0:
        rgb *= 1 - (0.28 - 0.10 * storm) * licking
    rgb *= s.light
    for beast in st["beasts"][:2 if pair else 1]:
        at, tip = beast["draw"]
        for leg, d in enumerate(beast["way"]):
            if tip <= leg:
                break
            edge, out = cube.route(at, at ^ d)
            wide = st["outer"][edge] if s.since > 3 else st["outer"][edge] | (np.abs(cube.xyz[edge]) > 1.2).any(axis=1) & cube.edges[edge]
            thin = wide & (out + leg < tip)
            blob = np.abs(out + leg - tip) < 0.075
            rgb[edge] = np.maximum(rgb[edge] * (1 - blob[:, None]), c["tongue"] * (thin | blob)[:, None])
            rgb[edge] += 0.35 * blob[:, None]
            at ^= d
    f.light("tongue", c["tongue"], 0.3 + 0.7 * storm)

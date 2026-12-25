"""The king of the bongo is hiding in the leaves, and all you ever see of him comes in pairs.

Two hot dots are his hands. Each drum hit slaps them down on the other one of two edges, and the gap
between them gets cheekier as the bars go by: neat, then wide, then one hand on the wrong edge entirely.
Big almond leaves, solids lit only where the frame cuts them, sway in the dark and flinch at a slap.
When he stops playing, two eyes open somewhere you weren't looking, and blink.

The intro is hands and one leaf. Each new part is announced by a beat of darkness and one giant slap: two
huge hard-edged solids, orange and yellow, cream where they overlap, that burst into travelling shells (late in the song, two slaps running).
They're pipes for the drums, balls for the leaves, square blocks for the town. A low hit is his left hand
and rings the big drum, a high one is his right and rings the small one. In the middle comes the night:
almost nothing but two big eyes that widen with the voice, and two red dots creeping along the frame.
After it the drums come back tipped over and crossing, then with the leaves, then everything at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Bongo Bong", "artist": "", "bpm": 0, "seconds": 158}
SWATCHES = {"leaf": "#0c9a2c", "lime": "#8be000", "left": "#ff5a00", "right": "#ffc400", "hide": "#e01808",
            "eye": "#fff3c8", "town": "#1430ff", "sign": "#ff1f86"}

H = 1.2  # metres from the middle to an edge
# Pairs of parallel edges to play on: the way the edge runs, then where each of the two sits
DUETS = [(0, (0, -1, 1), (0, -1, -1)), (1, (-1, 0, 1), (1, 0, 1)), (2, (1, 1, 0), (-1, 1, 0)),
         (0, (0, 1, 1), (0, -1, 1)), (1, (1, 0, 1), (-1, 0, -1)), (2, (-1, -1, 0), (1, -1, 0))]
GAPS = [0.8, 0.8, 1.1, 0.8, 1.5, 0.7, 2.2, 0.9]       # metres between the hands, slap after slap
SHIFT = [0, 0, 0.3, -0.3, 0, 0.75, 0, -0.8]              # and how far off the middle they land
# Leaves: where, yaw, roll, length
LEAVES = [((-1.15, 0.75, 1.15), 0.7, 0.5, 1.0), ((1.15, -0.5, -1.15), 2.2, -0.6, 1.1), ((1.1, 1.1, 1.0), 0.2, 1.3, 0.95),
          ((-1.1, -1.1, -0.9), 1.4, 1.1, 0.95), ((0.9, -1.15, 1.15), -0.4, 1.8, 0.8)]
#        leaves drums town hands tumble night
ACTS = [(1, 0, 0, 1, 0, 0), (0, 1, 0, 1, 0, 0), (5, 0, 0, 2, 0, 0), (0, 0, 1, 1, 0, 0), (0, 0, 0, 0, 0, 1),
        (0, 1, 0, 2, 1, 0), (4, 0, 0, 1, 0, 0), (2, 0, 1, 2, 0, 0), (0, 1, 0, 1, 0, 0), (0, 0, 0, 0, 0, 1),
        (3, 1, 0, 2, 1, 0), (0, 0, 1, 2, 0, 0), (5, 1, 0, 2, 1, 0)]
FROM = [0, 11, 4, 9]                                     # where the story picks up after each drop
# The giant slaps: where the two solids land, never quite opposite each other
GIANTS = [((-1.2, -0.7, 1.2), (0.5, 0.9, 1.2)), ((1.2, 0.9, 1.0), (-0.3, -1.2, 1.1)), ((-1.2, 1.2, 0.2), (1.2, -0.5, 1.2)),
          ((1.2, -1.2, 0.5), (0.9, 0.7, -1.2))]


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    near = []                                              # the lights each leaf can reach as it flies off
    for at, _, _, long in LEAVES:
        path = np.array(at)[None] * np.linspace(1, 1.8, 9)[:, None]
        gap = np.linalg.norm(xyz[:, None] - path[None], axis=2).min(axis=1)
        near.append(np.flatnonzero(gap < 0.95 * long))
    q = np.floor((cube.xyz + 1.3) / 0.44).astype(int)      # the town is built of square windows
    room = (q * np.array([1, 11, 121])).sum(axis=1)
    order = cube.rng.random(room.max() + 1)
    return {"hero": Hero("voice", 220, 1000), "score": Score(fade=False), "xyz": xyz, "near": near,
            "room": order[room], "pane": (((cube.xyz + 1.3) / 0.44 % 1.0) > 0.2).sum(axis=1) >= 2,
            "slaps": 0, "since": 9.0, "act": 0, "open": 0.0, "mix": np.zeros(3), "sway": 0.0, "roll": 0.0,
            "ghost": [], "hands": [], "skins": np.zeros(2), "eyes": 0, "awake": 0.0, "voice": 0.0, "side": 0,
            "creep": Walkers(cube, 2), "night": 0.0, "count": 0, "scene": 0, "came": 99.0, "giant": 0}


def hands_at(slap, count, bold):
    """Where the hands land for this slap: a list of (place, along-axis, which hand)."""
    found = []
    for pair in range(count):
        axis, *spots = DUETS[(slap // 16 + 3 * pair) % len(DUETS)]
        i = (slap + 3 * pair) % 8
        gap, off = 0.8 + (GAPS[i] - 0.8) * bold, SHIFT[i] * bold
        for hand in (0, 1):
            # The joke at the end of a phrase: one hand is on the other edge
            spot = spots[(slap + (hand if i == 7 and bold > 0.6 else 0)) % 2]
            place = np.array(spot, float) * H
            place[axis] = np.clip(off + (hand - 0.5) * gap, -1.15, 1.15)
            found.append((place, axis, hand))
    return found


def dab(xyz, at, r):
    """The few lights inside a small ball, and how far in they are."""
    off = np.abs(xyz[:, 0] - np.float32(at[0]))
    who = np.flatnonzero(off < r + 0.03)
    who = who[np.abs(xyz[who, 1] - np.float32(at[1])) < r + 0.03]
    return (who, inside(ball(xyz[who] - np.float32(at), r))[:, None])


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    s = st["score"].follow(f, st["hero"])
    ear, xyz, beats = s.ear, st["xyz"], dt / s.span
    if f.discontinuity:
        st.update(slaps=0, since=9.0, ghost=[], hands=[], awake=0.0, came=99.0, count=0)
        st["skins"][:] = 0
    alive = min(1.0, 4 * f.energy)
    st["since"] += beats
    st["voice"] += (st["hero"].level * alive - st["voice"]) * (1 - np.exp(-dt / 0.12))

    # Which part of the story: the leaves only open once the band has been in a while
    act = 0 if s.opened < 16 and not s.drops else 1 + (int(s.scene) + FROM[s.drops % 4]) % 12
    st["came"] += beats
    st["count"] += bool(ear.beat)
    if s.scene != st["scene"] or s.drop:
        st["scene"], st["count"] = s.scene, 0
    if act != st["act"] or s.drop:
        st["act"], st["open"] = act, 1.0
        if act and not ACTS[act][5] and alive > 0.1:       # the giant slap that opens a new part
            st["came"], st["giant"] = 0.0, st["giant"] + 1
    st["open"] *= np.exp(-beats / 1.5)
    leaves, drums, town, pairs, tumble, night = ACTS[act]
    st["night"] += (night - st["night"]) * (1 - np.exp(-beats / 0.3))
    st["mix"] += (np.array([leaves > 0, drums, town]) - st["mix"]) * (1 - np.exp(-beats / 0.5))
    leafy, drummy, towny = st["mix"]
    bold = min(1.0, st["slaps"] / 48)

    # --- a slap ---------------------------------------------------------------
    if (ear.kick or ear.snap or ear.beat) and st["since"] > 0.4 and alive > 0.1:
        st["ghost"] = [(p, a, h, 1.0) for p, a, h in st["hands"]]
        st["slaps"] += 1
        st["since"], st["awake"] = 0.0, st["awake"] if night else 0.0
        st["hands"] = hands_at(st["slaps"], pairs, bold)
        # A high hit is his right hand, a low one his left. Only a bare beat takes turns
        st["side"] = 1 if ear.snap and not ear.kick else 0 if ear.kick and not ear.snap else 1 - st["side"]
        st["skins"][st["side"]] = 1.0
    hit = np.exp(-st["since"] / 0.35)
    st["skins"] *= np.exp(-beats / 0.55)

    # --- leaves: two big balls overlapping make an almond, lit only where the frame is inside ---
    st["sway"] += beats / 8
    if leafy > 0.02:
        for i, (at, yaw, roll, long) in enumerate(LEAVES[:max(leaves, 1)]):
            wag = 0.22 * np.sin(2 * np.pi * (st["sway"] + 0.23 * i)) + 0.16 * hit * (1 if i % 2 else -1)
            out = np.array(at) * (1 + 0.8 * st["open"])
            who = st["near"][i]
            r = 1.35 * long
            # An almond is round about its short axis, so one distance along that axis is enough
            across = turned(np.eye(3), yaw + wag, 0.3 * wag, roll + wag)[:, 0]
            v = xyz[who] - np.float32(out)
            thin = np.abs(v @ across)
            d = np.sqrt((v * v).sum(axis=1) + np.float32(1.6 * r) * thin + np.float32(0.64 * r * r)) - np.float32(r)
            keep = d < 0.06
            who, thin, d = who[keep], thin[keep], d[keep]
            rib = inside(thin - 0.035) * (d < 0)
            body = inside(d) * (0.30 + 0.25 * st["voice"])
            rgb[who] += (leafy * alive * body)[:, None] * c["leaf"] + (
                leafy * alive * 0.5 * np.maximum(rib, skin(d, 0.05)))[:, None] * c["lime"]

    # --- the two drums ----------------------------------------------------------
    if drummy > 0.02:
        st["roll"] += beats / 16 * tumble
        lean = 2 * np.pi * st["roll"]
        walls = []
        for i, (x, z, r, tint) in enumerate(((-0.62, 0.45, 0.95, "hide"), (0.85, -0.6, 0.62, "right"))):
            struck = st["skins"][i]
            if tumble:                                     # tipped over, they're close enough to cross
                x, z, r = 0.55 * x, 0.55 * z, r + 0.12
            a, b = np.float32(np.cos(lean)), np.float32(np.sin(lean) * (1 if i == 0 else -1))
            px, py = xyz[:, 0] * a + xyz[:, 1] * b, xyz[:, 1] * a - xyz[:, 0] * b
            wall = np.sqrt(np.square(px - np.float32(x)) + np.square(xyz[:, 2] - np.float32(z))) - np.float32(r + 0.10 * struck)
            walls.append(wall)
            who = np.flatnonzero(wall < 0.14)
            wall, py = wall[who], py[who]
            # The shell is a thin line, the struck head a band at one end that sinks as it rings
            shell = skin(wall, 0.13) * (0.4 + 0.6 * struck)
            head = inside(wall) * inside(np.abs(py - 1.22 + 0.5 * (1 - struck)) - 0.17) * struck
            rgb[who] += (drummy * alive * np.maximum(shell, head))[:, None] * c[tint]
        if tumble:                                         # only where one drum is inside the other
            who = np.flatnonzero(np.maximum(*walls) < -0.02)
            both = drummy * alive * (0.25 + 0.75 * st["skins"].max())
            rgb[who] = rgb[who] * (1 - both) + both * c["eye"]

    # --- the big town ------------------------------------------------------------
    if towny > 0.02:
        turn = (st["room"] + 0.137 * (st["slaps"] // 4)) % 1.0  # someone's always turning a light on or off
        rgb[st["pane"] & (turn < 0.17)] += towny * alive * 0.55 * c["town"]
        rgb[st["pane"] & (turn > 0.95)] += towny * alive * (0.35 + 0.5 * st["voice"]) * c["sign"]

    # --- the giant slap: two solids land filled, then only their shells fly on -----------------
    came = st["came"]
    held = 2 if act >= 10 else 1                           # late in the song he slaps twice, in two places
    if came < held + 2.5:
        rgb *= np.clip((came - held) / 2.5, 0.05, 1)
        far = max(0.0, came - held)
        fade = float(not 0.75 < came < 1 or held == 1) if came < held else (1 - far / 2.5) ** 1.5
        depth = []
        for k, at in enumerate(GIANTS[(st["giant"] + (held == 2 and came >= 1)) % len(GIANTS)]):
            v = xyz - np.array(at, np.float32)
            big = (1.45 if k == 0 else 1.2) + 0.55 * far
            if drums and not leaves:
                d = np.hypot(v[:, 2], v[:, 1 if k else 0]) - np.float32(0.85 * big)
            elif town:
                d = box(v, 0.72 * big, 0.72 * big, 0.72 * big)
            else:
                d = ball(v, big)
            depth.append(d)
            tint = c[("town", "sign")[k]] if town else c[("left", "right")[k]]
            show = inside(d) if came < held else skin(d + 0.12, 0.16)
            rgb += (show * fade * alive)[:, None] * tint
        both = np.maximum(*depth) if came < held else np.abs(np.maximum(*depth) + 0.12) - 0.1
        both = (inside(both) * fade * alive)[:, None]
        rgb *= 1 - both
        rgb += both * c["eye"]

    # --- the night: two big eyes on the voice, two red dots creeping up on you ---------------------
    st["creep"].move(np.array([1.0, 0.8]) * beats * 0.7 * np.exp(-st["since"] / 0.4))
    if st["night"] > 0.05:
        dark = st["night"] * max(0.2, alive)
        for k, at in enumerate(st["creep"].at):
            who, dot = dab(xyz, at, 0.17 + 0.05 * hit)
            rgb[who] += dot * dark * c["hide" if k else "left"]
        look = st["slaps"] // 12                            # they shut, and open somewhere else
        axis, *spots = DUETS[(look * 2 + 1) % len(DUETS)]
        lid = 0.0 if st["slaps"] % 12 == 11 else 1.0
        for side in (-1, 1):
            at = np.array(spots[look % 2], float) * H
            at[axis] = 0.42 * side + 0.3 * np.sin(look * 2.4)
            who, eye = dab(xyz, at, 0.21 + 0.17 * st["voice"])
            rgb[who] = rgb[who] * (1 - eye) + eye * lid * dark * c["eye"]

    # --- he's stopped: two eyes, somewhere else --------------------------------------
    if st["since"] > 1.6 and st["awake"] == 0:
        st["eyes"], st["awake"] = st["eyes"] + 1, 0.01
    if st["awake"] > 0 and not night:
        st["awake"] += beats
        axis, *spots = DUETS[(st["eyes"] * 2 + 1) % len(DUETS)]
        lid = np.clip(st["awake"] * 3, 0, 1) * (0.1 if 2.0 < st["awake"] % 4 < 2.25 else 1.0)
        for side in (-1, 1):
            at = np.array(spots[st["eyes"] % 2], float) * H
            at[axis] = 0.27 * side + 0.35 * np.sin(st["eyes"] * 2.4)
            who, eye = dab(xyz, at, 0.18 + 0.05 * st["voice"])
            rgb[who] = rgb[who] * (1 - eye) + eye * lid * max(0.25, alive) * c["eye"]

    # --- the hands, last and brightest. They land, spring apart and settle back -----------
    size = (0.29 - 0.05 * towny) * f.size
    bounce = abs(np.sin(np.pi * min(st["since"], 2.0) * 2)) * np.exp(-st["since"] / 0.5)
    shown = max(0.0, 1 - max(0.0, st["since"] - 1.3) / 0.4) * alive
    for p, axis, hand, _ in st["ghost"]:
        who, dot = dab(xyz, p, size * 0.7)
        rgb[who] += dot * (0.5 * np.exp(-st["since"] / 0.12) * alive) * c["hide"]
    landed = []
    for p, axis, hand in st["hands"]:
        q = p.copy()
        q[axis] += (hand * 2 - 1) * 0.28 * bounce
        landed.append((q, hand))
        # A dark cuff round each hand, so it's a separate dot even in front of a leaf or a window
        cuff, dark = dab(xyz, q, size * 1.9)
        rgb[cuff] *= 1 - 0.9 * dark * shown
    for q, hand in landed:
        hard = hit if hand == st["side"] else 0.0          # the hand you just heard lands bigger and hotter
        who, dot = dab(xyz, q, size * (0.8 + 0.75 * hard))
        paint = c["right" if hand else "left"] * (1 - 0.5 * hard) + c["eye"] * 0.5 * hard
        rgb[who] = rgb[who] * (1 - dot * shown) + dot * shown * (0.6 + 0.4 * hard) * paint

    # The last beat before a new part is dark, all but an ember where his hand was
    last = s.opened == 15 if act == 0 else st["count"] == 31
    if (last or s.togo < 1) and st["since"] < 1.4 and came > 5:
        rgb *= 0.06

"""A fairground high striker at midnight, for a rolling two-step tune called Hit the Target.

The four posts are striker towers with painted lamps. Every growl of the bass throws the white-hot
puck up the next tower, lighting the lamps under it, and it hangs there while the note is held. The
kick is the hammer on the pad at the bottom. The snare is the bell: the puck slams home and a hard
red and cream target opens out from that top corner.

Intro: one tower and a weak arm. The puck gets a third of the way, then a half, then nearly there,
and the bell never rings. Breakdown: the crowd has gone. One puck floats down like a feather past a
few festoon bulbs swinging on the top wire. Drop: the hammer lands, all four pucks go up in one beat
and the bells answer with targets. Then the scenes turn over: the strikers, a gunsight hunting for a
corner, a giant mallet swinging through the frame, and towers tipped on their sides. Each bell wins
a lamp on the prize board along the top. The second drop is a duel, red player against teal.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Hit the Target", "artist": "DLR/Break", "bpm": 172, "seconds": 334}
SWATCHES = {"red": "#ff1408", "cream": "#ffe0a8", "teal": "#00c9b0", "bulb": "#ff8a10", "hot": "#fff4e0"}
KNOBS = {"arm": Knob(1.0, 0.5, 1.4), "target": Knob(1.0, 0.0, 1.4), "bulbs": Knob(1.0, 0.0, 1.5)}
PADS = {"hammer": Pad("fire", "hot"), "bell": Pad("fire", "red")}
FEET = (1, 4, 0, 5)     # bottom corners, crossing the cube each time
RUNGS = 9
BOARD = 32              # prize lamps round the top wire


def setup(cube):
    at = Place(cube)
    c = {k: np.array(list(bytes.fromhex(v[1:])), np.float32) / 255 for k, v in SWATCHES.items()}

    def tower(a, b, low, high, mid=c["bulb"]):
        idx, along = cube.route(a, b)
        rung = np.minimum((along * RUNGS).astype(int), RUNGS - 1)
        part = along * RUNGS - rung
        t = rung / (RUNGS - 1)
        paint = np.where((t < 0.4)[:, None], low, np.where((t < 0.75)[:, None], mid, high))
        return idx, along, ((part > 0.2) & (part < 0.85)).astype(np.float32), paint.astype(np.float32)

    towers = [tower(a, a ^ 2, c["teal"], c["red"]) for a in FEET]
    duel = [tower(a, a ^ 2, *[c["teal" if i in (1, 3) else "red"]] * 3)
            for i, a in enumerate(FEET)]
    # Tipped over: four rails, top and bottom, that chase each other the wrong way
    tipped = [tower(a, b, c["teal"], c["red"]) for a, b in ((0, 4), (7, 3), (5, 1), (2, 6))]
    wire = at.up > 0.955
    spot = at.around * BOARD
    lamp = np.where(wire & (np.abs(spot % 1 - 0.5) < 0.24), spot.astype(int), 999)
    return {"hero": Hero("bass", 70, 260), "score": Score(), "at": at, "towers": towers, "duel": duel,
            "tipped": tipped, "lamp": lamp, "pucks": [], "bells": [], "turn": 0, "blows": np.zeros(4),
            "last": 0, "won": 0, "kick": 9.0, "swing": 0.0, "aim": 6, "sight": np.zeros(3), "lock": 0.0,
            "feather": 1.0, "sway": 0.0, "bell_wait": 0.0, "strong": 0.0, "side": 0, "volley": 9.0,
            "growl": 0.0, "storm": False}


def bullseye(gap, age):
    """Red and cream rings leaving a corner. Hard sided, and black between them."""
    back = age * 1.25 - gap                       # edges behind the front
    ring = np.floor(back / 0.17)
    on = (back > 0) & (ring < 5) & (ring % 2 == 0)
    return on, ring


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, sc = st["hero"], st["at"], st["score"]
    s = sc.follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["pucks"].clear(), st["bells"].clear()
        st.update(won=0, volley=9.0, feather=1.0, growl=0.0, storm=False)
        st["blows"][:] = 0
    # Growls heard lately. While the bass still talks it isn't a breakdown, whatever the kick does
    st["growl"] = st["growl"] * np.exp(-beats / 8) + h.note
    talks = st["growl"] > 1.3
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    st["storm"] = storm = s.drop or s.storm > (0.28 if st["storm"] else 0.45) or st["storm"] and chorus and talks
    calm = s.calm > 5 and not talks and not storm
    show = storm or s.drops > 0 and not calm       # the stalls stay open between the drops
    second = s.drops >= 2
    scene = int(s.scene) % 4 if show else 0
    if show:
        scene = ((0, 2, 3, 1) if second else (0, 1, 2, 3) if storm else (3, 0, 2, 0))[scene]
    act = min(2, s.opened // 32) if not s.drops else 2
    st["bell_wait"] -= beats
    st["kick"] += beats
    st["volley"] += beats
    st["blows"] *= np.exp(-beats / 0.3)

    # --- the player -----------------------------------------------------------------
    # A puck is [tower, age in beats, how high it goes, where it left from, still held]
    def throw(which, high, base=0.0):
        st["pucks"] = [p for p in st["pucks"] if p[0] != which][-5:] + [[which, 0.0, high, base, True]]

    if s.drop or f.pad["hammer"].pressed:
        st["volley"], st["won"] = 0.0, 0
        st["bells"].clear(), st["pucks"].clear()
        for i in range(4):
            throw(i, 1.0)
        st["blows"][:] = 1.0
        st["bell_wait"] = 0.9
    volley = st["volley"] < 2.0
    knock = (ear.kick or ear.beat and s.drive > 0.4) and st["kick"] > 0.6 and not calm and not volley
    # The hammer throws the puck too, if the bass hasn't just done it
    if (h.note or knock and h.since > 0.4 * s.span) and not volley and not calm:
        st["turn"] += 1
        if storm:
            which = st["turn"] % 4
            high = 0.42 + 0.5 * min(1.0, h.pitch * 1.3)
        else:                                      # one tower, a weak arm that gets better
            which = 0 if act < 2 else st["turn"] % 2
            high = (0.30, 0.52, 0.80)[act] + 0.08 * (h.pitch - 0.5)
        throw(which, min(0.94, high * k["arm"]))
        st["last"] = which
    if knock:
        st["kick"] = 0.0
        st["blows"][st["last"]] = 1.0
    ring = ear.snap and storm and st["bell_wait"] <= 0
    if ring or f.pad["bell"].pressed:
        st["bell_wait"] = 1.4
        st["won"] += 1
        i = st["last"]
        old = [p for p in st["pucks"] if p[0] == i]
        throw(i, 1.0, max(0.3, old[0][5]) if old and len(old[0]) > 5 else 0.3)
        st["bells"] = st["bells"][-1:] + [[i, 0.0]]
        st["aim"] = int((st["aim"] + (3, 5, 6)[int(f.cube.rng.integers(3))]) % 8)
    if st["volley"] >= 0.8 and st["volley"] - beats < 0.8:
        st["bells"] = [[0, 0.0], [1, 0.0]] if not second else [[2, 0.0], [3, 0.0]]

    # --- the fairground, long after closing ---------------------------------------
    st["sway"] += beats / 8
    if calm and alive > 0.05:
        st["feather"] -= beats / 24
        if st["feather"] < -0.05:
            st["feather"], st["side"] = 1.0, (st["side"] + 1) % 4
        # Five bulbs hang on the wire and swing together, and one by one they go out
        place = (g.around + 0.035 * np.sin(2 * np.pi * st["sway"])) * 5 % 1.0
        n = ((g.around + 0.035 * np.sin(2 * np.pi * st["sway"])) * 5).astype(int) % 5
        glow = 0.35 + 0.35 * np.sin(2 * np.pi * (st["sway"] * 0.5 + np.arange(5) * 0.4))
        rgb += c["bulb"] * ((g.up > 0.93) * (np.abs(place - 0.5) < 0.09) * glow[n] * alive * k["bulbs"])[:, None]
        idx, along, lamp, paint = st["towers"][st["side"]]
        where = st["feather"] + 0.035 * np.sin(2 * np.pi * st["sway"] * 1.5)
        rgb[idx] += c["cream"] * (np.clip((0.05 - np.abs(along - where)) * 40, 0, 1) * alive)[:, None]
        wake = lamp * (along > where) * np.clip(1 - (along - where) / 0.45, 0, 1) ** 2
        rgb[idx] += paint * (wake * 0.4 * alive)[:, None]

    # --- the prize board: a lamp for every bell ------------------------------------
    if show and st["won"]:
        won = st["lamp"] < min(BOARD, st["won"])
        newest = st["lamp"] == min(BOARD, st["won"]) - 1
        rgb += c["bulb"] * ((won * 0.42 + newest * 0.6) * k["bulbs"])[:, None]

    # --- a gunsight that hunts for the next corner -----------------------------------
    if show and scene == 1 and not volley:
        goal = np.asarray(f.cube.corner_xyz[st["aim"]]) * 0.5
        st["sight"] += (goal - st["sight"]) * (1 - np.exp(-beats / 0.28))
        near = np.zeros(g.n, np.float32)
        for j in range(3):
            near = np.maximum(near, np.abs(xyz[:, j] - st["sight"][j]) < 0.12)
        rgb += c["teal"] * (near * 0.95)[:, None]
        gap = g.gaps[:, st["aim"]]
        band = np.floor(gap / 0.105)
        eye = (band < 5) * (band % 2 == 0)
        rgb += c["red"] * (eye * (0.45 + 0.55 * ear.thump))[:, None]

    # --- the giant's mallet: up slowly, down on the kick ------------------------------
    if show and scene == 2 and not volley:
        lift = np.clip(st["kick"] / 1.7, 0, 1)
        goal = 3.0 * lift * lift * (3 - 2 * lift)
        st["swing"] += (goal - st["swing"]) * (1 - np.exp(-beats / (0.05 if goal < st["swing"] else 0.12)))
        way = np.pi * (0.5 * (int(s.scene) // 4) + 0.5 * second)
        p = turned(xyz, yaw=way)
        ang = -0.80 + st["swing"]
        up, out = np.sin(ang), np.cos(ang)
        far = p[:, 1] * up + p[:, 2] * out
        off = p[:, 1] * out - p[:, 2] * up
        head = (np.abs(far - 1.5) < 0.48) & (np.abs(off) < 0.36)
        shaft = (far > 0.0) & (far <= 1.02) & (np.abs(off) < 0.07)
        rgb += c["red"] * (head * (0.75 + 0.25 * ear.thump))[:, None]
        rgb += c["cream"] * ((shaft * 0.8 + head * (np.abs(off) > 0.29) * 0.8))[:, None]

    # --- the bell: targets opening from the corner that was hit ---------------------
    for bell in st["bells"]:
        bell[1] += beats
        i, age = bell
        on, band = bullseye(g.gaps[:, FEET[i] ^ 2], age)
        fade = np.clip(1.9 - age, 0, 1) * k["target"] * (1.0 if volley else (1.0, 0.45, 0.0, 1.0)[scene])
        mine = c["teal"] if second and i % 2 else c["red"]
        rgb += (on * fade)[:, None] * np.where((band == 2)[:, None], c["cream"], mine)
        rgb[f.cube.corner[FEET[i] ^ 2]] += c["hot"] * (np.exp(-age / 0.22) * k["target"])
    st["bells"] = [b for b in st["bells"] if b[1] < 1.9]

    # --- the hammer on the pad -------------------------------------------------------
    for i, blow in enumerate(st["blows"]):
        if blow > 0.03:
            reach = g.gaps[:, FEET[i]] < 0.10 + 0.22 * (1 - blow)
            rgb += c["bulb"] * (reach * blow * (0.9 if storm else 0.7))[:, None]

    rgb *= (1 - 0.35 * h.shine * (not calm)) * s.light

    # --- the puck, on top of everything ---------------------------------------------
    if volley:
        towers = st["duel"] if second else st["towers"]
    else:
        towers = st["tipped"] if show and scene == 3 else st["duel"] if second else st["towers"]
    keep = []
    if scene in (1, 2) and not volley:             # one player at a time beside the big props
        st["pucks"] = st["pucks"][-1:]
    for p in st["pucks"]:
        i, age, high, base, held = p[:5]
        newest = p is st["pucks"][-1]
        quick = 0.8 if volley else 0.14 if base > 0 else 0.42
        if not (held and age >= quick and newest and h.on and age < 9):
            age += beats
            if age > quick + 0.05:
                held = False
        elif held:
            age = max(age, quick)
        if age < quick:
            y = base + (high - base) * (1 - (1 - age / quick) ** 2)
        else:                                          # and gravity has it back
            y = high - 0.6 * (age - quick) ** 2
        p[1], p[4] = age, held
        p[5:] = [y]
        if y < -0.05:
            continue
        keep.append(p)
        gone = np.clip(1.5 - 0.75 * max(0.0, age - quick), 0, 1)
        for idx, along, lamp, paint in ((towers[i], towers[i ^ 1]) if second and storm and not volley
                                        else (towers[i],)):
            under = lamp * (along < y)
            rgb[idx] *= (1 - 0.8 * gone * (along < y + 0.1))[:, None]
            rgb[idx] += paint * (under * gone * (0.75 if storm else 0.5) * s.hero_light)[:, None]
            rgb[idx] += c["hot"] * (np.clip((0.065 - np.abs(along - y)) * 40, 0, 1) * 1.3 * s.hero_light)[:, None]
    st["pucks"] = keep
    f.light("bell", c["red"], 0.2 + 0.8 * ear.crack)

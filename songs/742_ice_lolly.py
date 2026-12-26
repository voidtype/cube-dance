"""An ice lolly the size of the frame, in raspberry and lime with a line of cream, drawn in its mould ribs.
Every stab of the hook is a lick: a wide wet stripe goes up one side of the block, glossy pink at the front,
and takes the ice with it, so the lolly wears away as you listen and freezes over again behind. Sticky drips
run down the posts. In a breakdown it has melted to its bare wooden stick, one post in cream, and freezes back
rib by rib through the build. The drop bites a top corner clean off, with tooth marks in cream round the hole,
and every two bars takes the next one. Each drop is another lolly: a rocket in bands, a twister, a split.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "3426606_Lick_It_Extended", "artist": "", "bpm": 128.0, "seconds": 271}
SWATCHES = {"raspberry": "#ff0a48", "lime": "#6dff00", "cream": "#ffe6b8", "tongue": "#ff8fb0"}
KNOBS = {"ice": Knob(1.0, 0.2, 1.5), "drips": Knob(1.0, 0, 1.5)}
PADS = {"bite": Pad("fire", "cream")}
SIDES = 8          # four posts and four sides to lick
TOP = [7, 2, 6, 3]  # corners in the order they're bitten


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32).copy()
    bites = []
    for k in TOP:
        dx, dy, dz = (v - np.float32(p) for v, p in zip((x, y, z), cube.corner_xyz[k]))
        teeth = 0.09 * np.abs(np.sin(9 * (np.abs(dx) - np.abs(dz)) + 7 * dy))  # scallops, so it isn't a plain ball
        bites.append((np.sqrt(dx * dx + dy * dy + dz * dz) + teeth).astype(np.float32))
    around = g.around.astype(np.float32)
    side = np.stack([np.abs((around - i / SIDES + 0.5) % 1 - 0.5) < 0.5 / SIDES for i in range(SIDES)])
    corner = int(np.argmin(np.square(cube.corner_xyz - np.array([1.3, -1.3, -1.3])).sum(axis=1)))
    return {"hero": Hero("stab", 350, 1900), "score": Score(fade=False), "lane": g.lane.astype(np.float32),
            "up": g.up.astype(np.float32), "around": around, "x": x, "z": z, "side": side, "bites": bites, "post": g.post,
            "stick": np.isin(np.arange(cube.n), cube.route(corner, corner ^ 2)[0]), "grain": g.grain,
            "thaw": np.zeros(cube.n, np.float32), "licks": [], "n": 0, "bitten": [], "big": 999.0, "rest": 0.0,
            "low": 0.0, "full": 1e-3, "party": 0.0, "flavour": 0, "frozen": 1.0, "turn": 0.0, "run": 0.0, "next": 8.0}


def struck(f, st):
    """The first kick at this song's full weight after a bar or two without. Needs no deck, and lands on the kick."""
    ear, wave, beats = st["score"].ear, f.audio.wave, f.dt / st["score"].span
    st["big"] += beats
    now = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        now = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
    st["low"] = max(now, st["low"] * np.exp(-beats / 0.9))
    st["full"] = max(st["full"] * np.exp(-beats / 700), st["full"] + (st["low"] - st["full"]) * (1 - np.exp(-beats / 0.5)), 1e-3)
    hit = st["rest"] > 6 and st["big"] > 12 and now > 0.80 * st["full"] and (ear.kick or ear.beat or ear.thump > 0.5)
    st["rest"] = st["rest"] + beats if st["low"] < 0.66 * st["full"] else max(0.0, st["rest"] - 1.5 * beats)
    if hit:
        st["big"], st["rest"] = 0.0, 0.0
    return bool(hit)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, up, lane = st["hero"], st["up"], st["lane"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["licks"].clear(), st["bitten"].clear()
        st["thaw"][:] = 0
        st.update(big=999.0, rest=0.0, party=0.0, frozen=1.0)
    alive = float(min(1.0, 3 * f.energy))
    big = struck(f, st)
    calm = st["rest"] > 1.5
    st["party"] = 1.0 if big else st["party"] + ((s.drive if st["big"] < 128 else 0.0) - st["party"]) * (1 - np.exp(-beats / 3))
    party = float(st["party"])
    red, lime, cream, pink = (np.zeros(f.cube.n, np.float32) for _ in range(4))

    # Bites: one on the drop, then the next corner every two bars, and after four a new lolly
    if big or f.pad["bite"].pressed:
        st["flavour"] += big
        st["bitten"] = [[0.0, 0]]
        st["thaw"][:] = 0
        st["next"], st["frozen"] = 8.0, 1.0
    elif st["bitten"]:
        st["next"] -= beats
        if st["next"] < 0 and (ear.beat or st["next"] < -1):
            st["next"] = 8.0 + min(0.0, st["next"])
            if party < 0.4:
                st["bitten"] = []
            elif len(st["bitten"]) < 4:
                st["bitten"].append([0.0, len(st["bitten"])])
            else:
                st["bitten"] = [[0.0, 0]]
                st["flavour"] += 1
    # Melted in a breakdown, and frozen again over about twelve bars
    goal = np.clip((st["rest"] - 10) / 40, 0.0, 0.92) if calm else 1.0
    st["frozen"] += (goal - st["frozen"]) * (1 - np.exp(-beats / (1.5 if goal < st["frozen"] else 0.6)))

    # The ice: ribs of the mould, in one of three flavours
    st["turn"] += beats * (0.02 + 0.10 * party)
    kind = st["flavour"] % 3
    if kind == 0:  # a rocket: bands, that hop up a little on the kick
        level = up + 0.05 * ear.thump * s.drive
        cut = (level > 0.55), (level < 0.47)
        line = (level >= 0.47) & (level <= 0.55)
    elif kind == 1:  # a twister, turning
        wind = (st["around"] + 0.75 * up - np.float32(st["turn"])) * 2 % 1.0
        cut = (wind < 0.44), ((wind > 0.50) & (wind < 0.94))
        line = ~(cut[0] | cut[1])
    else:  # a split, half and half
        lean = st["x"] * np.float32(np.cos(st["turn"] * 3)) + st["z"] * np.float32(np.sin(st["turn"] * 3))
        cut = (lean > 0.12), (lean < -0.12)
        line = np.abs(lean) <= 0.12
    ribs = lane < 0.42 + 0.45 * party
    st["thaw"] = np.maximum(st["thaw"] - np.float32(beats), 0)
    ice = ribs & (st["thaw"] <= 0) & (up < 1.02 * st["frozen"] + 0.10 * (lane - 0.4))
    for one in st["bitten"]:
        one[0] += beats
        d = st["bites"][one[1]] - np.float32(1.12 * min(1.0, 0.75 + one[0] * 1.5))
        ice &= d > 0
        edge = np.abs(d) < 0.12
        snap = float(np.exp(-one[0] / 0.5))
        cream += edge * float(alive * (0.55 + 0.9 * snap))
        if one[0] < 1.2:  # the bitten piece flies off as crumbs
            red += ((d < 0) & (st["grain"] > 0.55 + 0.4 * one[0])) * float(1.1 * alive * (1 - one[0] / 1.2))
    glow = alive * k["ice"] * (0.24 + 0.14 * s.drive + 0.35 * party + 0.30 * ear.thump * max(party, 0.5 * s.drive))
    if calm:
        glow *= 0.6
    red += (ice & cut[0]) * float(glow)
    lime += (ice & cut[1]) * float(glow * 0.8)
    cream += (ice & line) * float(glow * 0.9)

    # The stick: always there where the ice is gone
    bare = 1 - st["frozen"] if calm else 0.0
    if bare > 0.03 or len(st["bitten"]) >= 3:
        cream += (st["stick"] & ~ice & (up < 0.86)) * float(alive * max(0.75 * bare, 0.5 * (len(st["bitten"]) >= 3)))

    # Drips down the posts: they hang, then run
    st["run"] += beats * (0.10 + 0.12 * ear.rumble)
    phase = (up + np.float32(st["run"]) + 7.3 * lane) % 1.0
    wet = st["post"] & (lane > 0.72)
    drop = wet & (phase < 0.035)
    trail = wet * np.clip(1 - phase / 0.32, 0, 1) * 0.55
    sour = lane > 0.86
    power = float(alive * k["drips"] * (0.9 - 0.4 * party))
    red += (trail * ~sour) * power
    lime += (trail * sour) * (0.8 * power)
    cream += drop * (0.9 * power)

    # The hook: every stab a lick up one side
    if h.note:
        st["n"] += 1
        st["licks"] = st["licks"][-3:] + [[0.0, (st["n"] * 3) % SIDES]]
    for one in st["licks"]:
        front = np.float32(one[0] / 0.75 * 1.25)
        one[0] += beats
        if one[0] > 1.6:
            continue
        here = st["side"][one[1]]
        gone = front - up
        st["thaw"][here & (gone > 0) & (gone < 0.4)] = 2.5
        fade = float(alive * np.exp(-max(0.0, one[0] - 0.8) / 0.25))
        tip = here & (gone > 0) & (gone < 0.20)
        wetness = here & (gone >= 0.20) & (gone < 0.62)
        for sheet in (red, lime):
            sheet *= ~(tip | wetness)
        cream += tip * (0.75 * fade)
        pink += (tip * 0.9 + wetness * 0.55) * fade
    rgb += np.stack((red, lime, cream, pink), 1).astype(np.float32) @ np.stack([c[v] for v in ("raspberry", "lime", "cream", "tongue")])
    f.light("bite", c["cream"], 0.3 + 0.7 * st["frozen"])

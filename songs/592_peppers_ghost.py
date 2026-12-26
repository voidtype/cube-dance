"""Pepper's ghost, the old theatre trick. A sheet of invisible glass stands diagonally through the
cube from post to post. A figure made of falling droplets steps out on the lead: a dim swimmer on one
side of the glass, and its bright jade reflection in the exact mirrored place on the other. Bass bends
the glass so its two posts break into wriggling ripples. At the drop the glass shatters into shards,
beads run along the top rails, down the diagonal, and spread as a deep turquoise pool with a ring for
each kick. The glass then grows back, turned to the other diagonal. For the second drop there are two
sheets, four ghosts, and the water runs upwards out of the pool."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Aqueous", "artist": "Reso", "bpm": 100, "seconds": 238}
SWATCHES = {"jade": "#00e07a", "deep": "#0068b8", "glass": "#b4ffe6", "swimmer": "#0a4a7a", "teal": "#00b4b0"}
BEADS, BINS, TURN = 26, 360, 2 * np.pi
# Where the figure stands: along the side from one glass post (0) past the far post (1) to the other (2),
# and how high. None is the height of the note.
STATIONS = ((1.0, None), (0.55, 1.25), (1.0, None), (1.45, -1.25), (1.0, None), (1.5, 1.25), (1.0, None), (0.5, -1.25))


def setup(cube):
    x, y, z = np.clip(cube.xyz / 1.3, -1.04, 1.04).astype(np.float32).T
    ways = []
    for turn in (1, -1):                       # the sheet through x = z, then the one through x = -z
        a, b = x, z * turn                     # in these terms the glass is always a = b
        side = a > b
        end = a + b > 0                        # which of its two posts is nearer
        gap = np.where(end, 2 - a - b, 2 + a + b) / 2      # 0 on that post, 1 on the far ones
        down = (1 - y) / 2
        flow = np.where(y > 0, down - gap, down + gap)     # -1 top rail, 0 to 1 down the post, 2 across the floor
        ways.append({
            "off": (a - b) * 1.3 / np.sqrt(2), "side": side, "gap": gap,
            "branch": end * 2 + side, "bin": np.clip((flow + 1) / 3 * BINS, 0, BINS - 1).astype(int),
            "wet": gap < 0.94, "stem": gap < 0.07, "end": end,
            "u": np.where(end, 2 - gap, gap),
        })
    cells = np.floor((np.stack((x, y, z), 1) + 1.1) * 6).astype(int)
    chunk = cube.rng.random((16, 16, 16))[tuple(np.clip(cells, 0, 15).T)]
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "y": y, "x": x, "z": z,
            "ways": ways, "chunk": chunk.astype(np.float32), "floor": y < -0.86, "shard": chunk * 7 % 1 < 0.6,
            "q": np.full(BEADS, 9.0), "v": np.ones(BEADS), "br": np.zeros(BEADS, int), "next": 0,
            "mode": 0, "turning": 9.0, "scene": 0, "grown": 1.0, "pool": 0.0, "rings": [], "wave": 0.0, "bend": 0.0,
            "spot": 0, "u": 1.0, "h": 0.0, "glow": 0.0, "flowing": 0.0, "axis": np.linspace(-1, 2, BINS, dtype=np.float32)}


def spill(s, rng, count, spread):
    """Let go of some beads from the top (or the pool, when they rise)."""
    for _ in range(count):
        i = s["next"] = (s["next"] + 1) % BEADS
        s["q"][i] = -rng.random() * spread
        s["v"][i], s["br"][i] = 0.55 + 0.5 * rng.random(), rng.integers(4)


def lit(rgb, tone, power):
    """Add a colour only where there's light, which is quick as most of the cube is dark."""
    on = np.flatnonzero(power > 0.004)
    rgb[on] += np.outer(power[on], tone).astype(np.float32)


def render(f, rgb):
    st, h, c, y = f.state, f.state["hero"], f.colour, f.state["y"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["q"][:] = 9.0
        st["rings"].clear()
        st.update(grown=1.0, pool=0.0, turning=9.0, glow=0.0)
    double = s.drops >= 2 and s.since < 200
    if s.drop:
        st["grown"], st["pool"], st["scene"] = 0.0, 0.05, s.scene
        spill(st, rng, 18, 0.95)
    # Each new scene turns the glass onto the other diagonal
    if s.scene != st["scene"] and s.since > 8:
        st["scene"], st["mode"], st["turning"] = s.scene, 1 - st["mode"], 0.0
    st["turning"] += beats / 3
    turning = st["turning"]
    way = st["ways"][st["mode"]]
    if s.since > 14:
        st["grown"] = min(1.0, st["grown"] + beats / 12)
    st["wave"] += beats * (0.5 + 1.2 * ear.rumble)
    st["bend"] += (ear.rumble * (0.3 + 0.7 * s.drive) - st["bend"]) * (1 - np.exp(-f.dt / 0.12))

    # --- the pool, and a ring in it for each kick -------------------------------------
    st["pool"] += ((0.12 + 0.42 * s.storm) * min(1, s.drops) - st["pool"]) * (1 - np.exp(-beats / 7))
    if ear.kick:
        st["rings"] = st["rings"][-3:] + [0.0]
        if s.storm > 0.4:
            spill(st, rng, 3, 0.8)
    elif ear.snap and s.storm > 0.4:
        spill(st, rng, 2, 0.4)
    st["rings"] = [r + beats * 0.65 for r in st["rings"] if r < 1]
    wet = st["floor"] * (way["gap"] < st["pool"] + 0.03 * np.sin(5 * st["wave"] + 3 * way["branch"]))
    lit(rgb, c["deep"], wet * (0.45 + 0.45 * ear.thump) * alive)
    for r in st["rings"]:
        ring = st["floor"] * (np.abs(way["gap"] - r) < 0.035)
        lit(rgb, c["teal"], ring * (1 - r) * 1.0 * alive * (0.35 + 0.65 * s.storm))

    # --- the glass -----------------------------------------------------------------------
    if turning < 1:                             # a sheet swinging round, cutting whatever it meets
        t = turning * turning * (3 - 2 * turning)
        ang = np.pi / 4 + (t + (0 if st["mode"] else 1)) * np.pi / 2
        off = (st["x"] * np.sin(ang) - st["z"] * np.cos(ang)) * 1.3
        lit(rgb, c["glass"], (np.abs(off) < 0.07) * 0.8 * alive)
    else:
        ripple = 0.42 * st["bend"] * np.sin(7 * y - 4 * st["wave"]) * np.sin(2.5 * y + st["wave"])
        for w in st["ways"] if double else (way,):
            line = np.abs(w["off"] - ripple) < 0.055 + 0.05 * (1 - st["bend"])
            line = line * (st["chunk"] < st["grown"] ** 1.5)
            lit(rgb, c["glass"], line * (0.13 + 0.55 * st["bend"]) * alive)

    # --- the beads --------------------------------------------------------------------------
    st["q"] += beats * st["v"] * (0.42 + 0.5 * np.clip(st["q"], 0, 1)) * (0.5 + 0.7 * s.storm)
    if (st["q"] < 2).any():
        behind = st["q"].astype(np.float32)[:, None] - st["axis"][None]
        tail = 0.14 + 0.16 * np.clip(st["q"], 0, 1)[:, None]
        body = np.where(behind >= 0, np.clip(1 - behind / tail, 0, 1) ** 1.6, 0)
        body *= np.clip((1.75 - st["q"]) * 3, 0, 1)[:, None]
        tint, head = np.zeros((4, BINS), np.float32), np.zeros((4, BINS), np.float32)
        tip = (np.abs(behind - 0.02) < 0.028) * body
        for k in range(4):
            mine = st["br"] == k
            if mine.any():
                tint[k], head[k] = body[mine].max(axis=0), tip[mine].max(axis=0)
        if double:                              # time runs back: the water climbs out of the pool
            tint, head = tint[:, ::-1], head[:, ::-1]
        for w in st["ways"] if double else (way,):
            for part, tone, gain in ((tint, c["teal"], 1.0), (head, c["glass"], 0.9)):
                v = part[w["branch"], w["bin"]]
                v = np.where(w["stem"], np.maximum(v, part[w["branch"] ^ 1, w["bin"]]), v) * w["wet"]
                lit(rgb, tone, v * gain * alive)

    # --- the glass breaking -----------------------------------------------------------------
    if s.since < 3:
        t = s.since / 3
        near = np.abs(way["off"])
        fly = 1.9 * (1 - (1 - t) ** 2) * (0.45 + 0.75 * st["chunk"])
        shard = (np.abs(near - fly) < 0.13) * st["shard"]
        lit(rgb, c["glass"], shard * (1 - t) ** 0.7 * 1.3)

    rgb *= (1 - 0.55 * h.shine) * s.light

    # --- the figure and its ghost, last ---------------------------------------------------------
    if h.note:
        st["spot"] = (st["spot"] + 1) % len(STATIONS)
        u, tall = STATIONS[st["spot"]]
        st["u"], st["h"] = u, (h.pitch * 1.5 - 0.75) if tall is None else tall / 1.3
        st["glow"] = 1.0
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.8), 0.85 * h.level * h.on)
    st["flowing"] += beats * 1.1
    if st["glow"] > 0.02 and turning > 0.9:
        size = (0.8 + 0.5 * h.level) * f.size
        for w in st["ways"] if double else (way,):
            shape = np.square((w["u"] - st["u"]) / 0.40) + np.square((y - st["h"]) / 0.62)
            drops = np.sin(9 * y + 6 * w["u"] + TURN * st["flowing"]) > -0.35     # a body of droplets, with gaps
            body = (shape < size) * drops
            core = (shape < 0.35 * size) * drops
            ghost = w["side"] if st["mode"] ^ (st["scene"] // 2 % 2) else ~w["side"]
            power = st["glow"] * alive * s.hero_light
            lit(rgb, c["jade"], body * ghost * 1.25 * power)
            lit(rgb, c["glass"], core * ghost * 0.6 * st["glow"] * power)
            # The one who casts it is only there once the song has opened up
            lit(rgb, c["swimmer"], body * ~ghost * 0.8 * power * min(1, s.drops))

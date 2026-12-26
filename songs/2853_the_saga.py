"""A saga cut into a standing stone. While the song waits, a chisel spark hammers a groove round the front of a grey
granite block, a thumb's length a hit, fresh cut pale as salt and rubbed with red ochre behind. When the weight lands
the carving tears loose: two long beasts made of angular letters chase each other round the frame, lurching forward on
every kick, their letters opening with the growl of the bass, and each snare splits chips off the stone.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Saga", "artist": "Shades", "bpm": 172.0, "seconds": 195}
SWATCHES = {"granite": "#8d98a6", "salt": "#f4f7ff", "ochre": "#d8230a", "rust": "#ff5a1e"}
LOOP = (1, 3, 7, 5, 4, 6, 2, 0)  # up the front left, over, down the right, and home round the back
CELLS = 7  # letters on one edge


def setup(cube):
    g = Place(cube)
    where = np.full(cube.n, -1.0)
    for i, a in enumerate(LOOP):
        idx, along = cube.route(a, LOOP[(i + 1) % 8])
        new = where[idx] < 0
        where[idx[new]] = i + along[new]
    lane = g.run * 7 % 5  # which stroke of a letter this strip draws
    diagonal = np.zeros(cube.n, bool)
    diagonal[np.flatnonzero(cube.diagonals)] = True
    rest = where < 0  # the four edges the beasts never use: bare stone
    sill = rest & (g.z > 0.6) & (g.y < 0)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "where": np.maximum(where, 0), "path": where >= 0,
            "lane": lane, "letters": cube.rng.random((64, 5)).astype(np.float32), "rest": rest, "sill": sill,
            "strokes": diagonal & (g.z > 0.6), "speck": np.clip((g.grain - 0.90) * 10, 0, 1),
            "slot": ((g.x + 1) * 5.5).astype(int) % 64, "deep": ((g.z + 1) * 5.5).astype(int) % 64,
            "head": 1.5, "goal": 1.5, "cut": 0.6, "loose": 0.0, "chip": 9.0, "chips_at": np.zeros(3),
            "xyz": cube.xyz.astype(np.float32), "way": 1.0, "scene": 0, "row": 0, "jolt": 0.0, "corner": cube.corner_xyz}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(cut=0.6, chip=9.0)
    gone = f.track.progress if f.track and f.track.progress is not None else 0.5
    begun = s.drops > 0 or s.opened > 28 or gone > 0.06
    free = s.drive > 0.5 and begun or s.since < 8
    was = st["loose"]
    st["loose"] += (float(free) - was) * (1 - np.exp(-beats / (0.25 if free else 2.0)))
    loose = st["loose"]
    if was > 0.3 >= loose:
        st["cut"] = 0.6  # a clean stone to start on again
    where, path = st["where"], st["path"]

    # --- the stone: a few cold flecks, and a sill of letters that the bass reads along ---
    rgb += c["granite"] * (st["speck"] * (0.22 + 0.45 * ear.crack * loose) * alive)[:, None]
    if ear.beat:
        st["row"] = (st["row"] + 1) % 64
    st["jolt"] = 1.0 if ear.kick else st["jolt"] * np.exp(-beats / 0.45)
    sill = np.where(st["sill"], st["slot"], st["deep"])
    rune = st["letters"][(sill + st["row"]) % 64, st["lane"]] < 0.30 + 0.45 * h.level
    bare = st["rest"] * rune * np.where(st["sill"], 1.0, 0.2)
    rgb += c["granite"] * (bare * (0.16 + 0.70 * h.level * loose) * alive)[:, None]
    rgb += c["ochre"] * (st["sill"] * st["jolt"] * loose * 0.9 * alive)[:, None]

    # --- the chisel, when there's room to hear it ---
    if loose < 0.95:
        hit = ear.kick or ear.snap or h.note
        if hit:
            st["cut"] = min(6.0, st["cut"] + 0.09)
        cut = st["cut"]
        behind = cut - where
        carved = path * np.clip(behind * 40, 0, 1)
        old = np.clip(behind * 0.9, 0, 1)[:, None]
        cell = (where * CELLS).astype(int) % 64
        letter = np.where(st["letters"][cell, st["lane"]] < 0.62, 1.0, 0.0)
        fresh = c["salt"] * 0.55 * (1 - old) + c["ochre"] * 0.50 * old
        quiet = (1 - loose) * alive * s.light * (0.55 if not begun else 1.0)
        rgb += fresh * (carved * np.maximum(letter, np.clip(1 - behind * 4, 0, 1)) * quiet * (0.7 + 0.3 * ear.voice))[:, None]
        blow = max(ear.thump, ear.crack)
        spark = path * np.clip(1.6 - np.abs(behind) / (0.05 + 0.07 * blow), 0, 1)
        rgb += c["salt"] * (spark * (0.35 + 0.65 * blow) * (1 - loose) * alive * s.hero_light)[:, None]

    # --- the beasts ---
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        st["way"] = -st["way"]
        st["chip"] = 0.0
    if ear.kick:
        st["goal"] += 0.55 * st["way"]
    st["goal"] += 0.16 * beats * st["way"]
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 0.30))
    if abs(st["head"]) > 800:
        turn = 8 * np.floor(st["head"] / 8)
        st["head"] -= turn
        st["goal"] -= turn
    if loose > 0.02:
        behind = (st["way"] * (st["head"] - where)) % 4.0  # two of them, half a loop apart
        long = 1.9 + 0.6 * h.level
        body = path * np.clip((long - behind) * 12, 0, 1)
        cell = (behind * CELLS).astype(int)
        shown = st["letters"][cell % 64, st["lane"]] < 0.32 + 0.34 * h.level + 0.12 * st["jolt"]
        back = np.clip((behind - 0.2) / (1.5 - 0.7 * gone), 0, 1)[:, None]  # more ochre is rubbed in as it's told
        hide = c["rust"] * (1 - back) + c["ochre"] * back
        power = (0.42 + 0.50 * h.level + 0.25 * st["jolt"]) * loose * alive * s.light
        rgb += hide * (body * shown * power)[:, None]
        # The head: a hard white block with a dark eye behind the snout, jaw open on the snare
        size = 0.26 + 0.20 * ear.crack
        snout = path * (behind < size)
        eye = (behind > 0.10) & (behind < 0.16)
        rgb *= (1 - 0.9 * loose * snout)[:, None]
        rgb += c["salt"] * (snout * ~eye * (0.75 + 0.35 * ear.crack) * loose * alive * s.hero_light)[:, None]

    # --- the snare: chips off the stone, from one front corner after another ---
    st["chip"] += beats
    if ear.snap and loose > 0.4 and st["chip"] > 0.8:
        st["chip"] = 0.0
        st["chips_at"] = st["corner"][(1, 7, 5, 3)[ear.beats % 4]]
    if st["chip"] < 1.6:
        off = st["xyz"] - st["chips_at"].astype(np.float32)
        far = np.sqrt(np.einsum("ij,ij->i", off, off))
        t = st["chip"]
        ring = np.clip(1.4 - np.abs(far - 2.6 * t) / 0.38, 0, 1) * (g.grain > 0.45)
        rgb += c["salt"] * (ring * np.exp(-t / 0.7) * loose * alive)[:, None]
        rgb += c["salt"] * (st["strokes"] * np.exp(-t / 0.22) * 0.8 * loose * alive)[:, None]

    # --- the one blow that frees it: a white cut both ways round from the sill ---
    if s.since < 2.5:
        round_ = np.minimum(where, 8 - where)
        cutting = path * np.clip(1.3 - np.abs(round_ - 4.5 * s.since) / 0.5, 0, 1)
        rgb += c["salt"] * (cutting * alive)[:, None]

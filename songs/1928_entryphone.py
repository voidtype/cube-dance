"""The entryphone of a block of flats. The posts are brass strips of little round buttons, pressed one at a
time on the beat; each glows cream, a window lights somewhere along the rails, and goes out again. Nobody
home. Before the drop only a mouth-sized gap is left murmuring. At the drop somebody leans a forearm on the
lot: every button blazes amber, and lipstick-pink lips part on all four sides with the buttons for teeth,
all saying hello at once. Later the sides answer each other, then the mouths turn on their side."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hello - Original Mix", "artist": "Lazy Rich/Porter Robinson/Sue Cho", "bpm": 128, "seconds": 431}
SWATCHES = {"cream": "#ffe2a8", "amber": "#ff8a00", "lips": "#ff0a58", "brass": "#b06a18"}
KNOBS = {"lips": Knob(1.0, 0.6, 1.6), "gape": Knob(1.0, 0.5, 1.3)}
PADS = {"lean": Pad("hold", "amber")}
FLOORS, FLATS = 8, 6


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    post = (np.abs(x) > 0.74) & (np.abs(z) > 0.74)
    high = np.clip((y + 1) / 2, 0, 0.9999) * FLOORS
    button = post & (np.abs(high % 1 - 0.5) < 0.35)
    rail = ~post
    u = np.where(np.abs(z) > 0.74, x, z)  # along the rail
    along = np.clip((u / 0.76 + 1) / 2, 0, 0.9999) * FLATS
    window = rail & (np.abs(along % 1 - 0.5) < 0.40)
    side = np.where(z > 0.74, 0, np.where(z < -0.74, 1, np.where(x > 0, 2, 3)))
    which = side * 2 * FLATS + (y > 0) * FLATS + along.astype(int)
    return {"hero": Hero("stab", 200, 1600), "bass": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z,
            "button": button.astype(np.float32), "floor": high.astype(int),
            # which of the four strips: 0 and 1 are the front ones
            "strip": (z < 0) * 2 + (x > 0) * 1, "window": window.astype(np.float32), "which": which,
            "ahead": np.abs(z) > 0.74, "near": (0.5 + 0.5 * cube.xyz01[:, 2]).astype(np.float32),
            "u": u, "press": np.zeros((4, FLOORS), np.float32), "home": np.zeros(8 * FLATS, np.float32),
            "count": 0, "open": np.zeros(2, np.float32), "hot": 0.0, "roll": 0.0}


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass = st["bass"].hear(f.audio, ear, f.dt, s.span)
    rng = f.cube.rng
    if f.discontinuity:
        st["press"][:] = 0
        st["home"][:] = 0
        st["hot"] = 0.0
    alive = float(min(1.0, 4 * f.energy))
    leaning = f.pad["lean"].held
    song = f.track.phrase if f.track else None
    chorus = song.kind == "chorus" if song else s.drive > 0.7 and s.drops > 0
    goal = 1.0 if leaning or s.since < 16 or chorus and s.drive > 0.4 else 0.0
    st["hot"] += (goal - st["hot"]) * (1 - np.exp(-beats / (0.06 if goal else 0.8)))
    hot = float(st["hot"])
    busy = float(s.drive)
    st["roll"] += beats

    # --- pressing buttons ------------------------------------------------------------
    st["press"] *= np.exp(-beats / (0.9 if busy > 0.5 else 1.6))
    st["home"] *= np.exp(-beats / (0.8 if busy > 0.5 else 1.8))
    if ear.beat or busy < 0.5 and h.note:
        st["count"] += 1
        k = st["count"] * 3 % FLOORS
        for strip, at in enumerate((k, FLOORS - 1 - k, FLOORS - 1 - k, k)):
            if busy > 0.5 or strip == st["count"] % 2:
                st["press"][strip, at] = 1.0
        flats = rng.integers(0, 2 * FLATS, 3 if busy > 0.5 else 2)  # a window on the front, always
        st["home"][flats] = 1.0
        st["home"][2 * FLATS + rng.integers(0, 6 * FLATS, 6 if busy > 0.5 else 2)] = 0.8
    elif ear.snap and busy > 0.5:
        st["home"][st["count"] % 2 * FLATS:][:FLATS] = 0.8  # a whole floor on the clap
    pressed = st["press"][st["strip"], st["floor"]]
    lit = 1 - hot
    cream = st["button"] * pressed * float(alive * lit) + st["window"] * st["home"][st["which"]] * float(0.62 * alive * lit)
    brass = st["button"] * float((0.30 + 0.12 * ear.thump) * alive * lit)
    amber = np.zeros(f.cube.n, np.float32)
    lips = np.zeros(f.cube.n, np.float32)

    # --- hello, hello, hello -----------------------------------------------------------
    said = max(bass.level if busy > 0.5 else 0.0, h.level)
    scene = max(0, int(s.scene)) % 3 if hot > 0.5 else 0
    word = float(np.clip(0.75 * said + 0.45 * ear.thump, 0, 1))
    answer = 1 - 0.8 * word if scene == 1 else word  # the sides reply while the front draws breath
    if scene == 1 and int(st["roll"] // 2) % 2:
        word, answer = answer, word
    aim = np.array([word, answer], np.float32) * float(f.knob["gape"])
    st["open"] += (aim - st["open"]) * (1 - np.exp(-f.dt / 0.045))
    if hot > 0.02:
        across = scene == 2
        up = np.abs(st["u"] if across else st["y"])
        gape = np.where(st["ahead"], st["open"][0], st["open"][1])
        gape = 0.10 + 0.82 * np.clip(gape, 0, 1)
        thick = float(0.15 * f.knob["lips"])
        lips = np.clip((thick - np.abs(up - gape)) * 16, 0, 1) * st["near"] * hot
        # the forearm: every button at once, rolling a little from elbow to wrist
        wave = 0.72 + 0.28 * np.cos(2 * np.pi * (st["floor"] / FLOORS - st["roll"] / 2))
        teeth = np.clip((gape - up) * 12, 0, 1)
        amber = st["button"] * (0.12 + 0.88 * teeth) * wave * float(hot * (0.70 + 0.30 * ear.thump)) * (1 - np.minimum(lips, 1))
        amber += st["window"] * st["home"][st["which"]] * float(0.7 * hot) * (1 - lips)
    elif s.drive < 0.5:  # a voice in the grille: a small mouth low on the front
        shape = 0.10 + 0.42 * float(st["open"][0])
        lips = np.clip((0.10 - np.abs(np.abs(st["x"]) - shape)) * 16, 0, 1) * (st["z"] > 0.74) * float(0.75 * alive * h.level)
    ink = np.stack((cream, brass, amber, lips), 1).astype(np.float32)
    rgb += ink @ np.stack([f.colour[k] for k in ("cream", "brass", "amber", "lips")])
    rgb *= float(s.light)
    f.light("lean", f.colour["amber"], 0.3 + 0.7 * hot)

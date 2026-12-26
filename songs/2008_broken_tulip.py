"""A field of polite tulips: along the floor of the frame stand identical red cups on short green stems,
nodding in step. One tall one climbs the front post, and it isn't like the rest. Each time the voice
sounds its cup shows cream with ragged purple flames, then it remembers itself and hides behind red again.
In a breakdown the field shuts to dark buds and only that one stays awake. At the drop it opens wide
across the top of the frame, and the feathering runs out from its foot through the field, breaking every red
cup into colours of its own, no two alike. Later all four posts flower, one a beat, and then the petals fall.
After Culprate's "Be You", and the striped tulips people once paid fortunes for because they were odd."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Culprate - Be You", "artist": "", "bpm": 125, "seconds": 345}
SWATCHES = {"red": "#e00a1a", "stem": "#1f9a2a", "cream": "#fff0c4", "flame": "#7d12c8"}
KNOBS = {"field": Knob(1.0, 0, 1.5), "feather": Knob(1.0, 0.3, 1.6)}
PADS = {"show": Pad("hold", "cream"), "break": Pad("fire", "flame")}
MID, GAP = 1.16, 0.37
POSTS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32) * MID   # the odd one's post first
PAIRS = np.array([["#fff0c4", "#7d12c8"], ["#ffd21a", "#d01020"], ["#ffffff", "#ff2f86"], ["#ff8a1a", "#7a0a50"],
                  ["#ffc6dc", "#c0104a"], ["#fff6a0", "#1f9a2a"], ["#d8c0ff", "#3a10b0"]])
LIGHT, DARK = (np.array([[int(p[k][i:i + 2], 16) / 255 for i in (1, 3, 5)] for p in PAIRS], np.float32) for k in (0, 1))


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    rng = cube.rng
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    # the field, on the floor
    low = np.flatnonzero((y < -0.95) & (np.minimum(np.abs(x), np.abs(z)) < 0.95))
    on_x = np.abs(x[low]) < np.abs(z[low])
    along = np.where(on_x, x[low], z[low])
    rail = np.where(on_x, np.where(z[low] > 0, 0, 1), np.where(x[low] > 0, 2, 3))
    # the four tall ones: how far each light of a flower is from its heart, along the frame
    tall = []
    for a, b in POSTS:
        away = np.abs(x - a) + np.abs(z - b)
        post = (np.abs(x - a) < 0.215) & (np.abs(z - b) < 0.215)
        beside = (np.abs(x - a) < 0.215) | (np.abs(z - b) < 0.215)
        head = np.flatnonzero((y > 0.95) & beside | post & (y > 0.2))
        m = np.where(y[head] > 0.95, np.maximum(np.maximum(np.abs(x[head] - a), np.abs(z[head] - b)) - 0.17, 0),
                     (1.0 - y[head]) * 2.2)
        u, v = (x - a) * np.sign(a), (z - b) * np.sign(b)
        side = (u > 0) & (v > 0)                                  # only the outer strips, a thin stem
        tall.append((head, m, np.flatnonzero(post & side), np.flatnonzero(post), away[low]))
    n = 64
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "at": Place(cube), "y": y,
            "low": low, "along": along, "rail": rail, "cup": y[low] > -1.15, "tall": tall,
            "ragged": rng.random((len(cube.runs), 1))[run][:, 0].astype(np.float32),
            "kind": rng.integers(0, len(PAIRS), n), "rand": rng.random(n).astype(np.float32),
            "show": 0.0, "open": 0.0, "broken": 0.0, "spread": 9.0, "nod": 0.0, "side": 1, "step": 0.0,
            "shy": 9.0, "quiver": 0.0, "bud": 0.0, "bloom": np.zeros(4), "falls": []}


def feathered(m, ragged, much, light, dark, sway=0.0):
    """Cream petals with torn flames licking outward from the heart."""
    tear = 0.30 + 1.15 * ragged + 0.28 * np.sin(17 * m + 40 * ragged + sway)
    lick = (m < tear * much) & (np.abs((m * 2.6 + 3.7 * ragged) % 1.0 - 0.5) < 0.33)
    return np.where(lick[:, None], dark, light)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, f.dt / s.span, st["y"]
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["falls"].clear()
        st.update(show=0.0, open=0.0, broken=0.0, spread=9.0)

    wide = s.since < 24 or s.drops > 0 and s.storm > 0.42
    if s.drop or f.pad["break"].pressed:
        st["spread"], st["broken"], st["step"] = 0.0, 1.0, 0.0
        st["bloom"][:] = 0
    st["spread"] += beats
    st["step"] += beats
    if not wide and s.drops:
        st["broken"] += (0.45 - st["broken"]) * (1 - np.exp(-beats / 6))   # the secret is half out by now
    bud = 0.0 if wide else float(np.clip(1 - s.drive * 1.6, 0, 1))
    st["bud"] += (bud - st["bud"]) * (1 - np.exp(-beats / (3.0 if bud > st["bud"] else 0.6)))
    # It shows itself on the voice, and hides quickly
    st["shy"] += beats
    st["quiver"] = 1.0 if h.note else st["quiver"] * np.exp(-beats / 0.4)
    if h.note and st["shy"] > 3.5 or h.on and st["shy"] > 5.5:   # a long line tempts it out too
        st["shy"] = 0.0
    shown = 1.0 if wide or st["shy"] < 1.8 or f.pad["show"].held else 0.0
    st["show"] += (shown - st["show"]) * (1 - np.exp(-beats / (0.08 if shown > st["show"] else 0.22)))
    goal = 1.0 if wide else 0.10 + 0.24 * st["show"] + 0.05 * st["quiver"]
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / (0.45 if wide else 0.8)))
    if ear.beat and s.drive > 0.3 or s.drop:
        st["side"] = -st["side"]
    lean = st["side"] * (0.075 if s.drive > 0.3 else 0.02)
    st["nod"] += (lean - st["nod"]) * (1 - np.exp(-beats / 0.10))
    scene = (s.scene + 2 * (s.drops > 1)) % 3 if wide else 0

    # --- the field -------------------------------------------------------------
    low, cup, along = st["low"], st["cup"], st["along"]
    away = st["tall"][0][4]
    broke = np.clip((st["spread"] * 1.25 - away) * 6, 0, 1)            # it runs out from the odd one's foot
    slot = np.floor(along / GAP + 0.5).astype(int)
    which = (st["rail"] * 7 + slot + 3) % 64
    turncoat = (st["rand"][which] < st["broken"]) * broke
    # polite cups nod together. Broken ones each keep their own time.
    own = 0.10 * np.sin(TAU * (st["step"] * 0.5 * way + st["rand"][which])) * turncoat
    off = np.abs(along - slot * GAP - st["nod"] * (1 - turncoat) - own)
    size = (0.105 + 0.045 * turncoat) * (1 - 0.55 * st["bud"])
    head = cup * (off < size)
    stalk = ~cup * (np.abs(along - slot * GAP) < 0.04)
    streak = np.abs((off * 11 + st["rand"][which] * 5 + st["ragged"][low] * 2) % 1.0 - 0.5) < 0.24
    fancy = np.where(streak[:, None], DARK[st["kind"][which]], LIGHT[st["kind"][which]])
    tone = c["red"] * (1 - turncoat)[:, None] + fancy * turncoat[:, None]
    power = (0.55 + 0.30 * turncoat + 0.35 * ear.thump * s.drive) * (1 - 0.72 * st["bud"])
    power = power + 0.6 * np.clip(1 - np.abs(st["spread"] * 1.25 - away) / 0.25, 0, 1)
    dim = 1 - 0.35 * st["show"] * (not wide)
    rgb[low] += tone * (head * power * dim * alive * k["field"])[:, None]
    rgb[low] += c["stem"] * (stalk * (0.55 - 0.2 * st["bud"]) * alive * k["field"])[:, None]

    # --- petals coming down in the last scene ------------------------------------
    if wide and scene == 2 and ear.beat:
        i = int(f.cube.rng.integers(4))
        st["falls"].append([0.0, i, int(f.cube.rng.integers(len(PAIRS)))])
    st["falls"] = [p for p in st["falls"][-6:] if p[0] < 4.0]
    for p in st["falls"]:
        p[0] += beats
        post = st["tall"][p[1]][3]
        at = 0.9 - 0.52 * p[0] + 0.10 * np.sin(4 * p[0])
        flat = np.abs(y[post] - at + 0.25 * (st["ragged"][post] - 0.5)) < 0.10
        rgb[post] += LIGHT[p[2]] * (flat * alive * 1.0)[:, None]
    rgb *= s.light

    # --- the tall ones -------------------------------------------------------------
    bloom = st["bloom"]
    want = np.array([1.0, 0, 0, 0])
    if wide and scene == 1:                      # all four flower in turn, then shut in turn
        n = st["step"] % 16
        want = np.array([1.0 if i <= n < 11 + i else 0.25 for i in range(4)])
    elif wide and scene == 2:                    # corner to corner
        want = np.array([1, 0, 1, 0]) if st["step"] % 8 < 4 else np.array([0, 1, 0, 1])
    if s.drop and s.drops > 1:
        want = np.ones(4)
    bloom += (want - bloom) * (1 - np.exp(-beats / 0.35))
    for i in range(4):
        if bloom[i] < 0.03:
            continue
        head, m, stem, _, _ = st["tall"][i]
        light, dark = LIGHT[i], DARK[i]
        full = (2.05 if scene == 0 and wide else 0.72) * (1 + 0.10 * ear.thump)
        reach = 0.12 + full * st["open"] * bloom[i]
        petal = m < reach * (0.80 + 0.28 * st["ragged"][head])
        look = feathered(m, st["ragged"][head], (0.5 + 1.3 * st["open"]) * k["feather"], light, dark, 2 * st["step"] * way)
        shy = c["red"] * (0.55 + 0.25 * ear.thump * s.drive)
        look = shy * (1 - st["show"]) + look * (0.95 * st["show"])
        glow = (0.70 + 0.30 * max(ear.thump * s.drive, st["quiver"])) * alive * s.hero_light
        rgb[head] = np.where(petal[:, None], look * glow, rgb[head])
        gone = 1.4 * bloom[i]
        green = (y[stem] > 0.75 - 2.2 * gone) & (y[stem] < 1.0 - 0.45 * reach) & (y[stem] < 0.72)
        rgb[stem] += c["stem"] * (green * 0.75 * alive * s.hero_light)[:, None]
    f.light("show", c["cream"], 0.3 + 0.7 * st["show"])

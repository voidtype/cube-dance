"""A very soft familiar asleep in a witch's lap. It's a patch of silver-grey fur curled round one
bottom corner, drawn in short strokes, with two amber eyes that open before the rest of it does.
Every growl of the bass makes the strokes stand up short and white. A candle-warm hand passes over
slowly, and where it's been the fur lies long, dim and flat again.

Drop: it puffs to twice its size, sneezes a shell of rose dust across the frame and bolts through
three corners, one a beat, then stops dead and bristles at the bass. Then it changes its mind every
eight bars: it swells up on the spot, chases its own tail round the frame, or meets another one at
the far corner. The second drop starts with the two of them.

While the beat plays there's a litter of them, one in each front corner. On each kick two jump up big, corner to corner, and
sink back; each snare is a sneeze of rose dust out of one of them; the bass makes all the fur stand up white.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Chinchilla", "artist": "Feed Me", "bpm": 128.0, "seconds": 296}
SWATCHES = {"fur": "#4f78d8", "tip": "#f4f6ff", "hand": "#ff9a3c", "eye": "#ffb300", "dust": "#ff5fae"}
WALK = (5, 7, 3, 1, 0, 2, 6, 4)  # corners, each next to the last, a loop that starts at one post's foot


def setup(cube):
    # Fur: every strip is cut into hairs ten lights long, each with its own length and temper
    hair, root = np.zeros(cube.n, int), np.zeros(cube.n, np.float32)
    count = 0
    for part in cube.runs:
        k = np.arange(part.stop - part.start) + int(cube.rng.integers(10))
        hair[part], root[part] = count + k // 10, (k % 10) / 10
        count += k[-1] // 10 + 1
    p = cube.xyz.astype(np.float32)
    nests = [np.linalg.norm(p - np.array(q, np.float32) * 1.26, axis=1).astype(np.float32) for q in ((-1, -1, 1), (1, 1, 1), (-1, 1, 1), (1, -1, 1))]
    return {"nests": nests, "whose": np.argmin(nests, axis=0), "by": np.min(nests, axis=0) < 1.35, "pups": np.full(4, 0.3), "jump": 0, "achoo": [], "who": 0,
            "at": Place(cube), "p": cube.xyz.astype(np.float32), "root": root,
            "own": cube.rng.random(count).astype(np.float32)[hair],
            "luck": cube.rng.random(count).astype(np.float32)[hair],
            "hero": Hero("bass", 45, 260), "score": Score(),
            "size": 0.0, "stand": 0.0, "step": 0, "now": 0.0, "stroke": 0.0, "tail": [], "sneeze": [], "clock": 0.0}


def spot(cube, walked):
    """Where it is after walking this many edges."""
    k = int(np.floor(walked))
    a, b = (np.asarray(cube.corner_xyz[WALK[j % 8]]) for j in (k, k + 1))
    t = walked - k
    return (a + (b - a) * t * t * (3 - 2 * t)).astype(np.float32) * 0.97


def render(f, rgb):
    st, c, dt, p = f.state, f.colour, f.dt, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["tail"].clear(), st["sneeze"].clear(), st["achoo"].clear()
        st.update(size=0.0, stand=0.0)

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    alive = min(1.0, 9 * f.energy)
    storm = s.storm > 0.5
    calm = float(np.clip(1 - 1.6 * s.drive, 0, 1)) * (not storm)
    scene = (s.scene + 3 * (s.drops >= 2)) % 4 if storm else -1
    st["clock"] += beats
    puff = float(np.exp(-s.since / 1.6))

    # --- where it runs ---------------------------------------------------------------
    if s.drop:
        st["step"] = int(np.floor(st["step"] / 3)) * 3
        st["sneeze"] = [[0.0, spot(f.cube, st["now"])]]
    elif ear.beat and storm:
        bar = int(s.since + 0.3) % 8
        if scene in (0, 3) and bar in (1, 2, 3) or scene == 2:
            st["step"] += 1  # bolt: three corners, then freeze
        if scene == 1 and bar == 0:
            st["sneeze"] = st["sneeze"][-1:] + [[0.0, spot(f.cube, st["now"])]]
        if bar == 4 and scene in (0, 3):
            st["sneeze"] = st["sneeze"][-1:] + [[0.0, spot(f.cube, st["now"])]]
    elif not storm and st["step"] % 8:
        st["step"] += 8 - st["step"] % 8  # home to the lap
    pace = 1.0 if scene == 2 else 1 / 0.7
    st["now"] = min(float(st["step"]), st["now"] + beats * pace * max(1.0, 0.6 * (st["step"] - st["now"])))
    if st["now"] > 80:
        st["now"] -= 80.0
        st["step"] -= 80
    here = spot(f.cube, st["now"])
    st["tail"] = [here] + st["tail"][:11]

    # --- how big, and how cross --------------------------------------------------------
    if h.note:
        st["stand"] = 1.0
    ease("stand", 0.75 * h.level * (0.5 + 0.5 * storm), 0.08, 0.55)
    rest = 0.95 + 0.16 * np.sin(2 * np.pi * st["clock"] / 8)  # asleep, one breath every two bars
    want = {-1: rest + 0.35 * s.drive, 0: 1.30, 1: 1.60, 2: 1.15, 3: 1.05}[scene]
    ease("size", (want + 0.30 * st["stand"]) * min(1.0, alive * 1.5), 0.18 if storm else 1.5, 0.6)
    size = st["size"] + 1.35 * puff * (s.drops > 0)

    def gap(at):
        q = p - at
        return np.sqrt(np.einsum("ij,ij->i", q, q))

    near = gap(here)
    moving = float(np.abs(here - st["tail"][-1]).sum()) > 0.15
    d = near
    if moving:  # it runs out long and thin
        d = np.minimum(np.minimum(near, gap(st["tail"][len(st["tail"]) // 2]) + 0.15), gap(st["tail"][-1]) + 0.40)
    if scene == 3:  # the other one starts at the far corner of the frame
        d = np.minimum(d, gap(-here))
    # The litter, as lively as the beat
    go = max(s.drive, 0.6) * alive * (1.0 if s.drops else 0.72)  # asleep in their corners when the beat's away
    st["pups"] += (0.3 - st["pups"]) * (1 - np.exp(-beats / 0.8))
    if ear.kick:
        st["jump"] ^= 1
        st["pups"][2 * st["jump"]:2 * st["jump"] + 2] = 1.0
    if ear.snap and go > 0.2:
        st["who"] = (st["who"] + 3) % 4
        st["achoo"] = st["achoo"][-1:] + [[0.0, st["who"]]]
    if go > 0.1:
        for nest, pup in zip(st["nests"], st["pups"]):
            d = np.minimum(d, nest + size - go * (0.36 + 0.60 * pup + 0.12 * st["stand"] + 0.08 * np.sin(0.25 * np.pi * st["clock"])))
    ragged = size + 0.34 * (st["own"] - 0.6) * (0.4 + st["stand"])
    coat = np.clip((ragged - d) * 22, 0, 1)

    # --- the hand ------------------------------------------------------------------------
    st["stroke"] = (st["stroke"] + beats / 8) % 3.0
    way, sweep = int(st["stroke"]), st["stroke"] % 1.0
    path = np.zeros(3, np.float32)
    path[(0, 1, 2)[way]] = -np.sign(here[(0, 1, 2)[way]])
    palm = np.clip(1 - gap(here + path * (1.7 * sweep - 0.1)) / 0.55, 0, 1) * calm * np.sin(np.pi * sweep)
    # behind the hand it lies flat for a while
    along = ((p - here) * path).sum(axis=1)
    flat = calm * np.clip((1.7 * sweep - along) * 4, 0, 1) * (along > 0.12)

    # --- the fur --------------------------------------------------------------------------
    up = np.clip(st["stand"] * (0.6 + 0.8 * st["luck"]) * (1 - 0.8 * flat) + 0.15, 0, 1)
    # Only the two in the air go white, the other two stay slate blue
    up = np.where(st["by"], up * (0.22 + 0.78 * np.maximum(st["pups"][st["whose"]], puff)), up)
    long = 0.94 - (0.14 + 0.46 * st["own"]) * up
    stroke = np.clip((long - st["root"]) * 9, 0, 1) * (0.45 + 0.55 * st["root"] / long)
    sheen = 0.34 + 0.14 * np.sin(6 * near - 0.5 * np.pi * st["clock"])
    glow = coat * stroke * alive * (sheen + 1.0 * up * (0.55 + 0.45 * storm))
    white = np.clip(1.5 * up - 0.35, 0, 1)[:, None]
    on = np.flatnonzero(glow > 0.003)
    rgb[on] += (c["fur"] * (1 - white[on]) + c["tip"] * white[on]) * glow[on, None]
    if calm > 0:
        rgb += c["hand"] * (palm * (0.35 + 0.65 * coat) * stroke * alive * 1.1)[:, None]

    # --- the sneeze ----------------------------------------------------------------------
    for one in st["sneeze"]:
        one[0] += beats
    st["sneeze"] = [one for one in st["sneeze"] if one[0] < 5]
    for age, at in st["sneeze"]:
        r = 3.6 * (1 - np.exp(-age / 1.5))
        shell = np.clip(1 - np.abs(gap(at) - r) / (0.30 + 0.12 * age), 0, 1)
        twinkle = (st["luck"] > 0.35 + 0.10 * age) * (st["root"] < 0.75)
        on = np.flatnonzero(shell * twinkle > 0)
        rgb[on] += c["dust"] * (shell[on] * float(np.exp(-age / 2.6)) * 2.2)[:, None]
    for one in st["achoo"]:
        one[0] += beats
        behind = 0.3 + 2.0 * one[0] - st["nests"][one[1]]
        cloud = (behind > 0) & (behind < 0.75) & (st["luck"] > 0.30 + 0.15 * one[0]) & (st["root"] < 0.75)
        rgb[np.flatnonzero(cloud)] = c["dust"] * np.float32(go * 1.15 * np.clip(1.7 - one[0], 0, 1))
    st["achoo"] = [one for one in st["achoo"] if one[0] < 1.7]
    rgb *= s.light

    # --- the eyes: open first, last to go ---------------------------------------------------
    blink = 0.0 if (st["clock"] % 11.0) < 0.35 else 1.0
    if not moving and blink:
        eye = skin(near - 0.55, 0.17) * (np.abs(p[:, 2] - here[2]) < 0.22)
        rgb *= (1 - eye)[:, None]
        rgb += c["eye"] * (eye * alive * (0.75 + 0.45 * st["stand"]) * s.hero_light)[:, None]

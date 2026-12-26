"""A sentence that keeps getting talked over. A lime line sets out along an edge and a brick-red block
drops onto the end of it, cutting it off, so it starts again from another corner and gets a little
further each time. In the breakdown it's lost for words: three lime dots, waiting, while the blocks lean
in. At the drop the line gets its say. It runs on through every edge, zigzagging, and each block it meets
is sliced in two, the halves shoved apart with a hot cut face. Later drops bring a second voice, cream,
running the other way, and both finish each other's sentences.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Let Me Say This (Original Mix)", "artist": "Disprove, Skope", "bpm": 100, "seconds": 302}
SWATCHES = {"say": "#a8ff00", "tip": "#f2ffd0", "brick": "#c4200c", "cut": "#ff7a1e", "reply": "#ffd9a0"}
# Ways through all the corners, each step along one edge (corner numbers differ in one bit)
WALKS = [[0, 4, 6, 2, 3, 7, 5, 1, 0], [5, 4, 0, 2, 6, 7, 3, 1, 5], [6, 7, 5, 4, 0, 1, 3, 2, 6],
         [3, 1, 5, 7, 6, 4, 0, 2, 3]]



def setup(cube):
    at = Place(cube)
    far = np.full((len(WALKS), cube.n), 99.0, np.float32)     # how far along the sentence each light is, in edges
    for w, walk in enumerate(WALKS):
        for i, (a, b) in enumerate(zip(walk, walk[1:])):
            px, prog = cube.route(a, b)
            d = i + prog
            # a corner belongs to the edge that reaches it first
            far[w, px] = np.minimum(far[w, px], d)
    corner = cube.corner_xyz
    spots = [np.array([(corner[a] + corner[b]) / 2 for a, b in zip(w, w[1:])], np.float32) for w in WALKS]
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "at": at, "far": far, "spots": spots,
        "xyz": cube.xyz.astype(np.float32), "walk": 0, "head": 0.0, "tries": 0, "block": 9.0, "stop": 0.55,
        "halves": np.zeros(8), "cutat": np.full(8, 99.0), "run": 0.0, "scene": -1, "t": 0.0, "dots": 0.0,
        "weight": 0.0, "loud": 0.0, "wait": 0.0, "old": None,
    }


def begin(st, walk):
    """A fresh sentence, with nothing cut yet."""
    st["walk"], st["run"] = walk % len(WALKS), 0.0
    st["halves"][:], st["cutat"][:] = 0.0, 99.0


def render(f, rgb):
    st, c = f.state, f.colour
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        begin(st, 0)
        st["block"], st["head"], st["tries"] = 9.0, 0.0, 0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    lost = s.calm > 6 and not storm
    st["t"] += beats
    st["loud"] += (h.level - st["loud"]) * (1 - np.exp(-beats / 0.08))
    st["weight"] = 1.0 if ear.beat else st["weight"] * np.exp(-beats / 0.4)

    if storm:
        if s.drop:
            begin(st, s.drops - 1)
            st["scene"], st["run"] = 0, 2.6  # it bursts straight through the first three
        elif s.scene != st["scene"]:
            st["scene"] = s.scene
            begin(st, st["walk"] + 1)
        far, spots = st["far"][st["walk"]], st["spots"][st["walk"]]
        # The line runs on every sound it makes. Quick bursts, and it holds between them
        push = 0.30 + 1.1 * st["loud"] + 1.3 * ear.thump
        st["run"] += beats * push * 0.62
        lap = 8.0
        if st["run"] > lap + 5.5:  # it has said everything: say it again, another way round
            begin(st, st["walk"] + 1)
            far, spots = st["far"][st["walk"]], st["spots"][st["walk"]]
        head = st["run"]
        two = s.drops >= 2
        # the red blocks, one astride every edge of the way
        mids = np.arange(8) + 0.5
        for i in range(8):
            met = head > mids[i] or two and (lap - head * 0.8) < mids[i]
            if met and st["cutat"][i] > 90:
                st["cutat"][i] = 0.0
        st["cutat"] += np.where(st["cutat"] < 90, beats, 0)
        st["halves"] = np.where(st["cutat"] < 90, 0.30 * (1 - np.exp(-st["cutat"] / 0.35)), 0.0)
        along = far - np.floor(far) - 0.5
        which = np.clip(np.floor(far).astype(int), 0, 7)
        on = far < 90
        shove, age = st["halves"][which], st["cutat"][which]
        off = np.abs(along) - shove
        half = 0.13 + 0.03 * st["weight"]
        body = on & (off < half) & (off > 0) | on & (shove == 0) & (np.abs(along) < half)
        fade = np.where(age < 90, np.exp(-np.maximum(age - 5, 0) / 6), 1.0)
        rgb += (body * fade * (0.55 + 0.35 * st["weight"]) * alive)[:, None] * c["brick"]
        hot = on & (shove > 0) & (off > 0) & (off < 0.045)
        rgb += (hot * np.exp(-np.minimum(age, 90) / 2.5))[:, None] * c["cut"]
        # the sentence behind the head: bright near the tip, a thinner steady line further back
        gone = head - far
        clear = on & (gone > 0) & ~body
        tail = np.where(gone < 1.6, 1.0, np.exp(-(gone - 1.6) / 2.4))
        beat_ = 0.55 + 0.45 * st["loud"]
        rgb += (clear * tail * beat_)[:, None] * c["say"]
        tip = np.clip(1.4 - np.abs(gone) / 0.10, 0, 1) * on
        rgb *= (1 - 0.8 * tip)[:, None]
        rgb += tip[:, None] * c["tip"]
        if two:
            back = far - (lap - head * 0.8)
            line = on & (back > 0) & (back < 1.8) & ~body
            rgb *= (1 - 0.9 * line)[:, None]
            rgb += (line * (1 - 0.5 * back / 1.8) * beat_)[:, None] * c["reply"]
        st["head"], st["block"], st["old"] = 0.0, 9.0, None
    elif lost:
        # ... three dots on one edge, as if it's typing, and dull red weights at the corners
        far = st["far"][st["walk"]]
        edge = int(st["t"] // 16) % 8
        for i in range(3):
            q = (st["t"] * 0.5 - i * 0.33) % 2
            up = np.exp(-np.square((q - 0.6) / 0.35))
            dot = np.abs(far - edge - 0.26 - 0.24 * i) < 0.035 + 0.035 * up
            rgb += (dot * (0.22 + 0.78 * up) * alive)[:, None] * c["say"]
        press = min(1.0, s.calm / 64)
        near = np.abs(far - edge - 0.5)
        lean = (near > 0.78 - 0.32 * press) & (near < 1.25 - 0.32 * press)
        rgb += (lean * 0.45 * (0.7 + 0.3 * h.level) * alive)[:, None] * c["brick"]
        st["head"], st["block"] = 0.0, 9.0
    else:
        # Interrupted. The line runs with the sound, then a block lands on its end
        far = st["far"][st["walk"]]
        st["block"] += beats
        if st["block"] > 90 or st["block"] < 0:
            st["block"] = 9.0
        if st["wait"] <= 0:
            st["head"] += beats * (0.16 + 0.55 * st["loud"] + 0.35 * ear.thump)
            if st["head"] > st["stop"] and (ear.kick or ear.snap or st["head"] > st["stop"] + 0.35):
                st["wait"], st["block"] = 3.0, 0.0
        else:
            st["wait"] -= beats
            if st["wait"] <= 0:  # try again, from another corner, and get a bit further
                st["tries"] += 1
                st["walk"] = (st["walk"] + 1) % len(WALKS)
                st["stop"] = min(3.6, 0.55 + 0.33 * (st["tries"] % 11))
                st["head"], st["wait"] = 0.0, 0.0
                far = st["far"][st["walk"]]
        said = (far < st["head"]) & (far >= 0)
        cut = st["wait"] > 0
        level = (0.55 + 0.45 * st["loud"]) if not cut else 0.75 * np.exp(-st["block"] / 0.9) + 0.06
        rgb += (said * level * alive)[:, None] * c["say"]
        if not cut:
            tip = np.clip(1.4 - np.abs(far - st["head"]) / 0.05, 0, 1)
            rgb += (tip * alive)[:, None] * c["tip"]
        else:
            # it lands with a thud: overshoots, then sits there
            half = 0.24 + 0.22 * np.exp(-st["block"] / 0.25)
            gap = np.abs(far - st["head"]) - half
            leave = np.clip(st["wait"] / 0.4, 0, 1)
            red = gap < 0
            rgb[red] = 0
            rgb += (red * (0.55 + 0.45 * np.exp(-st["block"] / 0.5)) * leave * alive)[:, None] * c["brick"]
            rgb += ((np.abs(gap) < 0.03) * np.exp(-st["block"] / 0.8) * alive)[:, None] * c["cut"]
    rgb *= max(s.light, 0.0)
    np.clip(rgb, 0, 1, out=rgb)

"""A taco built by somebody with no self-control, seen from its open end. A crisp corn-yellow shell stands in a U along
the floor and up the front posts. Every wobble of the bass flops in another layer from above, chilli, shredded green,
lumps of tomato, and the whole stack jiggles while a white squiggle is squeezed in fat loops along the roof. It gets
too tall, leans, and a hand presses it flat again.
The drop is the first bite from the wrong end: the shell cracks at the bottom and its shards jump apart on the snare,
and the filling shoots out in a long creamy slither, striped with everything that was in it, its two halves lurching round
the front on each kick with their bodies trailing off towards the back. Later they climb both sides and collide on the roof, then turns
into a food fight of splats. From the second drop the two halves go opposite ways round."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Creamy Taco", "artist": "Opiuo", "bpm": 103.0, "seconds": 319}
SWATCHES = {"corn": "#ffc21a", "toast": "#d86a00", "chilli": "#b83208", "leaf": "#3ddc1e", "tomato": "#ff1a1a",
            "cream": "#fff0d8"}
FILLING = ("chilli", "leaf", "tomato", "cream", "leaf")
RIM = -0.38  # how far up the posts the shell goes


def setup(cube):
    g = Place(cube)
    ax, ay = np.abs(g.x), np.abs(g.y)
    # along the face: 0 at the bottom middle, 1 the corner, 3 the top corner, 4 the top middle
    flat = ay >= ax
    half = np.where(flat, np.where(g.y < 0, ax, 4 - ax), 2 + g.y)
    front = g.z > 0.6
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": g, "front": front, "half": half,
            "loop": np.where(g.x >= 0, half, 8 - half), "back": (1 - g.z) * 0.4,  # the body lags towards the back
            "some": front | (g.lane < 0.38), "floor": g.y < -0.72, "roof": g.y > 0.72, "post": ax > 0.72,
            "shred": (g.grain < 0.55), "lump": (np.floor(g.y * 9) + np.floor(g.lane * 5)) % 2 == 0,
            "spots": cube.rng.permutation(16) / 2.0 + 0.25,
            "stack": 2, "land": 1.0, "first": 0, "press": 0.0, "lean": 0.0, "wob": 0.0, "nozzle": 0.0, "crack": 0.0,
            "head": 0.0, "pair": 0.0, "splats": [], "next": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["splats"].clear()
        st.update(stack=2, land=1.0, press=0.0, crack=0.0, head=0.0, pair=0.0)
    alive = min(1.0, 4 * f.energy)
    bite = float(np.clip((s.storm - 0.58) * 6, 0, 1)) if s.drops else 0.0
    hold = float(np.clip(s.togo / 8, 0.2, 1)) if s.togo < 8 else 1.0
    front, half, some = st["front"], st["half"], st["some"]
    kick, snare = ear.thump, ear.crack

    def paint(mask, colour, much):
        """Lay one filling over whatever is there, so colours never go muddy."""
        if much > 0.01:
            rgb[mask] = rgb[mask] * (1 - min(1.0, much)) + much * c[colour]

    st["wob"] += beats * (1.0 + 2.5 * h.pitch)
    jiggle = np.sin(2 * np.pi * st["wob"]) * h.level

    # --- the shell ----------------------------------------------------------------
    st["crack"] += beats * 0.15 + 0.5 * ear.snap if bite > 0.3 else -st["crack"]
    shell = (st["floor"] | st["post"] & (g.y < RIM)) & some & (front | (g.arm > 0.3))
    if bite > 0.3:
        shell &= ((half * 2.2 - st["crack"]) % 1 < 0.42) & (half > min(0.25, 0.2 * s.since))
    crisp = alive * (0.40 + 0.30 * snare + 0.30 * bite) * (0.4 + 0.6 * hold)
    paint(shell & (g.grain > 0.25), "corn", crisp)
    paint(shell & (g.grain <= 0.25), "toast", crisp)

    if bite < 0.98:
        calm = (1 - bite) * alive
        # --- filling flops in, a layer for each bass note ------------------------------
        st["land"] = min(1.0, st["land"] + beats / 0.4)
        st["press"] = max(0.0, st["press"] - beats / 1.5)
        if h.note and st["land"] >= 1:
            if st["stack"] >= 5:
                st["stack"], st["press"], st["first"] = 2, 1.0, st["first"] + 3
            else:
                st["stack"] += 1
                st["land"] = 0.0
        tip = 0.10 * (st["stack"] - 2) * (1 - st["press"])
        st["lean"] += (tip - st["lean"]) * (1 - np.exp(-beats / 0.5))
        tall = 0.23 * (1 + 0.22 * jiggle - 0.15 * kick * s.drive) * (0.45 + 0.55 * hold) * (1 + 0.5 * st["press"])
        y = (g.y - RIM) / (tall * (1 - st["lean"] * np.sign(g.x)))
        for k in range(st["stack"]):
            up = k + (4 * (1 - st["land"]) ** 2 if k == st["stack"] - 1 else 0.0)
            name = FILLING[(k + st["first"]) % 5]
            layer = st["post"] & some & (y > up + 0.06) & (y < up + 0.94)
            if name == "leaf":
                layer &= st["shred"]
            elif name == "tomato":
                layer &= st["lump"]
            paint(layer, name, calm * (0.70 + 0.30 * max(h.level, kick * s.drive)))
        # --- the squiggle: squeezed on going right, licked off coming back ----------------
        st["nozzle"] = (st["nozzle"] + beats / 16) % 1.0
        n = st["nozzle"]
        tip_x = -0.95 + 1.9 * (1 - abs(2 * n - 1))
        loops = (g.x * 2.6 + 0.35 * g.z + 0.12 * jiggle) % 1 < 0.52 + 0.12 * snare
        lit = st["roof"] & (g.z > -0.6) & (g.x < tip_x) & loops
        paint(lit, "cream", calm * (0.5 + 0.3 * snare) * (0.3 + 0.7 * hold))
        paint(st["roof"] & front & (np.abs(g.x - tip_x) < 0.12), "cream", calm)
    rgb *= s.light
    if bite <= 0.02:
        return

    # --- the slither ----------------------------------------------------------------------
    much = bite * s.hero_light * (0.85 + 0.15 * h.level)
    part = s.scene % 4 if s.since < 900 else 0
    lurch = beats * (0.45 + 1.5 * kick)
    st["head"] += lurch * (-1 if part == 3 else 1)
    st["pair"] += lurch * 0.8

    def body(behind, size):
        """Striped with the filling it came from, white at the head. The bass swells the stripes shut."""
        on = (behind > 0) & (behind < size) & some
        stripe = behind * 2.4
        cut = stripe % 1 < 0.72 + 0.28 * h.level
        which = stripe.astype(int) % 5
        for k, name in enumerate(FILLING):
            paint(on & cut & (which == k), name, much)
        paint(on & (behind < 0.42), "cream", much)

    long = 1.6 + 0.9 * h.level
    if part in (0, 3):
        way = -1 if part == 3 else 1
        body((way * (st["head"] - st["loop"]) - st["back"]) % 8, long)
        if s.drops >= 2:
            body((way * (st["loop"] + st["head"]) - st["back"]) % 8, long)
        else:  # it came out in two halves, chasing each other
            body((way * (st["head"] - st["loop"]) - st["back"] + 4) % 8, long)
    elif part == 1:
        reach = st["pair"] % 4.6
        body((reach - half - st["back"]) % 4.6, 1.1 * long)
        if reach < 1.4:  # they've just met on the roof
            splash = front & (4 - half < 0.9 * reach + 0.2) & (4 - half > 0.9 * reach - 0.5)
            paint(splash, "cream", much)
    if ear.kick or ear.snap:
        st["next"] += 1
        spot = float(st["spots"][st["next"] % 16])
        st["splats"] = st["splats"][-5:] + [[spot, 0.0, 3 if ear.snap else st["next"] % 3]]
    for one in st["splats"]:
        one[1] += beats
    if part == 2:
        for spot, age, k in st["splats"]:
            if age < 2.5:
                gap = np.abs((st["loop"] - spot + 4) % 8 - 4) + 0.6 * st["back"]
                size = 1.05 * (1 - np.exp(-age / 0.08)) * (1 - 0.6 * age / 2.5)
                paint((gap < size) & some & (st["shred"] | (gap < 0.6 * size)), FILLING[k], much * (1 - 0.3 * age / 2.5))

"""Something cold-blooded lives in the frame. You mostly see parts of it, never the whole animal.

The EYE is the growl. A post is its slit pupil, and the rails that leave that post are the iris: the
harder the bass growls the further the iris opens, in hard rings of acid green. It glances at another
post every two bars, blinking on the way. The TONGUE is the snare and the squeal: a red line shoots
along one edge, forks in two at the next corner and is gone. The BODY is a serpent of separate scales
that climbs down one post and up the next, its colour rolling from green to violet as the scales tilt.

Intro: scales glint on a single edge, one more a beat, then a short snake crosses with its tongue out.
Breakdown: camouflage. A patch of violet scales drifts about with nothing round it and venom drips down
the posts, then the slit cracks open. Drop: black, then a slit rips open from its middle on
either side of the head, and each iris tears along its rails until the two nearly meet. First drop: the eye,
the hunt, and later the coil that squeezes on every kick. Second drop: the bite. Fangs slam together on
all four posts, tear open and bite again, then two eyes side by side over the jaw, two snakes and the knot.
Third drop: the knot, two bodies, green and violet, thrown round the frame and wrung on every kick. Where
they cross the hide flares yellow. The slits widen and narrow with every growl.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Reptile's Theme", "artist": "Skrillex", "bpm": 110, "seconds": 230}
SWATCHES = {"slit": "#f4ff5a", "acid": "#6dff00", "scale": "#00a83a", "sheen": "#7a18ff",
            "tongue": "#ff1038"}
KNOBS = {"eye": Knob(1.0, 0, 1.4), "scales": Knob(1.0, 0, 1.4)}
PADS = {"tongue": Pad("fire", "tongue"), "blink": Pad("hold", "slit")}
CORNERS = (0, 2, 3, 1, 5, 7, 6, 4)  # up a post, over, down the next: a way round using all four posts
SCALE = 7  # scales on an edge


def _spine(cube, order):
    """How far along the snake's path each light is, in edges. -99 where it never goes."""
    way = np.full(cube.n, -99.0, np.float32)
    for i, a in enumerate(order):
        pixels, along = cube.route(a, order[(i + 1) % 8])
        # A corner piece belongs half to the edge coming in and half to the one going out
        mine = (way[pixels] < -1) | (along > 0.12) & (along < 0.88)
        way[pixels[mine]] = i + along[mine]
    return way


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    # Distance along the main direction of the light's own edge, cut into scales with a pointed end
    axis = np.abs(p).argmin(axis=1)
    rows = np.arange(cube.n)
    along = p[rows, axis]
    others = np.abs(p[rows[:, None], np.stack(((axis + 1) % 3, (axis + 2) % 3), 1)])
    off = np.abs(others[:, 0] - others[:, 1])
    tile = (along + 1) / 2 * SCALE + 1.6 * off
    number = np.floor(tile).astype(int)
    code = at.edge * 16 + np.clip(number, 0, 15)
    dirs = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)], np.float32)
    # From each post outwards along the four rails that touch it, 1 at the next post
    out = np.stack([np.maximum(np.abs(at.x - dx), np.abs(at.z - dz)) / 2 for dx, dz in dirs], 1)
    touch = np.stack([np.minimum(np.abs(at.x - dx), np.abs(at.z - dz)) < 0.45 for dx, dz in dirs], 1)
    pillar = np.stack([(np.abs(at.x - dx) < 0.4) & (np.abs(at.z - dz) < 0.4) for dx, dz in dirs], 1)
    tongues = []
    for a in range(8):
        for bit in (4, 1):
            b = a ^ bit
            forks = [cube.route(b, b ^ other) for other in (1, 2, 4) if other != bit]
            tongues.append((cube.route(a, b), forks))
    bent = (3, 1, 0, 2, 6, 4, 5, 7)
    return {
        "eye": Hero("bass", 60, 420), "squeal": Hero("lead", 350, 1300), "score": Score(), "at": at,
        "plate": (tile % 1.0 < 0.74).astype(np.float32), "code": code, "tilt": cube.rng.random(200).astype(np.float32),
        "number": number, "along": (np.clip(number, 0, SCALE - 1) + 0.5) / SCALE * 2 - 1, "axis": axis,
        "xyz": p.astype(np.float32), "pillar": pillar,
        "lens": [lens(at, out[:, n], touch[:, n], pillar[:, n]) for n in range(4)], "ways": (_spine(cube, CORNERS), _spine(cube, bent)), "tongues": tongues,
        "look": 0, "glance": 9.0, "iris": 0.0, "growl": 0.0, "crawl": 2.0, "roll": 0.0, "flicks": [], "turn": 0,
        "bite": 0.0, "squeeze": 0.0, "drip": 0.0, "wring": 0.0, "quiet": 0.0, "wander": 0.0, "last": -1, "rest": 9.0, "peek": 0.0,
    }


def scales(rgb, st, c, where, tone):
    """The hide: hard plates, each one tilted between green and violet as a wave goes by."""
    on = np.flatnonzero(where * st["plate"])
    tone = tone[on] if np.ndim(tone) else tone
    lean = 0.5 + 0.5 * np.sin(6.283 * (tone + 0.13 * st["tilt"][st["code"][on]]))
    lean = np.clip(lean * 2.2 - 0.9, 0, 1)[:, None]
    hide = c["scale"] * (1 - lean) + c["sheen"] * lean
    glint = np.clip(1 - np.abs(lean - 0.35) * 5, 0, 1)
    rgb[on] += (hide + (c["acid"] - hide) * glint) * where[on][:, None]


def lens(at, out, touch, pillar):
    """The lights one eye needs: its pupil, its iris in eight rings, and the dots at its corners."""
    y = np.abs(at.y)
    ring = np.floor(out * 8) / 8
    pupil = np.flatnonzero(pillar)
    iris = np.flatnonzero(touch & (y > 0.6) & (out > 0.09) & (out * 8 % 1 < 0.78))
    tip = np.flatnonzero(touch & (out > 0.88))
    return pupil, y[pupil], iris, ring[iris], tip, y[tip]


def eye(rgb, st, c, post, slit, iris, gain):
    """One open eye: the post is the pupil, the rails either side the iris, and dots mark its corners."""
    pupil, high, rails, ring, tip, tall = st["lens"][post]
    rgb[pupil[high < slit * 1.04]] += c["slit"] * gain
    if slit > 0.3:
        lit = ring < iris
        ring = ring[lit]
        warm = np.clip(1 - ring * 2.4, 0, 1)[:, None]
        rgb[rails[lit]] += (c["slit"] * warm + c["acid"] * (1 - warm)) * ((1 - 0.75 * ring) * 0.9 * gain)[:, None]
    rgb[tip[tall < 0.55 * np.clip(iris * 3 - 2, 0, 1)]] += c["acid"] * (0.6 * gain)


def knot(rgb, st, c, turn, tight, gain):
    """Two snakes knotted round the frame: two tilted bands, and a flare on the skin they share."""
    one = inside(slab(turned(st["xyz"], turn, 0.62, 0.0, (0.0, 0.10, 0.0)), 0.30 - 0.12 * tight))
    two = inside(slab(turned(st["xyz"], 2.1 - 0.7 * turn, 0.95, 0.0, (0.0, -0.10, 0.0)), 0.24 - 0.08 * tight))
    both = one * two
    plate = (0.25 + 0.75 * st["plate"]) * gain
    rgb += (one * (1 - both) * plate)[:, None] * (0.75 * c["acid"] + 0.25 * c["scale"])
    rgb += (two * (1 - both) * plate)[:, None] * c["sheen"]
    rgb += (both * gain)[:, None] * c["slit"]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, sq, at = st["eye"], st["squeal"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    sq.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["flicks"].clear()
        st.update(glance=9.0, iris=0.0, bite=0.0, squeeze=0.0, quiet=0.0)
    alive = min(1.0, 4 * f.energy)
    new_beat = ear.beat and ear.beats != st["last"]
    st["last"] = ear.beats
    st["growl"] += (h.level * alive - st["growl"]) * (1 - np.exp(-beats / (0.10 if h.level > st["growl"] else 0.35)))
    growl = st["growl"]
    st["roll"] += beats * (0.07 + 0.25 * growl)
    st["wander"] += beats / 32
    st["bite"] = 1.0 if ear.beat else st["bite"] * np.exp(-beats / 0.35)
    calm = float(np.clip((s.calm - 1) / 3, 0, 1)) * (s.since > 8)
    st["quiet"] += (calm - st["quiet"]) * (1 - np.exp(-beats / (3.0 if calm > st["quiet"] else 0.4)))
    quiet = st["quiet"]
    storm = s.storm if s.drops else 0.0
    raging = storm > 0.3 and quiet < 0.5
    acts = ("eye", "hunt", "coil", "eye", "jaw", "hunt") if s.drops < 2 else ("jaw", "pair", "knot", "eye")
    if s.drops > 2:
        acts = ("knot", "jaw", "pair", "knot", "coil", "eye")
    # Which parts of the animal show
    if s.since < 8:
        part = "open"
    elif raging:
        part = acts[s.scene % len(acts)]
    elif quiet >= 0.5:
        part = "camouflage"
    elif s.drops:
        part = ("hunt", "glints", "eye")[s.scene % 3]
    else:
        part = ("glints", "hunt", "pair")[min(2, s.opened // 16)]

    # --- the body ---
    hush = 1 - quiet
    if part in ("hunt", "pair"):
        st["crawl"] += beats * (0.28 + 0.75 * growl + 0.25 * st["bite"])
        for n in range(2 if part == "pair" else 1):
            way = st["ways"][n]
            behind = (st["crawl"] * (1 if n == 0 else 0.8) + 3.7 * n - way) % 8
            long = 2.2 + 0.6 * storm
            body = (behind < long) * (way > -1) * np.clip(1.25 - 0.8 * behind / long, 0, 1)
            head = (behind < 0.24) * (way > -1)
            scales(rgb, st, c, body * (0.55 + 0.45 * growl) * hush * k["scales"], st["roll"] - behind * 0.45)
            rgb += c["slit"] * (head * 0.9 * alive * hush)[:, None]
    if part == "glints":  # one edge at a time. A scale more stands up on each beat.
        count = ear.beats % 8
        one = (at.edge == (ear.beats // 8 * 5) % 12) & (st["number"] <= count)
        newest = one & (st["number"] == min(count, SCALE - 1))
        scales(rgb, st, c, one * (0.7 + 0.3 * growl) * alive, st["roll"] + st["along"] * 0.3)
        rgb += c["slit"] * (newest * st["plate"] * st["bite"] * alive)[:, None]
    if quiet > 0.02:  # camouflage: a hole in the dark with scales in it, breathing
        w = 6.283 * st["wander"]
        spot = np.array([1.05 * np.cos(w), 0.75 * np.sin(1.7 * w), 1.05 * np.sin(w)], np.float32)
        near = np.sqrt(np.square(st["xyz"] - spot).sum(axis=1)) < 0.80 + 0.22 * np.sin(6.283 * s.calm / 8) + 0.3 * growl
        scales(rgb, st, c, near * 0.65 * quiet * alive, st["roll"] * 0.8 + 0.4 + 0.25 * st["xyz"] @ np.array([1, 1, 0.5]))
        st["drip"] += beats
        for n in range(4):  # venom hangs at the top of a post, lets go and falls
            t = (st["drip"] / 8 + n * 0.29) % 1.0
            y = 1 - 2.1 * max(0.0, (t - 0.45) / 0.3) ** 2
            drop = st["pillar"][:, n] & (at.y < y + 0.05 + 0.25 * min(1, max(0, t - 0.45) * 8)) & (at.y > y - 0.10)
            rgb += c["acid"] * (drop * quiet * alive * 0.9)[:, None]
    if part == "coil":  # wound round the frame, and every kick pulls it tighter
        st["squeeze"] += beats * (0.05 + 0.22 * growl)
        turn = (at.up * 2.0 - at.around - st["squeeze"]) % 1.0
        wide = 0.40 - 0.18 * st["bite"]
        coil = np.abs(turn - 0.5) < wide / 2
        scales(rgb, st, c, coil * (0.65 + 0.35 * growl) * k["scales"], st["roll"] + at.around * 2)
        edge = np.abs(np.abs(turn - 0.5) - wide / 2) < 0.022
        rgb += c["slit"] * (edge * st["bite"] * 0.8)[:, None]
    if part == "knot" or part == "open" and s.drops > 2:
        st["wring"] += beats * (0.10 + 0.35 * growl + 0.5 * st["bite"])
        thrown = 1.0 + 1.6 * np.exp(-s.since / 0.8) if part == "open" else 1.0
        knot(rgb, st, c, st["wring"] * thrown, st["bite"], (0.45 + 0.35 * growl + 0.2 * st["bite"]) * alive)
    if part == "jaw":  # fangs on the two posts without eyes: they shut on the kick
        shut = 0.18 + 0.80 * st["bite"] ** 0.7
        for n in (st["look"] + 2, st["look"] + 3):
            fang = st["pillar"][:, n % 4] * (np.abs(at.y) > 1 - shut)
            rgb += (c["tongue"] * 0.9 + c["slit"] * 0.12) * (fang * storm)[:, None]

    rgb *= s.light

    # --- the eye, which is the growl ---
    st["glance"] += beats
    if s.drop:
        st["glance"], st["look"] = 0.0, (st["look"] + 1) % 4
    elif new_beat and ear.beats % 8 == 0 and s.since > 8:
        st["glance"], st["look"] = 0.0, (st["look"] + (1 if ear.beats % 16 else 2)) % 4
    st["iris"] += (growl * (0.4 + 0.6 * h.pitch) - st["iris"]) * (1 - np.exp(-beats / 0.12))
    held, seen = f.pad["blink"].held, part in ("eye", "jaw", "open")  # seen: there's an eye out to shut
    lids = float(np.clip(st["glance"] / 0.45, 0, 1)) * (0.0 if held else 1.0)
    if part == "open":  # the slit rips from its middle, then the iris goes all the way round
        half = int(s.since // 4)  # halfway it blinks, and the other two posts look back
        slit = np.clip((0.25 if half == 0 else 0) + (s.since - 4 * half) / 0.4, 0, 1)
        after = 0.12 + 0.36 * st["iris"] + 0.22 * st["bite"]
        wide = np.clip((s.since - 0.3) / 1.2, 0, 1) if s.since < 2 else after + (1 - after) * np.exp(-(s.since - 2) / 0.3)
        if s.since > 2:
            slit *= 0.45 + 0.55 * min(1.0, 1.3 * growl)
        bitten = s.drops == 2 and s.since < 4
        if bitten:  # the second one bites first: teeth meet at a different height on every post
            shut = np.clip(s.since / 0.25, 0, 1) if s.since < 1 else st["bite"] ** 0.7
            for n in range(4):
                meet = 0.35 if n % 2 else -0.35
                y, post = at.y, st["pillar"][:, (st["look"] + n) % 4]
                gap = 1.35 * (1 - shut)
                rgb += c["slit"] * (post * (y > meet + gap + 0.04))[:, None]
                rgb += (c["slit"] if s.since < 1 else c["tongue"]) * (post * (y < meet - gap - 0.04))[:, None]
        wide = min(wide, (0.80, 0.52, 0.30)[min(max(s.drops, 1), 3) - 1])  # always some dark between the eyes
        seen = not bitten
        for n in () if bitten or held else (0,) if s.drops > 2 and s.since > 2 else (0, 2):  # either side of its head
            eye(rgb, st, c, (st["look"] + n + half) % 4, slit, 0.05 + wide, 1.0)
        if s.drops == 2 and not bitten:  # and it keeps its teeth
            for n in (1, 3):
                fang = st["pillar"][:, (st["look"] + n + half) % 4] * (np.abs(at.y) > 1 - 0.9 * st["bite"]) * (s.since > 1)
                rgb += c["tongue"] * fang[:, None]
    elif part in ("eye", "jaw"):
        for n in range(2 if part == "jaw" else 1):
            wide = (0.10 + (0.9 if part == "eye" else 0.32) * st["iris"]) * lids
            slit = lids * (0.35 + 0.65 * min(1.0, growl * (0.8 + 0.7 * h.pitch)))  # it widens with each growl
            if part == "jaw" and (ear.beats // 4 + n) % 2:  # one eye squints while the other stares
                slit, wide = 0.32 * slit, 0.0
            eye(rgb, st, c, (st["look"] + n) % 4, slit, wide, k["eye"] * (0.65 + 0.35 * growl) * alive)
        if part == "eye":  # the eye on the far side of its head stays narrowed
            eye(rgb, st, c, (st["look"] + 2) % 4, lids * (0.25 + 0.45 * st["iris"]), 0.0, 0.8 * k["eye"] * alive)
    elif part == "camouflage" and s.togo < 32:  # it's waking up: the slit cracks open
        crack = float(np.clip(1 - s.togo / 32, 0, 1))
        eye(rgb, st, c, st["look"], 0.08 + 0.8 * crack, 0.0, (0.3 + 0.7 * crack) * alive * s.hero_light)

    # --- the blink pad: open eyes shut, and where none shows a pair stares out of the dark, blinking slowly ---
    st["peek"] = st["peek"] + beats if held else 0.0
    if held and not seen:
        lid = min(1.0, abs((st["peek"] + 2) % 4 - 2) / 0.4) if st["peek"] > 2 else 1.0
        stare = np.zeros_like(rgb)
        for n in (0, 2):
            eye(stare, st, c, (st["look"] + n) % 4, 0.7 * lid, 0.3 * lid, 1.0)
        on = stare.any(axis=1)
        rgb[on] = stare[on]

    # --- the tongue: the snare, or a squeal ---
    st["rest"] += beats
    ready = st["rest"] > (1.8 if part in ("hunt", "pair") else 3.5) and s.since > 4
    if f.pad["tongue"].pressed or ready and alive > 0.4 and (sq.note and sq.held > 0.1 or ear.snap and quiet < 0.5):
        st["rest"] = 0.0
        st["turn"] = (st["turn"] + 5) % 16
        st["flicks"] = st["flicks"][-1:] + [[0.0, st["turn"]]]
    reach_gain = s.hero_light * (0.9 if part != "camouflage" else 0.6)
    for flick in st["flicks"]:
        flick[0] += beats
        age = flick[0]
        tip = 1.75 * np.sin(np.pi * np.clip(age / 0.9, 0, 1)) ** 0.6
        (stem, d), forks = st["tongues"][flick[1]]
        base = np.clip((age - 0.5) / 0.4, 0, 1)
        lit = stem[(d < tip) & (d > base * 0.9)]
        rgb[lit] = np.maximum(rgb[lit] * 0.2, c["tongue"] * reach_gain)
        for pixels, d in forks:
            lit = pixels[(d < tip - 1)]
            rgb[lit] = np.maximum(rgb[lit] * 0.2, c["tongue"] * reach_gain)
    st["flicks"] = [x for x in st["flicks"] if x[0] < 0.9]

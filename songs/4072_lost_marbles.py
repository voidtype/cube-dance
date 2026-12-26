"""He really has lost his marbles. A soft chamois pouch hangs by its string from the front top corner, swinging in time
and swelling with every word that's sung. In the verses glass marbles slip out of a hole in it one at a time, jade, amber,
cobalt and oxblood, drop down the post and roll off along the floor and up the far post if they fancy it, leaving their colour behind them. In the
chorus the string gives way: the whole lot pour down the posts, hop on every kick and click back and forth along every
rail, turning round on the snare, while the empty pouch swings there delighted. In the last one they fall uphill."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Crazy", "artist": "Gnarls Barkley", "bpm": 112.0, "seconds": 178}
SWATCHES = {"chamois": "#e08a34", "cream": "#ffe2b0", "jade": "#10c878", "amber": "#ffa010", "blood": "#d01024",
            "cobalt": "#1c48ff"}
GLASS = ("jade", "amber", "cobalt", "blood")
BINS = 72
CHORUS = (0, 0, 1, 0, 1, 1, 0, 1, 1, 1)  # eight bars each, from where the beat lands


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    side = (p > 0).astype(int)
    first, second = np.array([1, 0, 0])[axis], np.array([2, 2, 1])[axis]
    row = np.arange(cube.n)
    edge = axis * 4 + 2 * side[row, first] + side[row, second]
    cell = np.clip((cube.xyz01[row, axis] * BINS).astype(int), 0, BINS - 1)
    # Down the front right post, along the front, uphill because it fancies it, and off to the back. (edge, forwards)
    way = [(4 + 3, False), (0 + 1, False), (4 + 1, True), (8 + 1, False)]
    # The same thing seen from behind, for the pouch at the back
    twin = [(4 + 0, False), (0 + 0, True), (4 + 2, True), (8 + 3, True)]
    many = 44
    home = np.concatenate((np.repeat(np.arange(4, 8), 5), np.repeat([0, 1, 2, 3, 8, 9, 10, 11], 3)))
    return {"hero": Hero("voice", 220, 1100), "score": Score(fade=False), "at": at, "spot": edge * BINS + cell,
            "ways": (way, twin), "canvas": np.zeros((12, BINS, 3), np.float32), "rolling": [], "count": 0,
            "home": home, "place": cube.rng.random(many), "speed": np.zeros(many), "tint": np.arange(many) % 4,
            "chance": cube.rng.random(many), "swing": 0.0, "wide": 0.6, "full": 0.0, "was": False, "glint": 0.0,
            "xyz": cube.xyz.astype(np.float32), "turn": cube.rng.permutation(many)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, at = s.ear, dt / s.span, st["at"]
    alive = min(1.0, 4 * f.energy)
    canvas = st["canvas"]
    if f.discontinuity:
        canvas[:] = 0
        st["rolling"], st["was"] = [], False
    glass = np.array([c[g] for g in GLASS], np.float32)
    started = s.drops > 0 or s.opened > 12
    scene = max(0, s.scene)
    # When the beat drops out and lands again later on, that's a chorus, and so is every other eight bars after it
    lost = lambda k: CHORUS[k % 10] if s.drops < 2 else k % 2 == 0
    spilt = bool(started and lost(scene) and s.drive > 0.3)
    bar = (ear.beats - s._began) % 32
    fray = started and not spilt and bar >= 28 and lost(scene + 1)  # the string is about to go
    uphill = spilt and (s.drops > 2 or scene % 10 > 7)
    st["glint"] = 1.0 if ear.snap else st["glint"] * np.exp(-beats / 0.35)
    canvas -= 0.16 * beats
    np.maximum(canvas, 0, out=canvas)
    canvas *= np.exp(-beats / (0.32 if spilt else 0.5 if fray else 0.95))
    shine = canvas  # what's drawn this frame, with the marbles themselves on top
    offs = np.arange(-4, 5)

    # --- one marble at a time
    if ear.beat and started and alive > 0.3 and not spilt and not fray and ear.beats % 4 == 0:
        st["count"] += 1
        for k in range(2):
            st["rolling"].append([0.0, k, (st["count"] + 2 * k) % 4])
    heads = []
    for m in st["rolling"]:
        m[0] += beats * (0.28 + 0.62 * ear.thump)
        leg = int(m[0])
        if leg < 4:
            e, on = st["ways"][m[1]][leg]
            q = (m[0] - leg) if on else 1 - (m[0] - leg)
            i = np.clip(int(q * BINS) + offs, 0, BINS - 1)
            canvas[e, i] = glass[m[2]]
            heads.append((e, i[3:6]))
    st["rolling"] = [m for m in st["rolling"] if m[0] < 4]

    # --- the lot
    if spilt:
        post = st["home"] // 4 == 1
        p, v = st["place"], st["speed"]
        if not st["was"]:
            p[post] = 1 + 0.9 * st["chance"][post]
            v[:] = np.where(post, 0, np.where(st["turn"] % 2 == 0, 0.55, -0.55) * (0.7 + 0.6 * st["chance"]))
        if ear.kick:  # every kick makes them hop
            v[post & (p < 0.25)] = (1.1 + 0.75 * st["chance"])[post & (p < 0.25)]
        if ear.snap:  # and every snare turns half of them round
            st["turn"] = (st["turn"] + 1) % len(p)
            v[~post & (st["turn"] % 2 == 0)] *= -1
        v[post] -= 1.7 * beats
        p += v * beats * (1.0 + 0.7 * ear.thump * ~post)
        down = post & (p < 0)
        p[down], v[down] = -p[down], np.abs(v[down]) * 0.55
        for edge_, sign in ((p < 0, 1), (p > 1, -1)):
            hit = ~post & edge_
            v[hit] = sign * np.abs(v[hit])
        p[~post] = np.clip(p[~post], 0, 1)
        shown = p < 1.02
        q = np.where(post & uphill, 1 - p, p)
        i = np.clip((q * BINS).astype(int)[:, None] + offs[1:-1], 0, BINS - 1)[shown]
        e = st["home"][shown][:, None]
        canvas[e, i] = glass[st["tint"][shown]][:, None]
        heads.append((e, i[:, 2:5]))
    st["was"] = spilt
    if heads:
        shine = canvas.copy()
        for e, i in heads:  # light caught in the glass, brighter on the snare
            shine[e, i] += (0.22 + 0.55 * st["glint"]) * c["cream"]
    rgb += shine.reshape(-1, 3)[st["spot"]] * (alive * (0.35 if fray else 1.0))

    # --- the pouch, front right and back left. It hangs down the post and swings out under the top rail
    st["swing"] = (st["swing"] + beats * (0.5 if spilt else 0.25)) % 1.0
    lean = 0.62 + (0.62 if spilt else 0.5) * np.sin(2 * np.pi * st["swing"])
    st["full"] += (h.level - st["full"]) * (1 - np.exp(-beats / 0.12))
    size = 0.50 + 0.38 * st["full"] + 0.06 * ear.thump
    x, y, z = st["xyz"].T
    for sx in (1, -1):
        px, py, pz = sx * (1.3 - 0.62 * np.sin(lean)), 1.3 - 0.62 * np.cos(lean), sx * 1.25
        far = np.sqrt(np.square(x - px) + np.square(y - py) + np.square(z - pz))
        near = z * sx > 0.6
        if spilt:  # only the empty skin
            bag = np.clip((0.12 - np.abs(far - size)) * 22, 0, 1)
        else:
            bag = np.clip((size - far) * 16, 0, 1)
        bag = bag * near * alive
        i = np.flatnonzero(bag > 0.01)
        rgb[i] *= (1 - bag[i])[:, None]
        heart = np.clip(1.1 - far[i] / size, 0, 1) * (0.2 + 0.9 * st["full"])
        rgb[i] += (bag[i] * (0.36 + 0.55 * st["full"]))[:, None] * c["chamois"] + (bag[i] * heart * 0.8)[:, None] * c["cream"]
        # The string, fraying before it goes
        cord = near & (at.x * sx > 0.9) & (at.up > 0.9)
        rgb[cord] += c["cream"] * (0.5 * alive * (1.0 if not fray else float(ear.thump)))

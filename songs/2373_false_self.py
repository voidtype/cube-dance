"""A squid and its false selves. A slim glassy shape jets round the front of the frame, one squirt a beat,
leaving a cold wake. When the clap lunges at it, it slips off and leaves a twin made of sepia ink hanging
there to be bitten. The singer is its skin: it glows and lengthens with her voice. Decoys pile up through
the build, then at the drop all of them burst into brown smoke together and the real one flares red. In
the drop it is a big red animal: it jets, splits into a mirrored pair, then clings to the roof and throws
its arms down the posts, with the bass opening red spots on the frame behind."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Atmosphere (Extended Mix)", "artist": "Kita Alexander, FISHER (OZ)", "bpm": 126, "seconds": 351}
SWATCHES = {"glass": "#8feee2", "wake": "#0f6f86", "ink": "#b0520f", "flare": "#ff1a0c", "eye": "#fff2e0"}
BINS = 256


def setup(cube):
    g = Place(cube)
    x, y = g.x, g.y
    side = np.stack((1 + x, 1 - y, 1 - x, 1 + y)).argmin(axis=0)
    # Once round the front face, 0 to 4: up the left, over, down the right, back along the floor
    q = np.choose(side, ((y + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - y) / 2, 3 + (1 - x) / 2)).clip(0, 3.999)
    rng = cube.rng
    spots = cube.xyz[rng.choice(cube.n, 26, replace=False)]
    near = np.linalg.norm(cube.xyz[:, None] - spots[None], axis=2)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": g, "q": q.astype(np.float32),
            "bin": (q * BINS / 4).astype(int), "back": ((1 - g.z) / 2).astype(np.float32),
            "spot": near.min(axis=1).astype(np.float32), "turn": (near.argmin(axis=1) % 2),
            "xyz": cube.xyz.astype(np.float32), "arm": np.abs(x).astype(np.float32),
            "wisp": (0.55 + 0.45 * np.sin(9 * g.x + 4 * g.y) * np.sin(7 * g.y - 5 * g.z + 2)).astype(np.float32),
            "wake": np.zeros(BINS, np.float32), "place": 0.4, "goal": 0.4, "way": 1, "fakes": [], "smoke": [],
            "puff": 0.0, "red": 0.0, "n": 0, "last": 9.0, "reach": 0.0}


def point(q, z):
    """Where a place on the ring is, in metres."""
    q = q % 4
    side, a = int(q), (q % 1) * 2.6 - 1.3
    x, y = ((-1.3, a), (a, 1.3), (1.3, -a), (-a, -1.3))[side]
    return np.array((x, y, z), np.float32)


def bang(m, at, size):
    """Smoke that starts at this place. The distances never change, so work them out once."""
    d = m["xyz"] - at
    m["smoke"].append([0.0, np.sqrt(np.einsum("ij,ij->i", d, d)), size])


def squid(q, back, at, way, long, deep):
    """Mantle, a pinched neck, then arms in stripes. ``at`` is the pointed end, leading."""
    gone = ((at - q) * way + 2) % 4 - 2
    part = gone / long
    mantle = np.clip(part * 9, 0, 1) * (part < 0.50)
    arms = (part > 0.58) * np.clip((1 - part) * 5, 0, 1) * ((part * 13) % 1.0 < 0.6) * 0.75
    width = deep * np.clip(part * 3.0, 0.15, 1)
    return (mantle + arms) * np.clip((width - back) * 14, 0, 1)


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g, q, back = m["hero"], m["at"], m["q"], m["back"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["fakes"].clear(), m["smoke"].clear()
        m["wake"][:] = 0
    alive = min(1.0, 3 * f.energy)
    storm, busy = s.storm if s.drops else 0.0, s.drive
    scene = (s.scene + s.drops - 1) % 3 if storm > 0.5 else 0
    m["red"] += ((storm > 0.5) - m["red"]) * (1 - np.exp(-dt / (0.03 if storm > 0.5 else 0.8)))
    red = m["red"]
    m["last"] += beats

    # --- it jets: a squirt, then a glide -----------------------------------------------
    if ear.beat:
        m["n"] += 1
        m["puff"] = 1.0
        if m["n"] % 16 == 0:
            m["way"] = -m["way"]
        m["goal"] += m["way"] * (1.0 if storm > 0.5 else 0.8 if busy > 0.5 else 0.3)
    m["puff"] *= np.exp(-dt / (0.35 * s.span))
    before = m["place"]
    m["place"] += (m["goal"] - m["place"]) * (1 - np.exp(-dt / (0.26 * s.span)))
    m["wake"] *= np.exp(-dt / (1.3 * s.span))
    lo, hi = sorted((before, m["place"]))
    m["wake"][np.arange(int(lo * BINS / 4), int(hi * BINS / 4) + 1)[:BINS] % BINS] = 1.0

    # --- a lunge, and a twin left hanging -------------------------------------------------
    if s.drop:
        for one in m["fakes"]:
            bang(m, point(one[0], one[1]), 1.5)
        for k in range(4):
            bang(m, point(k + 0.5, 1.3), 1.4)
        m["fakes"].clear()
    elif ear.snap and m["last"] > 0.8 and s.since > 1.5:
        m["last"] = 0.0
        if storm > 0.5 or busy > 0.75 and len(m["fakes"]) >= 3:  # one gets bitten
            if m["fakes"]:
                old = m["fakes"].pop(0)
                bang(m, point(old[0], old[1]), 1.2 if storm > 0.5 else 0.75)
        z = 1.3 if m["n"] // 2 % 3 else -1.3
        twin = squid(q, back if z > 0 else 1 - back, before, m["way"], 0.72, 0.30) * m["wisp"]
        m["fakes"].append([before, z, 0.0, twin])
        m["fakes"] = m["fakes"][-8:]
    m["smoke"] = [one for one in m["smoke"][-9:] if one[0] < (6 if one[2] > 1.3 else 3.5)]
    ink = np.zeros(f.cube.n, np.float32)
    for one in m["fakes"]:
        one[2] += beats
        ink = np.maximum(ink, one[3] * (min(1.0, one[2] * 3) * max(0.45, np.exp(-one[2] / 9))))
    cloud = np.zeros_like(ink)
    for one in m["smoke"]:
        one[0] += beats
        far = one[1]
        size = one[2] * (1 - np.exp(-one[0] / 0.45))
        puff = np.clip((size * (0.65 + 0.5 * m["wisp"]) - far) * 6, 0, 1) * np.exp(-one[0] / (2.4 if one[2] > 1.3 else 1.4))
        cloud = np.maximum(cloud, puff * (0.35 + 0.65 * np.clip(far / max(size, 0.05), 0, 1)))

    # --- the animal itself -------------------------------------------------------------------
    voice = h.level * h.shine
    long = 0.85 + 0.45 * voice - 0.15 * m["puff"] + 0.65 * red
    deep = 0.16 + 0.12 * voice + (0.50 + 0.25 * m["puff"]) * red
    if scene == 2:  # clinging to the roof, arms down the posts
        m["reach"] += (min(1.0, 0.35 + 0.4 * m["puff"] + 0.5 * ear.rumble) - m["reach"]) * (1 - np.exp(-dt / 0.06))
        top = g.y > 0.78
        body = top * np.clip((0.30 + 0.70 * m["reach"] - m["arm"] - 0.5 * back) * 10, 0, 1)
        curl = m["reach"] * (1 + 0.12 * np.sin(6 * g.z + 4 * g.x + m["place"] * 2))
        down = (1 - g.y) / 2
        arms = ~top * (m["arm"] > 0.75) * (g.y > -0.98) * np.clip((curl - down) * 12, 0, 1) * ((down * 8 - m["place"]) % 1.0 < 0.62)
        body = np.maximum(body, arms * np.where(back < 0.5, 1.0, 0.5))
    else:
        body = squid(q, back, m["place"], m["way"], long, deep)
        if scene == 1:  # the pair: its mirror image jets the other way
            body = np.maximum(body, squid((3 - q) % 4, back, m["place"], m["way"], long, deep))
    lead = np.abs((m["place"] - m["way"] * 0.16 - q + 2) % 4 - 2) < 0.045
    eye = lead * (back < 0.12) * (scene != 2)

    wake = m["wake"][m["bin"]] ** 1.5 * np.clip((0.22 + 0.25 * red - back) * 10, 0, 1)
    spots = np.clip((0.05 + 0.50 * ear.rumble * (0.7 + 0.3 * m["puff"]) - m["spot"]) * 14, 0, 1)
    spots *= (m["turn"] == m["n"] % 2) * storm * (body < 0.2)

    world = c["ink"] * ((ink * 0.85 + cloud * 1.35) * (1 - 0.8 * np.clip(body, 0, 1)))[:, None]
    world += (c["wake"] * (1 - red) + c["flare"] * 0.45 * red) * (wake * (0.35 + 0.65 * busy))[:, None]
    world += c["flare"] * (spots * 0.9)[:, None]
    if s.togo < 4 and s.since > 8:  # it holds still and pales before the drop
        alive *= 0.6
    rgb += world * (alive * s.light)
    skin = c["glass"] * (1 - red) * (0.45 + 0.35 * m["puff"] + 0.45 * voice) + c["flare"] * red * (1.0 + 0.35 * m["puff"])
    shown = alive * max(s.hero_light, 0.25 * (s.togo > 1))
    rgb += skin * (body * shown)[:, None]
    rgb += c["eye"] * (eye * shown * (0.6 + 0.5 * voice))[:, None]

"""Making life in a glass loop, 1952.

The front of the frame is a glass pipe with a flask low on the left and another high on the right.
Water simmers in the low one under a hard flat surface, a puff of steam goes up the left post on every
kick and over the top, the snare snaps a violet spark in the high flask, and drops fall down the right
post and run home along the floor, round and round. The water starts clear. Each lap leaves it pinker,
then the brown of strong tea.

The drop stops the sparks. In the dark soup something yellow-green bumps the glass on the kick, and
splits in two on the snare. Every eight bars there are twice as many, until a whole string of them
turns round the frame, doubling and closing up again. By the second drop the soup is a green pond and
they start as four. In a quiet stretch the last one sleeps in the low flask.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Life - KOAN Sound Remix", "artist": "Opiuo/Gift Of Gab/Syreneiscreamy", "bpm": 178, "seconds": 277}
SWATCHES = {"clear": "#6fb8f0", "pink": "#ff4f86", "tea": "#a33c05", "spark": "#b79bff", "cell": "#a6ff00",
            "yolk": "#fff27a", "pond": "#00634a"}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    # Place round the front, clockwise: 0 low left, 1 high left, 2 high right, 3 low right
    turn = ((-0.75 * np.pi - np.arctan2(y, x)) % (2 * np.pi)) / (np.pi / 2)
    leg = np.floor(turn)
    p = leg + 0.5 + 0.5 * np.tan((turn - leg - 0.5) * np.pi / 2)
    rng = cube.rng
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "ring": (np.arange(1024) / 256).astype(np.float32),
            "at_ring": (p % 4 * 256).astype(int) % 1024,
            "depth": np.where(z > 0.9, 1.0, np.where(z > -0.9, 0.5, 0.35)).astype(np.float32),
            "bulk": np.where(z > 0.9, 1.0, np.where(z > -0.9, 1.6, 1.8)).astype(np.float32),
            "low": np.hypot(x + 1.05, y + 1.05), "high": np.hypot(x - 1.05, y - 1.05),
            "bit": (np.floor(p * 14).astype(int) + 60 * (np.floor(z * 3).astype(int) + 5)) % 512,
            "rng": rng, "jag": rng.random(512).astype(np.float32),
            "puffs": [], "drips": [], "day": 0.0, "clock": 0.0, "soup": 0.0, "flow": 0.0, "spark": 0.0, "push": 0.0,
            "at": 0.4, "to": 0.4, "part": 0.0, "apart": 0.0, "hit": 9.0, "hit_at": 0.4, "way": 1, "drop_no": 0}


def away(p, q, lap=4.0):
    """How far round the loop from the nearest of several evenly spaced places."""
    return np.abs((p - q + lap / 2) % lap - lap / 2)


def spot(p):
    """The middle of the pipe at a place on the loop, in metres."""
    p = np.asarray(p) % 4
    k = 1.15 * (2 * (p % 1) - 1)
    leg = p.astype(int)
    one = np.full_like(k, 1.15)
    return np.choose(leg, (-one, k, one, -k)), np.choose(leg, (k, one, -k, -one))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    y, p, on_ring, depth = st["y"], st["ring"], st["at_ring"], st["depth"]
    if f.discontinuity:
        st["puffs"].clear(), st["drips"].clear()
        st.update(day=0.0, soup=0.0, spark=0.0, push=0.0, hit=9.0, clock=0.0)
    playing = s.drive > 0.45
    if s.drop:
        st.update(soup=1.0, clock=0.0, part=0.0, apart=0.0, day=3.0)
    st["clock"] += beats
    st["day"] += beats / 80
    alive = bool(s.drops) and playing or s.since < 16
    st["soup"] += (alive - st["soup"]) * (1 - np.exp(-beats / (0.3 if alive else 3.0)))
    soup = st["soup"]
    st["push"] = 1.0 if ear.kick else st["push"] * np.exp(-beats / 0.55)
    st["spark"] = 1.0 if ear.snap else st["spark"] * np.exp(-beats / 0.40)
    st["flow"] += beats * (0.10 + 0.30 * h.level + 0.30 * st["push"]) * (1.0 if playing else 0.6)
    build = float(np.clip((s.togo - 0.5) / 12, 0, 1))
    burst = float(np.exp(-s.since / 5.0)) if s.since < 16 else 0.0
    day = min(2.0, st["day"])
    water = c["clear"] + (c["pink"] - c["clear"]) * min(1.0, day) if day < 1 else c["pink"] + (c["tea"] - c["pink"]) * (day - 1)

    if soup < 0.98:
        glass = (1 - soup) * (0.15 + 0.85 * build)
        depth = np.where(depth > 0.9, depth, 0.55 * depth)  # the loop is on the front, its shadow behind
        # --- water in the low flask, with a hard flat top that bounces
        top = -0.72 + 0.10 * np.sin(2 * np.pi * st["flow"]) + 0.28 * st["push"] * playing
        flask = np.clip((0.95 + 0.15 * st["push"] - st["low"]) * 20, 0, 1)
        simmer = np.sin(11 * st["x"] + 8 * st["z"] + 5 * st["flow"]) * np.sin(10 * y - 14 * st["flow"]) > 0.25
        wet = flask * (y < top) * (0.40 + 0.5 * simmer)
        # --- what runs round: thick slugs of water while the drums play
        slug = np.zeros_like(p)
        if playing and (s.opened > 24 or s.drops):  # the first laps are only steam and drips
            band = (p * 1.5 - 1.5 * st["flow"]) % 1.0
            slug = np.clip((band - 0.70 + 0.16 * h.level) * 25, 0, 1) * np.clip((1 - band) * 25, 0, 1) * (0.30 + 0.45 * st["push"])
        # --- steam up and over, drops down the cold leg and home
        if ear.kick or not playing and ear.beat and ear.beats % 4 == 0:
            st["puffs"] = st["puffs"][-5:] + [0.35]
        if ear.snap or not playing and ear.beat and ear.beats % 4 == 2:
            st["drips"] = st["drips"][-5:] + [2.1]
        st["puffs"] = [q + beats * 0.38 for q in st["puffs"] if q < 2.0]
        st["drips"] = [q + beats * (0.15 + 0.55 * min(1.0, q - 2.05)) for q in st["drips"] if q < 3.9]
        steam = np.zeros_like(p)
        for q in st["puffs"]:
            wide = 0.10 + 0.12 * (q - 0.35)
            steam = np.maximum(steam, np.clip((wide - np.abs(p - q)) * 20, 0, 1) * (0.85 - 0.25 * q))
        for q in st["drips"]:
            slug = np.maximum(slug, np.clip((0.07 - np.abs(p - q)) * 30, 0, 1))
        rgb += water * (np.maximum(wet, slug[on_ring]) * depth * glass)[:, None]
        rgb += c["clear"] * (steam[on_ring] * depth * glass * 0.6)[:, None]
        # --- the spark in the high flask, a new crooked shape each time
        if ear.snap:
            st["jag"] = rng.random(512).astype(np.float32)
        reach = 0.75 + (0.9 * playing + 0.2) * st["spark"]
        rim = np.clip(1.4 - np.abs(st["high"] - 0.72) * 14, 0, 1) * 0.35
        bolt = (st["jag"][st["bit"]] > 0.60) * np.clip((reach - st["high"]) * 12, 0, 1) * st["spark"]
        rgb += c["spark"] * ((rim + 1.1 * bolt) * depth * glass)[:, None]
        if s.drops:  # the last one, asleep in the low flask
            asleep = np.clip((0.34 + 0.05 * np.sin(np.pi * st["clock"] / 8) - st["low"]) * 20, 0, 1)
            rgb *= (1 - asleep)[:, None]
            rgb += c["cell"] * (asleep * 0.8 * glass)[:, None]

    if soup > 0.02:
        on = soup * (0.15 + 0.85 * build) * st["depth"]
        scene = (int(st["clock"] // 32) + 2 * max(0, s.drops - 1)) % 4
        later = min(1.0, max(0, s.drops - 1))
        murk = c["tea"] + (c["pond"] - c["tea"]) * later
        slow = np.sin(2.6 * y + 1.8 * st["x"] + 2 * st["z"] + 1.5 * st["flow"] + 1.6 * np.sin(2 * y - 0.8 * st["flow"]))
        rgb += murk * ((slow > 0.68 - 0.3 * h.level - 0.6 * burst) * (0.28 + 0.30 * ear.rumble + 0.3 * burst) * on * (0.4 + 0.6 * (st["depth"] > 0.9)))[:, None]
        # --- bump on the kick, split on the snare
        if ear.kick:
            if rng.random() < 0.3:
                st["way"] = -st["way"]
            st["hit_at"], st["hit"] = st["to"], 0.0
            st["to"] = st["to"] + st["way"] * (0.45 + 0.4 * rng.random())
            st["part"] = 0.0
        if ear.snap:
            st["part"] = 1.0
        st["at"] += (st["to"] - st["at"]) * (1 - np.exp(-beats / 0.30))
        st["apart"] += (st["part"] - st["apart"]) * (1 - np.exp(-beats / 0.16))
        st["hit"] += beats
        many = (1, 2, 4, 6)[scene]
        size = (0.80, 0.62, 0.44, 0.34)[scene] * (1 - 0.12 * st["apart"])
        size += 0.10 * h.level + 0.14 * st["push"] * (scene < 2) + 0.25 * burst
        half = st["apart"] * (0.95 / many if many > 1 else 0.60)
        if many < 3:  # real circles while they're big
            base = st["at"] + 4 * np.arange(many) / many
            cx, cy = spot(np.concatenate((base - half, base + half)))
            gap = np.sqrt(np.minimum.reduce([(st["x"] - float(a)) ** 2 + (y - float(b)) ** 2 for a, b in zip(cx, cy)])) / size
        else:
            lap = 4 / many
            gap = (np.minimum(away(p, st["at"] - half, lap), away(p, st["at"] + half, lap)) * 2.3 / size)[on_ring]
        body = np.clip((1 - gap) * 14, 0, 1)
        skin = body * np.clip((gap - 0.74) * 14, 0, 1)
        yolk = np.clip((0.36 - gap) * 14, 0, 1)
        rgb *= (1 - body)[:, None]
        near = on * st["bulk"]
        rgb += c["cell"] * ((0.50 * body + 0.50 * skin) * (1 - yolk) * near)[:, None]
        rgb += c["yolk"] * (yolk * near)[:, None]
        # --- the glass rings where it was hit
        ring = np.abs(away(p, st["hit_at"], 4 / min(many, 2)) - 0.25 - 0.9 * st["hit"])
        ring = np.clip((0.07 - ring) * 30, 0, 1)[on_ring] * np.exp(-1.6 * st["hit"])
        rgb += c["clear"] * (ring * (1 - body) * on)[:, None]
    rgb *= s.light * min(1.0, 0.5 + 2 * f.energy)

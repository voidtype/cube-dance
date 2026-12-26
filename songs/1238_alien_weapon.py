"""A weapon with no trigger we'd recognise. Seven splinters of ultraviolet glass hang inside the cube without touching,
each cutting the frame at its own angle and slowly turning. Every note catches one and nudges it round. As the drop comes
one more swings into line each bar until all seven are parallel, and a cold lime light collects in the two corners they
point at.

The drop doesn't fire a beam, it fires a gap: a ruler-straight hole of pure black punched corner to corner, its rim
boiling lime and cooling to ultraviolet. The bass prises it open, kicks swell the rim and each snare fires it across the
other diagonal. Later the gap spins like a blade and snares reverse it, the splinters stream past as a volley, or two
gaps scissor through each other. Each drop begins with a different one."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Alien Weapon", "artist": "Au5", "bpm": 145.0, "seconds": 296}
SWATCHES = {"uv": "#5a10ff", "glass": "#b48cff", "lime": "#a8ff14", "cold": "#ecffc0"}
SHARDS = 7
AIM = np.pi / 4  # corner to corner
ORDERS = ((0, 1, 2, 3), (3, 2, 0, 1), (1, 3, 2, 0))


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    return {"hero": Hero("lead", 320, 1100), "bass": Hero("bass", 45, 260), "score": Score(),
            "x": x, "y": y, "z": z, "deep": (0.24 + 0.76 * np.clip((z + 1.3) / 2.6, 0, 1)).astype(np.float32),
            "angle": np.linspace(-1.3, 1.5, SHARDS)[rng.permutation(SHARDS)], "rest": np.linspace(-0.8, 0.8, SHARDS),
            "lined": (np.arange(SHARDS) - 3) * 0.44, "tilt": rng.uniform(-0.3, 0.3, SHARDS),
            "turn": rng.choice([-1.0, 1.0], SHARDS) * rng.uniform(0.03, 0.07, SHARDS), "queue": rng.permutation(SHARDS),
            "line": np.zeros(SHARDS), "flash": np.zeros(SHARDS), "next": 0, "last": 9.0,
            "aim": AIM, "goal": AIM, "spin": 1.0, "march": 0.0, "boil": 0.0, "wob": 0.0, "kick": 0.0, "snap": 0.0, "loud": 0.0, "full": False}


def shards(st, c, bright, fat):
    """Seven tapering sheets of glass, lit where the frame cuts them. Returns light for every LED."""
    line = st["line"]
    turn = (st["angle"] - AIM + np.pi / 2) % np.pi - np.pi / 2  # the short way round to the aim
    angle = AIM + turn * (1 - line)
    off = st["rest"] + (st["lined"] - st["rest"]) * line
    sin, cos = np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)
    x, y, z = st["x"], st["y"], st["z"]
    violet, pale = np.zeros(len(x), np.float32), np.zeros(len(x), np.float32)
    for i in range(SHARDS):
        gap = np.abs(cos[i] * y - sin[i] * x + float(st["tilt"][i] * (1 - line[i])) * z - float(off[i]))
        depth = 0.15 * fat * (1.15 - np.abs(cos[i] * x + sin[i] * y) / 2.4) - gap  # metres inside the glass
        body = np.minimum(np.maximum(depth / 0.015, 0), 1)
        heat = float(st["flash"][i])
        glow = (0.42 + 0.25 * float(line[i]) + 0.5 * heat) * bright
        white = min(1.0, 0.75 * heat)
        violet += body * (glow * (1 - white))
        pale += body * (glow * white) + (body * (depth < 0.03)) * (0.35 * glow)
    return np.stack((violet, pale), 1) @ np.stack((c["uv"], c["glass"]))


def rim(st, c, gap, wide, power):
    """Boiling light on the lips of a hole. ``gap`` is metres from its edge, negative inside, where nothing is lit."""
    x, y, z, t = st["x"], st["y"], st["z"], st["boil"]
    out = np.maximum(gap, 0)
    bubbles = np.sin(9 * x + 5 * z + 1.7 * t) * np.sin(8 * y - 6 * z - 1.3 * t)
    hot = np.clip(1.25 - out / (wide * (1 + 0.35 * bubbles)), 0, 1)
    lip = np.clip(1 - out / 0.07, 0, 1)
    cool = np.clip(1.2 - out / (1.5 * wide), 0, 1) * (1 - hot)
    lit = (gap > 0) * np.float32(power)
    parts = np.stack((hot * lit, cool * lit * 0.55, lip * lit * 0.6), 1)
    return parts @ np.stack((c["lime"], c["uv"], c["cold"]))


def across(st, angle):
    """How far each light is from a straight line through the middle of the front, in metres."""
    return np.abs(np.float32(np.cos(angle)) * st["y"] - np.float32(np.sin(angle)) * st["x"])


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["line"][:] = st["flash"][:] = 0.0
        st.update(aim=AIM, goal=AIM, last=9.0, kick=0.0, snap=0.0, wob=0.0, loud=0.0, full=False)
    st["last"] += beats
    st["boil"] = (st["boil"] + beats * 2.2) % (200 * np.pi)
    st["wob"] += (bass.level * bass.on - st["wob"]) * (1 - np.exp(-beats / 0.10))
    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.40)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    alive = min(1.0, 3 * f.energy)
    # Its verses hit as hard as its choruses, so go by how loud it is as well
    wave = f.audio.wave
    now = f.energy if wave is None or len(wave) < 64 else float(np.sqrt(np.square(wave).mean())) / h.loudest
    st["loud"] += (min(now, 1.5) - st["loud"]) * (1 - np.exp(-beats / (1.2 if now > st["loud"] else 4)))
    st["full"] = st["loud"] > (0.40 if st["full"] else 0.50)
    storm = s.storm > 0.5 or s.drops > 0 and (s.drive > 0.6 or st["full"])
    wob, kick = float(st["wob"]), float(st["kick"])

    if s.drop:
        st["aim"] = st["goal"] = AIM
        st["march"] = 0.0
    if storm:
        scene = ORDERS[(s.drops - 1) % 3 if s.drops else 0][s.scene % 4]
        if ear.snap and not s.drop and st["last"] > 0.8:
            st["last"] = 0.0
            st["goal"] = -AIM if st["goal"] > 0 else AIM
            st["spin"] = -st["spin"]
        # A new drop punches through from a point and stays wide for a bar
        fresh = float(np.exp(-s.since / 6.0))
        punch = min(1.0, 0.15 + s.since / 0.35)
        hole = (0.13 + 0.30 * wob + 0.10 * fresh) * punch
        wide = 0.32 + 0.20 * kick + 0.60 * fresh
        power = alive * (0.78 + 0.22 * max(kick, float(st["snap"]), fresh))
        if s.togo < 9:  # another drop is coming: it closes up
            power *= min(1.0, max(0.15, s.togo / 9))
            wide *= min(1.0, max(0.25, s.togo / 9))
        if scene == 0:
            st["aim"] += (st["goal"] - st["aim"]) * (1 - np.exp(-beats / 0.09))
            light = rim(st, c, across(st, st["aim"]) - hole, wide, power)
        elif scene == 1:
            st["aim"] += st["spin"] * beats * (0.35 + 1.3 * wob)
            light = rim(st, c, across(st, st["aim"]) - hole, wide, power)
        elif scene == 2:
            # The volley: splinters streaming past in parallel, each with one lime edge
            st["march"] += beats * (0.25 + 1.1 * kick)
            way = np.float32(np.cos(st["goal"])) * st["y"] - np.float32(np.sin(st["goal"])) * st["x"]
            place = (way / 0.95 + st["march"] + 0.12 * st["z"]) % 1
            size = 0.28 + 0.20 * wob
            body = (place < size) * power
            lead = np.clip((place - size + 0.17) / 0.05, 0, 1) * body
            light = c["uv"] * (body * (0.55 + 0.35 * st["snap"]))[:, None] + c["lime"] * (lead * 0.95)[:, None]
        else:
            open_ = AIM + 0.55 * (wob - 0.4) * np.sign(st["spin"])
            gap = np.minimum(across(st, open_), across(st, -open_)) - hole * 0.8
            light = rim(st, c, gap, wide * 0.8, power)
        st["line"] *= np.exp(-beats / 2.0)
        rgb += light * st["deep"][:, None]
        rgb *= max(0.10, s.light)
    else:
        busy = float(np.clip(s.drive * 2 - 0.6, 0, 1))
        hit = h.note or ear.snap and busy > 0.3
        if hit and st["last"] > 0.45:
            i = st["next"] = (st["next"] + 3) % SHARDS
            st["flash"][i], st["last"] = 1.0, 0.0
            st["angle"][i] += 5 * st["turn"][i]
        st["flash"] *= np.exp(-beats / 0.9)
        st["angle"] += st["turn"] * beats * (1 + busy)
        ready = np.clip((32 - s.togo) / 4, 0, SHARDS) if s.togo < 90 else 0.0  # one more each bar
        goal = np.zeros(SHARDS)
        goal[st["queue"][:int(ready)]] = 1.0
        st["line"] += (goal - st["line"]) * (1 - np.exp(-beats / 0.6))
        st["aim"] = st["goal"] = AIM
        fat = 1 + 0.30 * kick * busy + 0.2 * wob
        rgb += shards(st, c, alive * s.light, float(fat))
        # What it's charging: lime in the two corners the splinters point at, tighter and hotter
        charge = ready / SHARDS
        if charge > 0:
            d = across(st, AIM)
            pool = np.clip(1.3 - d / (0.12 + 0.30 * charge * s.light), 0, 1) * charge
            dim = max(s.hero_light, 0.35)
            rgb += c["lime"] * (pool * (0.55 + 0.35 * h.level * h.on) * dim * alive)[:, None]
        rgb *= st["deep"][:, None]
    np.clip(rgb, 0, 1, out=rgb)

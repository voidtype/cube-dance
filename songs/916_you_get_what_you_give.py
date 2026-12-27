"""A shopping mall on a Saturday, and a pet shop with its door left open.

Verses: an escalator of hard-sided steps rolls up the front left post and down the front right one, in
bland cream and mint. A second one runs the other way at the back. The kick makes the steps fatter, the
snare rattles the handrails that run front to back, and each sung syllable is a shopper: one bright
block riding the steps up.

Chorus: the shutter flies up and tangerine and sky-blue animals bolt out the wrong way. They
scramble, then run as two packs that collide, then pour from the back of the shop towards the crowd,
then bounce up and down the posts. Every syllable lets another one jump.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "You Get What You Give", "artist": "New Radicals", "bpm": 113.91, "seconds": 302}
SWATCHES = {"cream": "#ffd9a0", "mint": "#6fffb8", "tangerine": "#ff5a00", "sky": "#1f9dff", "shopper": "#fff4dc"}
PETS = 12


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    # Once round a face, 0-4: up the left post, over the top, down the right post, back along the floor
    side = np.abs(x) >= np.abs(y)
    lap = np.where(side, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                   np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)).astype(np.float32)
    front, back = at.z > 0.7, at.z < -0.7
    rng = cube.rng
    fi, bi, ri = np.flatnonzero(front), np.flatnonzero(back), np.flatnonzero(~front & ~back)
    return {
        "level_f": lap[fi] % 2 > 1, "level_b": lap[bi] % 2 > 1, "up_f": lap[fi] < 2, "up_b": lap[bi] < 2,
        "yf": y[fi], "west": x[fi] < 0, "rz": at.z[ri], "left": x[ri] < 0,
        "quarter": (x[ri] < 0) * 2 + (y[ri] < 0), "corner": np.abs((lap[fi] + 0.5) % 1.0 - 0.5),
        "odd": (lap[fi] + 0.5) // 1 % 2 == 0,
        "post_f": np.where(np.abs(x[fi]) > 0.7, x[fi] > 0, 9), "post_b": np.where(np.abs(x[bi]) > 0.7, x[bi] > 0, 9),
        "hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "lap": lap,
        "front": np.flatnonzero(front), "back": np.flatnonzero(back), "rails": np.flatnonzero(~front & ~back),
        "belt": 0.0, "fat": 0.0, "clack": 0.0, "shop": [], "run": 0.0, "hop": np.zeros(PETS), "next": 0,
        "pets": rng.random(PETS) * 4, "pace": 0.65 + 0.7 * rng.random(PETS), "pack": 0.0, "bounce": 0.0, "beat": 9.0, "sure": 0.0,
    }


def blocks(lap, at, size, round_=4.0):
    """How much of a hard-sided block at ``at`` covers each light on the lap."""
    gap = np.abs(lap - float(at) % round_)
    gap = np.minimum(gap, round_ - gap)
    return np.clip((float(size) - gap) * 33 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shop"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    song = f.track if f.track and f.track.phrase else None
    sure = bool(s.drops and song and song.phrase.kind == "chorus" and f.energy > 0.2)   # a chorus that thins out is still one
    st["sure"] += (sure - st["sure"]) * (1 - float(np.exp(-beats / 0.3)))
    wild = max(float(np.clip((storm - 0.45) / 0.3, 0, 1)), min(1.0, 1.02 * st["sure"]))
    scene = s.scene % 4 if wild > 0 else 0
    front, back, rails, lap = st["front"], st["back"], st["rails"], st["lap"]
    st["beat"] = 0.0 if ear.beat else st["beat"] + beats
    st["fat"] = max(st["fat"] * np.exp(-beats / 0.35), float(ear.kick or ear.beat) * drive)
    st["clack"] = max(st["clack"] * np.exp(-beats / 0.35), float(ear.snap) * drive)
    st["hop"] *= np.exp(-beats / 0.5)
    st["belt"] += way * beats * (0.10 + 0.14 * drive + 0.25 * st["fat"])
    st["run"] = way * beats * (0.30 + 0.9 * np.exp(-st["beat"] / 0.4))
    st["pets"] = (st["pets"] - st["run"] * st["pace"]) % 4
    st["pack"] += st["run"] * 0.8
    st["bounce"] += way * beats

    # --- the escalators ---------------------------------------------------------------
    narrow = 1.0 if s.togo > 4 or wild > 0.5 else 0.45   # thins out just before the door opens
    duty = (0.22 + 0.24 * st["fat"]) * narrow * (1 - 0.45 * wild)
    start = min(1.0, s.opened / 16) if not s.drops else 1.0
    for idx, turn, power in ((front, 1, 1.0), (back, -1, 0.55)):
        u = lap[idx]
        phase = ((u - float(turn * st["belt"])) * 3) % 1.0
        step = np.clip((float(duty) / 2 - np.abs(phase - 0.5)) * 16 + 0.5, 0, 1)
        step *= np.where(st["level_" + ("f" if turn > 0 else "b")], (0.15 + 0.85 * start) * narrow, 1.0).astype(np.float32)
        step *= float(power * alive * (0.42 + 0.33 * st["fat"]) * (1 - (0.45 if turn > 0 else 1.0) * wild))
        up = st["up_f"] if turn > 0 else ~st["up_b"]
        rgb[idx] = np.where(up[:, None], c["cream"], c["mint"]) * step[:, None]

    # The handrails, front to back: rattled by the snare
    z, left = st["rz"], st["left"]
    if st["clack"] > 0.04:
        teeth = ((z * 2.5 + np.where(left, 1, -1) * st["belt"] * 4) % 1.0) < 0.5
        rgb[rails] = np.where(left[:, None], c["mint"], c["cream"]) * (teeth * float(st["clack"] * alive * narrow * 0.75))[:, None]

    # --- the pet shop -------------------------------------------------------------------
    if wild > 0.01:
        # how much of each light is under a tangerine animal, and under a sky-blue one
        uf, ub = lap[front], lap[back]
        warm, cold = np.zeros(len(front), np.float32), np.zeros(len(front), np.float32)
        warm_b, cold_b = np.zeros(len(back), np.float32), np.zeros(len(back), np.float32)
        size = 0.085 + 0.05 * st["fat"] + 0.03 * ear.rumble
        if scene in (0, 1):
            if scene == 0:
                where = st["pets"]
            else:   # two packs, nose to tail, that meet twice a lap
                rank = np.arange(PETS) // 2 % 4 * 0.26
                where = np.where(np.arange(PETS) % 2 == 0, st["pack"] - rank, -st["pack"] + rank) % 4
            for i in range(PETS):
                near = i < 8
                pot = (warm if i % 2 == 0 else cold) if near else (warm_b if i % 2 == 0 else cold_b)
                np.maximum(pot, blocks(uf if near else ub, where[i], size * (1 + 0.8 * st["hop"][i])), out=pot)
        elif scene == 2:   # out of the back of the shop, straight at the crowd, bursting on the front corners
            pos = (z + 1) / 2 - float(st["bounce"]) - st["quarter"] * 0.25
            lit = ((pos % 0.5) < 0.22) * float(wild * alive * 0.95)
            rgb[rails] = np.where((st["quarter"] % 3 == 0)[:, None], c["tangerine"], c["sky"]) * lit[:, None].astype(np.float32)
            reach = 0.10 + 0.40 * float(np.clip(st["beat"] / 0.7, 0, 1))
            splash = ((st["corner"] < reach) & (st["corner"] > reach - 0.22)).astype(np.float32)
            warm, cold = splash * st["odd"], splash * ~st["odd"]
        else:   # up and down the posts like puppies at a gate
            for k in range(4):
                leap = abs(np.sin(np.pi * (st["bounce"] / 2 + 0.25 * k)))
                high, tall = float(-0.82 + 1.6 * leap), float(0.22 + 0.06 * st["fat"])
                for idx, post, a, b in ((front, st["post_f"], warm, cold), (back, st["post_b"], warm_b, cold_b)):
                    pet = (post == k % 2) & (np.abs(g.y[idx] - high) < tall)
                    pot = a if k in (0, 3) else b
                    pot[pet] = 1.0
            ends = st["level_f"] & (((uf * 4 + float(st["belt"]) * 6) % 1.0) < 0.5)
            bark = float(0.15 + 0.85 * st["clack"])
            warm, cold = np.maximum(warm, ends * ~st["up_f"] * bark), np.maximum(cold, ends * st["up_f"] * bark)
        if s.since < 6:   # the shutter goes up, slat by slat, and shows the lights inside
            y, door = st["yf"], -1.1 + 2.3 * min(1.0, s.since)
            slats = ((((y * 5 - 3 * s.since) % 1.0 < 0.72) & (y < door)) | (np.abs(y - door) < 0.09)) * min(1.0, (6 - s.since) / 3)
            west = st["west"]
            warm, cold = np.maximum(warm, slats * west), np.maximum(cold, slats * ~west)
        for idx, a, b, power in ((front, warm, cold, 1.0), (back, warm_b, cold_b, 0.6)):
            b = np.minimum(b, 1 - a)   # tangerine in front, so the colours stay clean
            power = float(1.2 * power * wild * alive)
            here = rgb[idx] * (1 - wild * (a + b))[:, None]
            rgb[idx] = here + a[:, None] * (c["tangerine"] * power) + b[:, None] * (c["sky"] * power)
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the singer: a shopper for every syllable, riding up while the note is held -------
    if h.note:
        st["next"] += 1
        st["hop"][st["next"] % PETS] = 1.0
        st["shop"] = st["shop"][-3:] + [[0.0, (st["next"] * 0.75 + 0.35) % 2, st["next"]]]
    u = lap[front]
    for k, one in enumerate(st["shop"]):
        newest = k == len(st["shop"]) - 1
        one[0] += 0.0 if newest and h.on else beats
        one[1] += way * beats * 0.35
        glow = np.exp(-one[0] / 0.45) * alive * s.hero_light
        if glow < 0.03:
            continue
        size = 0.09 + 0.06 * h.level * newest
        lit = blocks(u, one[1], size) * float(glow)
        tone = c["shopper"] if wild < 0.5 else c["shopper"] * 0.6 + (c["tangerine"] if one[2] % 2 else c["sky"]) * 0.4
        rgb[front] = rgb[front] * (1 - lit)[:, None] + tone * (lit * 1.1)[:, None]

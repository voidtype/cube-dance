"""Words that won't come up, and then they do.

The front left post is a throat. A warm rose lump sits low in it and climbs through each verse, slower
and brighter, trembles just under the top and is swallowed: it slides all the way down and the post goes
cold lilac. Every syllable gets a little way along the front and dies there. A patient teal light waits
in the far top corner. At the drop it gets out: a huge soft coral bubble swells from the top of the
throat, a size bigger with each chopped chord and wobbling on it, until it touches the teal and bursts
into rings. The throat is empty. Later there are two bubbles that kiss in the middle, then a froth of
small ones, then one that breathes round the whole front.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Say It", "artist": "Flume, Tove Lo", "bpm": 150.0, "seconds": 262}
SWATCHES = {"rose": "#ff3d6a", "coral": "#ff6a4a", "lilac": "#7a5cff", "teal": "#00e0c0", "milk": "#ffd9cf"}

H = 1.3
THROAT, WAITING = np.array([-H, H, H], np.float32), np.array([H, H, H], np.float32)
ROUND = 8.0  # beats for a bubble to swell and burst


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    foam = np.stack((rng.uniform(-1.3, 1.3, 7), np.zeros(7), np.where(np.arange(7) < 5, 1.2, -1.2)), 1)
    foam[:, 0] = np.where(np.arange(7) % 3 == 0, -1.2, np.where(np.arange(7) % 3 == 1, 1.2, foam[:, 0]))
    return {
        "voice": Hero("voice", 300, 1400), "chop": Hero("stab", 300, 2000), "score": Score(),
        "x": x, "y": y, "z": z, "front": np.clip((z - 0.9) * 8, 0, 1),
        "throat": np.clip((0.36 - np.maximum(np.abs(x + H), np.abs(z - H))) * 12, 0, 1),
        "posts": np.clip((0.36 - np.maximum(np.abs(np.abs(x) - H), np.abs(np.abs(z) - H))) * 12, 0, 1),
        "wait_gap": np.sqrt((x - H) ** 2 + (y - H) ** 2 + (z - H) ** 2),
        "foam": foam, "foam_at": np.linspace(0, 1, 7, endpoint=False), "foam_size": rng.uniform(0.55, 0.80, 7),
        "t": 0.0, "climb": 0.0, "size": 0.0, "wobble": 0.0, "spin": 0.0, "word": [], "side": 0,
        "kick": 9.0, "clap": 9.0, "burst": 9.0, "last": 0.0, "low": 0.0,
    }


def bubble(st, centre, r, wobble, turn):
    """Metres to the skin of a soft bubble, negative inside. It wobbles as seen from the front."""
    x, y, z = st["x"] - float(centre[0]), st["y"] - float(centre[1]), st["z"] - float(centre[2])
    far = np.sqrt(x * x + y * y + 0.5 * z * z)
    if not wobble:
        return far - r
    flat = 1 / np.sqrt(x * x + y * y + 1e-4)  # three soft lobes going round: sin(3 * angle + turn)
    x, y = x * flat, y * flat
    lobes = (3 * x * x * y - y * y * y) * float(np.cos(turn)) + (x * x * x - 3 * x * y * y) * float(np.sin(turn))
    return far - r * (1 + float(wobble) * lobes)


def paint(rgb, d, r, body, rim, level):
    """A bubble is a thin glow inside, thicker towards a bright, hard skin."""
    fill = np.clip(0.5 - d * 14, 0, 1)
    deep = np.clip(1 + d / max(r, 0.2), 0, 1)
    edge = np.clip(1.9 - np.abs(d + 0.12) * 9, 0, 1)
    rgb += body * (fill * (0.42 + 0.58 * deep) * level)[:, None] + rim * (edge * level)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    voice, chop = st["voice"], st["chop"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, f.dt / s.span
    chop.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["word"].clear()
        st.update(t=0.0, size=0.0, burst=9.0, climb=0.0)
    if s.drop:
        st.update(t=0.0, size=0.0, burst=0.0, climb=0.0, last=0.0)
        st["word"].clear()
    st["t"] += beats
    st["spin"] += beats * (0.8 + 2.0 * chop.level)
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["clap"] = 0.0 if ear.snap and st["clap"] > 0.8 else st["clap"] + beats
    st["burst"] += beats
    st["wobble"] = max(st["wobble"] * np.exp(-beats / 0.7), 0.20 if chop.note else 0.0)
    alive, out = min(1.0, 4 * f.energy), float(np.clip((s.storm - 0.55) * 5, 0, 1))
    x, y = st["x"], st["y"]
    punch, clap = float(np.exp(-st["kick"] / 0.45)), float(np.exp(-st["clap"] / 0.5))
    act = int(st["t"] // 32) + max(0, s.drops - 1)

    # --- the verse: the lump in the throat ---------------------------------------------
    if out < 0.99:
        level = alive * (1 - out)
        if s.togo < 32:  # the chorus is coming: this time it nearly makes it
            way = 1 - s.togo / 32
        else:
            way = (st["t"] % 32) / 28
        if way <= 1:
            goal, tremble = 0.95 * way**0.65, np.clip((way - 0.75) * 4, 0, 1)
        else:
            goal, tremble = 0.0, 0.0  # swallowed
        st["climb"] += (goal - st["climb"]) * (1 - np.exp(-beats / 0.9))
        cold = 1 - np.clip(st["climb"] * 1.1, 0, 1)
        held = 1 - 0.8 * float(np.clip((6 - s.togo) / 5, 0, 1))  # everybody else holds their breath
        place = -1.15 + 2.05 * st["climb"] + 0.05 * tremble * np.sin(6.283 * 3 * st["t"])
        tall = 0.34 + 0.10 * voice.level + 0.08 * punch
        # the throat, cold where the lump isn't, with a swallow going down it on every kick
        gulp = np.clip(1 - np.abs(y - (1.3 - 2.0 * st["kick"])) * 4, 0, 1) * np.exp(-st["kick"] / 1.2)
        rgb += c["lilac"] * (st["throat"] * (0.16 + 0.35 * cold) * held * level)[:, None]
        rgb += c["lilac"] * (st["posts"] * gulp * (0.35 + 0.55 * s.drive) * held * level)[:, None]
        # the floor hums under it
        hum = np.clip((-1.0 - y) * 12, 0, 1) * (np.abs(x + H) < 0.5 + 2.4 * ear.rumble)
        rgb += c["lilac"] * (hum * (0.15 + 0.45 * ear.rumble) * held * level)[:, None]
        # syllables set out along the front, level with the lump or along the roof, and give up
        if voice.note:
            st["side"] ^= 1
            st["word"] = st["word"][-4:] + [[0.0, st["side"], 0.9 + 1.2 * voice.pitch]]
        for word in st["word"]:
            word[0] += beats
            head = -H + word[2] * (1 - np.exp(-word[0] / 0.6))
            rail = np.clip((y - 1.0) * 12, 0, 1) if word[1] else np.clip((-1.0 - y) * 12, 0, 1)
            bead = np.clip((0.30 - np.abs(x - head)) * 12, 0, 1) + 0.3 * (x < head)
            rgb += c["rose"] * (bead * rail * st["front"] * np.exp(-word[0] / 1.1) * level * s.hero_light)[:, None]
        st["word"] = [w for w in st["word"] if w[0] < 4]
        # the lump itself, and its warmth spilling on to the rails when it's nearly out
        lump = np.clip((tall - np.abs(y - place)) * 9, 0, 1) * st["throat"]
        glow = 0.55 + 0.45 * st["climb"]
        warm = c["rose"] + (c["milk"] - c["rose"]) * (0.55 * tremble)
        rgb *= (1 - lump * (1 - out))[:, None]
        rgb += warm * (lump * glow * level * s.hero_light)[:, None]
        # whoever is waiting: a small steady light that leans in on the claps
        reach = 0.42 + 0.75 * clap * s.drive * held
        rgb += c["teal"] * (np.clip((reach - st["wait_gap"]) * 9, 0, 1) * (0.45 + 0.3 * clap) * level * held)[:, None]
    else:
        st["climb"] = 0.0

    # --- it gets out -------------------------------------------------------------------------
    if out > 0.01:
        level = out * alive
        kind = act % 4
        phase = st["t"] % ROUND
        if phase < st["last"]:
            st["size"] = 0.0
        if st["last"] < 6.4 <= phase and kind != 2:
            st["burst"] = 0.0
        st["last"] = phase
        # each chopped chord blows it a size bigger
        full = 0.62 + 0.38 * min(1.0, phase / 5.0)
        st["size"] = min(full, st["size"] + 0.16 * chop.note)
        st["size"] = max(st["size"], full - 0.22)
        st["low"] += (st["size"] - st["low"]) * (1 - np.exp(-beats / 0.12))
        size, wob = st["low"] + 0.05 * punch, st["wobble"] + 0.04
        going = phase < 6.4
        if kind == 0 and going:  # out of the throat and across to the teal
            k = min(1.0, phase / 6.4)
            r = 2.15 * size
            paint(rgb, bubble(st, (-1.15 + 1.15 * k, 1.1 - 0.7 * k, 1.2), r, wob, st["spin"]), r, c["coral"], c["milk"], level)
        elif kind == 1 and going:  # the other one answers, and they kiss
            k = min(1.0, phase / 6.4)
            for sign, tone in ((-1, c["coral"]), (1, c["teal"])):
                r = 1.55 * size
                high = 0.75 * sign * (1 - k)
                paint(rgb, bubble(st, (sign * (1.25 - 0.45 * k), -high, 1.2), r, wob, sign * st["spin"]), r, tone, c["milk"], level)
        elif kind == 2:  # froth
            st["foam_at"] = (st["foam_at"] + beats * (0.07 + 0.10 * chop.level)) % 1.0
            for i, (at, r) in enumerate(zip(st["foam_at"], st["foam_size"])):
                fx, _, fz = st["foam"][i]
                r = float(r) * (0.7 + 0.5 * at) * (1 + 0.25 * punch)
                tone = (c["coral"], c["rose"], c["teal"])[i % 3]
                paint(rgb, bubble(st, (fx + 0.12 * np.sin(6.283 * at + i), -1.7 + 3.4 * at, fz), r, 0.0, 0.0), r, tone, c["milk"], 0.9 * level)
        elif kind == 3 and going:  # one that breathes round the whole front, hollow
            r = 0.75 + 1.1 * size
            d = bubble(st, (0, 0, 1.2), r, 1.3 * wob, st["spin"])
            band = np.clip((0.42 - np.abs(d)) * 9, 0, 1)
            rgb += c["coral"] * (band * 0.9 * level)[:, None] + c["milk"] * (np.clip(1.4 - np.abs(d) * 14, 0, 1) * level)[:, None]
        # it touches the teal: rings of both colours run back over the frame
        if st["burst"] < 2.2:
            b = st["burst"]
            if st["t"] < 3:  # the drop: out of the throat
                gap = np.sqrt((x + H) ** 2 + (y - H) ** 2 + (st["z"] - H) ** 2)
            else:
                gap = st["wait_gap"] if kind != 1 else np.sqrt(x * x + y * y + (st["z"] - H) ** 2)
            for lag, tone in ((0.0, c["milk"]), (0.35, c["teal"]), (0.7, c["coral"])):
                if b > lag:
                    ring = np.clip((0.36 - np.abs(gap - 2.6 * (b - lag) - 0.2)) * 10, 0, 1)
                    rgb += tone * (ring * np.exp(-(b - lag) / 1.3) * level)[:, None]
        # the teal, no longer waiting: it claps
        if kind != 1:
            rgb += c["teal"] * (np.clip((0.42 + 0.7 * clap - st["wait_gap"]) * 9, 0, 1) * (0.45 + 0.55 * clap) * level)[:, None]
        # the bass on the floor, spreading from the middle of the front
        floor = np.clip((-1.0 - y) * 12, 0, 1) * (np.abs(x) < 0.5 + 1.2 * punch)
        rgb += c["rose"] * (floor * (0.25 + 0.6 * punch) * level)[:, None]
    rgb *= s.light if s.light < 1 else 1.0

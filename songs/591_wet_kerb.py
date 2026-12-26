"""A queue on a wet kerb. Seven drab grey strokes stand along the front bottom edge under one jaundiced
streetlight, shuffle one place, stop, and shuffle again. The voice lights whoever is speaking.

The guitars tear the queue sideways: a crooked rip opens along the kerb and flings the strokes off both ends, and
every stroke becomes a pogoing bar, red or white, bouncing at its own height and landing hard, punching the floor
edge when it comes down and the ceiling when it gets that high. Later choruses bounce in pairs, as a mob, then all
off the walls. When the guitars stop they sullenly line up again, in the wet red of their own reflections.

With the drums on nobody stands still, verse or chorus: the queue goes right round the block and hops, every kick is a
stamp that jumps out of the corners along the kerbs and up the posts, every snare a crooked crack that tears over the
front from one side, and the bass is the puddle, slapping wider and higher.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Who Said (Stuck In The UK)", "artist": "Planet Funk", "bpm": 132, "seconds": 225}
SWATCHES = {"drab": "#77808c", "lamp": "#d9b400", "red": "#f2001c", "white": "#f4f6ff", "wet": "#16324a"}
KNOBS = {"queue": Knob(0.8, 0.2, 1.3), "lamp": Knob(1.0, 0.1, 1.2), "jump": Knob(1.0, 0.4, 1.4)}
PADS = {"tear": Pad("fire", "red"), "speak": Pad("fire", "white"), "mob": Pad("hold", "red")}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    rng = cube.rng
    high = y + 1.3
    legs = [(i, high[i]) for i in (np.flatnonzero(at.post & (at.quarter == q)) for q in range(4))]
    # The eight rails: front floor and ceiling, right floor and ceiling, then the back and the left
    low, top = high < 0.35, high > 2.28
    sides = (((z > 0.95), x), ((x > 0.95), z), ((z < -0.95), x), ((x < -0.95), z))
    rails = [(i, across[i]) for side, across in sides for i in (np.flatnonzero(side & low), np.flatnonzero(side & top))]
    stripe = (low & (np.sin(9 * (x - z)) > 0.35) & ~at.post).astype(np.float32)
    away = np.minimum.reduce([at.gaps[:, k] for k in range(8) if cube.corner_xyz[k][1] < 0])
    # The crack's way over the front (and the back): up one post, along the ceiling, down the other
    wide = np.abs(z) >= np.abs(x)
    way = np.where(at.post, np.where(x < 0, high / 2.6, 3 - high / 2.6), 1 + (x + 1.3) / 2.6)
    way = np.where(high < 0.35, 99, np.where(at.post | wide, way, 99))
    jag = 0.22 * at.lane + 0.05 * np.sign(np.sin(way * 38))
    return {"away": (away + 0.10 * (at.lane - 0.5)).astype(np.float32), "way": (way + jag).astype(np.float32),
            "block": np.where(wide, x, z).astype(np.float32), "floor": high < 0.35, "roof": high > 2.28,
            "slap": np.where(high < 0.35, np.abs(np.where(wide, x, z)) * 0.55, 0.62 + high / 2.6).astype(np.float32),
            "xyz": tuple(cube.xyz.T.astype(np.float32).copy()), "wetly": (np.sin(26 * high + 21 * (x - z) + 9 * at.lane) > 0.55), "stamps": [], "cracks": [], "hand": 0, "bass": 0.0,
            "voice": Hero("voice"), "guitar": Hero("stab"), "score": Score(fade=False), "at": at, "legs": legs, "rails": rails, "stripe": stripe,
            "height": y + 1.3, "kerb": (y < -0.95) & (z > 0.95), "back": (y < -0.95) & (z < -0.95),
            "side": (y < -0.95) & (np.abs(x) > 0.95),
            "walk": 0.0, "goal": 0.0, "talk": 3, "mob": 0.0, "tear": 9.0, "blame": 0.0, "lampy": 1.0,
            "leg": np.array([1.0, 0.5, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0]),
            "off": np.array([0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.25, 0.5, 0.0, 0.5]),
            "tall": 0.75 + 1.1 * rng.random(12), "clock": 0.0, "stamp": 0.0, "rip": rng.random(64), "flick": 0.0, "n": 0}


def render(f, rgb):
    s, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    voice, guitar = s["voice"], s["guitar"]
    score = s["score"].follow(f, voice)
    ear, span = score.ear, score.span
    beats = f.dt / span
    guitar.hear(f.audio, ear, f.dt, span)
    if f.discontinuity:
        s["tear"], s["mob"] = 9.0, 0.0
        s["stamps"], s["cracks"] = [], []
    alive = min(1.0, 4 * f.energy)
    x, y, z = s["xyz"]

    def add(tone, much):
        lit = np.flatnonzero(much > 0.004)
        rgb[lit] += (tone * much[lit][:, None]).astype(np.float32)

    high = s["height"]

    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else score.since < 64
    wild = float(chorus and score.drive > 0.35 and score.drops > 0 or f.pad["mob"].held)
    if score.drop or f.pad["tear"].pressed:
        s["tear"] = 0.0
        s["tall"] = 0.75 + 1.1 * f.cube.rng.random(12)
    s["tear"] += beats
    s["mob"] += (wild - s["mob"]) * (1 - np.exp(-beats / (0.15 if wild else 0.8)))
    mob = s["mob"]
    s["stamp"] = 1.0 if ear.beat else s["stamp"] * np.exp(-beats / 0.3)
    s["clock"] += beats
    if ear.beat:  # lock the bouncing to what's heard
        s["clock"] += (np.round(s["clock"]) - s["clock"]) * 0.5

    # --- the streetlight -------------------------------------------------------
    # One tube buzzing at the top of the left front post, and its pool on the kerb
    tube = (x < -0.95) & (z > 0.95) & (high > 2.28)
    pool = s["kerb"] & (x < 0.45)
    s["flick"] = 0.35 if ear.crack > 0.97 else s["flick"] * np.exp(-beats / 0.12)
    lamp = k["lamp"] * alive * (1 - s["flick"]) * (1 - 0.85 * mob)
    add(c["lamp"], tube * lamp)
    add(c["lamp"], pool * (np.abs(x + 0.35) < 0.8) * 0.16 * lamp)
    # wet ground: dull slick patches on the side kerbs, sliding only when they shuffle
    slick = (s["side"] | s["back"]) & (np.sin(3.1 * z + 2.3 * x + 2 * s["walk"]) + 0.5 * np.sin(8.7 * (z - x)) > 0.95)
    add(c["wet"], slick * (1 - mob) * alive * (0.5 + 0.5 * ear.rumble))

    # --- the street, as rough as the drums -----------------------------------------
    go = float(score.drive) * alive * (0.35 + 0.30 * min(1.0, score.opened / 48) + 0.35 * mob)
    s["bass"] += (ear.rumble - s["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > s["bass"] else 0.14)))
    s["stamps"] = [v + beats for v in s["stamps"] if v < 1.1]
    s["cracks"] = [[side, v + beats] for side, v in s["cracks"] if v < 1.25]
    if go > 0.08:
        if ear.kick and (not s["stamps"] or s["stamps"][-1] > 0.6):
            s["stamps"].append(0.0)
        if ear.snap and (not s["cracks"] or s["cracks"][-1][1] > 0.7):
            s["hand"] ^= 1
            s["cracks"].append([s["hand"], 0.0])
        # the puddle: wider along the kerbs, then up the posts
        puddle = np.flatnonzero((s["slap"] < 0.10 + 0.66 * s["bass"] * min(1.0, 0.3 + go)) & s["wetly"])
        rgb[puddle] += c["wet"] * (1.1 + 1.6 * s["bass"])
        # the rest of the queue, round the block: every third one red, all of them hopping
        hop = 0.10 * abs(np.sin(np.pi * s["clock"]))
        cell = (s["block"] + 1.3) / 0.372 + 0.9 * hop - s["walk"]
        man = np.abs(cell % 1.0 - 0.5) < 0.15
        red = np.floor(cell) % 3 == 0
        for where, much in ((s["floor"] & ~s["kerb"], 0.62), (s["roof"], 0.5 * float(score.opened > 48) * (1 - mob))):
            if much > 0.05:
                seen = np.flatnonzero(where & man & (red | (mob < 0.5)))
                rgb[seen] += np.where(red[seen, None], c["red"], c["drab"]) * (much * min(1.0, 1.5 * go) * (0.7 + 0.3 * s["stamp"]))
        for v in s["stamps"]:
            gone = 0.10 + (0.22 + 0.26 * go) * (1 - np.exp(-v / 0.28)) - s["away"]
            seen = np.flatnonzero((gone > 0) & (gone < 0.27))
            boot = np.clip(gone[seen] * 18, 0, 1) * (1 - gone[seen] / 0.30) * min(1.0, 2.2 - 2 * v)
            tone = c["white"] * (0.75 - 0.35 * mob) + c["red"] * (0.65 * mob)
            rgb[seen] += tone * (boot * min(1.0, 1.3 * go))[:, None]
        for side, v in s["cracks"]:
            gone = 3.3 * (1 - np.exp(-v / 0.42)) - (s["way"] if side else 3.2 - s["way"])
            seen = np.flatnonzero((gone > 0) & (gone < 0.30 + 0.35 * go) & (s["way"] < 9))
            crack = (1 - gone[seen] / (0.33 + 0.36 * go)) * min(1.0, 2.5 - 2 * v)
            rgb[seen] += (c["red"] if side else c["white"]) * (crack * min(1.0, 1.2 * go))[:, None]

    # --- the queue ----------------------------------------------------------------
    if ear.beat and ear.beats % 4 == 1:
        s["goal"] += 1
    gap = s["goal"] - s["walk"]
    s["walk"] += np.sign(gap) * min(abs(gap), beats * 1.6)  # a trudge, not a glide
    if voice.note or f.pad["speak"].pressed:
        s["blame"] = 1.0
        s["n"] += 1
        if s["n"] % 3 == 0:
            s["talk"] = int(f.cube.rng.integers(1, 6))
    s["blame"] *= np.exp(-beats / 0.6)
    line = 1 - np.clip(mob * 1.5, 0, 1)
    if line > 0.01:
        step = s["walk"] % 1.0
        place = (x + 1.3) / 0.372 - step          # one stroke every 37 cm
        number, part = np.floor(place), place % 1.0
        lurch = 0.06 * np.sin(np.pi * step)
        stroke = s["kerb"] & (np.abs(part - 0.5 - lurch) < 0.20)
        rgb *= (1 - 0.9 * stroke * line)[:, None]
        add(c["drab"], stroke * line * alive * k["queue"] * (0.62 + 0.15 * s["stamp"]))
        # Whoever is speaking, and their lamp-lit face along the edge of the ceiling above
        me = number == s["talk"]
        said = max(voice.level * voice.shine, s["blame"])
        add(c["white"], stroke * me * line * alive * said * 0.9)
        ghost = (high > 2.28) & (z > 0.95) & (np.abs(x + 1.3 - (s["talk"] + 0.5) * 0.372) < 0.06 + 0.42 * voice.level)
        add(c["white"], ghost * line * alive * said * 0.75)
        # In a verse with weight, two of them can't keep still: a small sulky hop up the far posts
        fidget = np.abs(np.sin(np.pi * s["clock"])) * 0.35 * score.drive
        for post, tone in ((0, "red"), (2, "white")):
            leg = g.post & (g.quarter == post) & (np.abs(high - 0.62 - fidget) < 0.17)
            add(c[tone], leg * line * alive * score.drive * 0.55 * float(score.opened > 32))

    # --- the pogo ------------------------------------------------------------------
    if mob > 0.01:
        way = score.scene + max(0, score.drops - 1)
        style = way % 4
        t = s["clock"] * s["leg"] + s["off"] * (0.0 if style == 2 else 1.0)
        hop = 4 * (t % 1.0) * (1 - t % 1.0)  # a real throw: quick off the ground, slow at the top
        up = hop * s["tall"] * k["jump"] * (0.75 + 0.45 * guitar.level)
        size = 0.62 - 0.22 * np.exp(-12 * hop)     # squashed as they land
        glow = mob * alive * (0.70 + 0.30 * guitar.level)
        inks = (np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32))  # white and red
        # four on the posts
        for i, (idx, h) in enumerate(s["legs"]):
            ink, low = inks[(i + way) % 2], up[i]
            ink[idx] += ((h > low + 0.05) & (h < low + 0.05 + size[i])) * glow
            if low > 0.35:  # the footplate, halfway down
                ink[idx] += (np.abs(h - low * 0.5) < 0.05) * glow * 0.35
        # and eight more between them, seen only when they hit the floor or the ceiling
        for i in range(4, 12):
            j = i - 4
            ink = inks[(i + way + 1) % 2]
            wide = 0.13 + 0.16 * np.exp(-9 * hop[i])
            if style == 3:  # off the walls: the same jump, thrown sideways along one rail
                idx, across = s["rails"][j]
                reach = 1.3 - 2.6 * abs((t[i] * 0.5) % 1.0 * 2 - 1)
                ink[idx] += (np.abs(across - reach) < 0.2) * glow
                continue
            mid = -0.86 + 0.575 * (j % 4)
            down, top = up[i] < 0.42, up[i] + size[i] + 0.35 > 1.55
            for there, rail in ((down, 0 if j < 4 else 2), (top, 1 if j < 4 else 3)):
                if there:
                    idx, across = s["rails"][rail]
                    ink[idx] += (np.abs(across - mid) < wide) * glow
        if style == 2:  # the mob lands together: a stripe of floor each side of every boot
            inks[1][:] += s["stripe"] * (s["stamp"] * glow * 0.6)
        rgb += c["white"] * inks[0][:, None]
        rgb += c["red"] * inks[1][:, None]

    # --- the tear -------------------------------------------------------------------
    t = s["tear"]
    if t < 4:
        jag = 0.34 * s["rip"][((high + 0.05) * 7).astype(int) % 64] - 0.17
        wide = 1.45 * (1 - np.exp(-1.1 * t))
        off = np.abs(x - jag) - wide
        dark = off < 0
        gone = np.clip(1.5 - t, 0, 1)
        rgb *= (1 - dark * gone)[:, None]          # torn right through, black inside
        lip = (np.abs(off) < 0.12) * np.clip((4 - t) / 2, 0, 1)
        rgb += np.where((x > jag)[:, None], c["red"], c["white"]) * lip[:, None]
        # the strokes flung out of the hole
        fling = s["kerb"] & (off > 0) & (np.abs((np.abs(x) - 2.2 * t) % 0.37 - 0.18) < 0.09)
        add(c["white"], fling * np.clip(1.2 - t, 0, 1))
    f.light("tear", c["red"], 0.2 + 0.8 * s["stamp"] * mob)

"""What the raw chicken touched. A cold wet pink slab slaps about on a white board at floor height, and every clap
leaves a sour lime handprint somewhere clean: the tap, the fridge handle, the pepper mill, the light switch. The old
ones quietly grow fuzz. The drop flicks the kitchen dark and shows only the prints, hundreds of them, lurching along
every rail on the beat, and all of them lead back to one guilty pink lump that swells with the bass. Then the lump
turns up somewhere else and the whole crawl turns round to find it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Raw Chicken", "artist": "Feed Me", "bpm": 128.0, "seconds": 312}
SWATCHES = {"meat": "#ff3c78", "wet": "#ffc4d2", "lime": "#a8ff00", "mould": "#1c7a2c", "board": "#d8ecff"}

# What gets touched, all where the crowd can see it: tap, fridge handle, pepper mill, light switch...
TOUCH = np.array([(0.55, -0.93, 0.93), (0.93, 0.10, 0.93), (-0.93, 0.45, 0.93), (0.25, 0.93, 0.93), (-0.93, -0.35, 0.93),
                  (0.93, 0.70, 0.93), (-0.45, 0.93, 0.93), (0.93, -0.50, 0.93)], np.float32)


def trail(cube, g, low, high, rail_x, top):
    """How far the walk along the frame is from each light to a lump on a front rail, in edges."""
    here = np.arange(8)
    apart = lambda k: np.array([bin(i ^ k).count("1") for i in here], float)
    t = (rail_x + 1) / 2
    door = np.minimum(t + apart(low), 1 - t + apart(high))
    two = np.argsort(g.gaps, axis=1)[:, :2]
    far = (np.take_along_axis(g.gaps, two, 1) + door[two]).min(axis=1)
    rail = (g.z > 0.72) & ((g.y > 0.72) if top else (g.y < -0.72))
    return np.where(rail, np.abs(g.x - rail_x) / 2, far).astype(np.float32)


def setup(cube):
    g = Place(cube)
    return {
        "growl": Hero("bass", 45, 260), "score": Score(), "at": g,
        "walk": [trail(cube, g, 1, 5, -0.35, False), trail(cube, g, 3, 7, 0.45, True)],
        "dice": cube.rng.random((12, 64)).astype(np.float32),
        "board": (g.z > 0.72) & (g.y < -0.72), "front": g.z > 0.72,
        "many": np.where(g.z > 0.72, 0.85, np.where(g.z > -0.72, 0.50, 0.35)).astype(np.float32),
        "lane": (0.37 * g.edge).astype(np.float32), "row": g.edge * 64, "near": np.flatnonzero(g.z > 0.72),
        "spot": np.stack((g.x, g.y, g.z), 1)[g.z > 0.72].astype(np.float32), "speck": g.grain[g.z > 0.72] < 0.45,
        "share": np.where(g.z > 0.72, 1.0, 0.5).astype(np.float32),
        "prints": [], "n": 0, "claps": 0, "crawl": 0.0, "step": 0.0, "slab": -0.35, "slap": 0.0, "to": -0.35,
        "pulse": [], "dark": 0.0, "lamp": 0.0, "size": 0.2,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    g, growl = m["at"], m["growl"]
    s = m["score"].follow(f, growl)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["prints"].clear(), m["pulse"].clear()
        m["dark"] = 0.0
    alive = min(1.0, 3.5 * f.energy)
    drive = s.drive
    if ear.beat:
        m["n"] += 1
        m["step"] += 1.0
        m["slap"] = 1.0
        if m["n"] % 2 == 0:
            m["to"] = (-0.35, -0.05, -0.55, 0.20)[m["n"] // 2 % 4]
    m["slap"] *= np.exp(-beats / 0.30)
    crawl_on = s.storm > 0.6
    if s.drop:
        m["dark"], m["prints"], m["pulse"] = 1.0, [], [0.0]
    m["dark"] += (float(crawl_on) - m["dark"]) * (1 - np.exp(-beats / 0.8))
    dark = m["dark"]
    near = np.clip(1 - s.togo / 6, 0, 1) if s.togo < 6 else 0.0
    hush = 1 - 0.75 * near

    # --- the kitchen, before anyone turns the light off ---------------------------
    if dark < 0.98:
        lit = (1 - dark) * alive * hush
        m["slab"] += (m["to"] - m["slab"]) * (1 - np.exp(-beats / 0.10))
        rgb += c["board"] * (m["board"] * (0.16 + 0.30 * m["slap"] * drive) * lit)[:, None]
        half = 0.30 + 0.16 * m["slap"] * drive + 0.10 * growl.level        # it spreads as it lands
        meat = m["board"] * np.clip((half - np.abs(g.x - m["slab"])) / 0.03, 0, 1)
        rgb *= (1 - meat * lit)[:, None]
        gloss = np.clip(1 - np.abs(g.x - m["slab"] - 0.12) / 0.07, 0, 1)
        rgb += (c["meat"] + (c["wet"] - c["meat"]) * gloss[:, None]) * (meat * lit * (0.65 + 0.35 * m["slap"]))[:, None]
        # the slap runs up both front posts as a cold shiver
        shiver = m["front"] * (np.abs(g.x) > 0.72) * np.clip(1 - np.abs(g.up - 1.1 * (1 - m["slap"])) / 0.12, 0, 1)
        rgb += c["board"] * (shiver * lit * drive * 0.6 * m["slap"] ** 0.3)[:, None]

        if ear.snap and (not m["prints"] or m["prints"][-1][0] > 1.6):
            spots = [TOUCH[m["claps"] % 8]]
            if drive > 0.6:                                        # busier hands: both sides at once
                spots.append(TOUCH[(m["claps"] + 3) % 8] * np.array([-1, 1, 1], np.float32))
            m["prints"] = m["prints"][-(5 if drive > 0.6 else 3):] + [[0.0, p] for p in spots]
            m["claps"] += 1
        idx, spot = m["near"], m["spot"]
        for one in m["prints"]:
            one[0] += beats
            age, at = one
            if age > 24:
                continue
            gap = np.sqrt(np.square(spot - at).sum(axis=1))
            hand = (gap < 0.17) | (np.abs(gap - 0.29) < 0.05)               # a palm, then fingers
            fuzz = (gap < 0.20 + 0.022 * min(age, 16)) & m["speck"] & ~hand
            fade = min(1.0, (24 - age) / 6) * lit
            rgb[idx] += c["lime"] * (hand * ((0.30 + 0.75 * np.exp(-age / 0.9)) * fade))[:, None]
            rgb[idx] += c["mould"] * (fuzz * (min(1.0, age / 8) * 0.6 * fade))[:, None]

    # --- lights off: only the prints, and what they lead to -------------------------
    m["crawl"] += (m["step"] - m["crawl"]) * (1 - np.exp(-beats / 0.13))     # they lurch
    if growl.note:
        m["pulse"] = m["pulse"][-1:] + [0.0]
    m["pulse"] = [p + beats * 0.75 for p in m["pulse"] if p < 3.2]
    if dark > 0.02:
        part = (s.scene + (2 if s.drops >= 2 else 0)) % 4
        a, b = m["walk"]
        far = (a, b, np.minimum(a, b), a if m["n"] // 8 % 2 else b)[part]
        way = -1.0 if s.drops >= 2 and m["n"] % 16 >= 12 else 1.0           # later on, a bar where they scatter
        place = far / 0.29 + float(0.5 * way * m["crawl"]) + m["lane"]
        which = np.floor(place)
        along = place - which
        real = m["dice"].ravel()[m["row"] + (which.astype(np.int32) & 63)] < m["many"]
        hand = real * ((along < 0.40) | (np.abs(along - 0.58) < 0.075))
        wave = np.zeros_like(far)
        for p in m["pulse"]:
            wave = np.maximum(wave, np.clip(1 - np.abs(far - p) / 0.16, 0, 1) * float(np.exp(-p / 1.6)))
        glow = (0.42 + 0.40 * ear.thump + 0.65 * wave) * dark * alive * (0.55 + 0.45 * drive)
        rgb += c["lime"] * (hand * glow * m["share"])[:, None]
        # on the clap somebody finds the switch: the board shows cold, prints and all
        m["lamp"] = 1.0 if ear.snap else m["lamp"] * np.exp(-beats / 0.25)
        rgb += c["board"] * (m["board"] * (1 - hand) * m["lamp"] * 0.40 * dark * drive * alive)[:, None]
        # the lump
        goal = 0.13 + 0.24 * growl.level + 0.05 * ear.thump
        m["size"] += (goal - m["size"]) * (1 - np.exp(-beats / 0.08))
        meat = np.clip((m["size"] - far) / 0.012, 0, 1)
        rgb *= (1 - meat * dark)[:, None]
        gloss = np.clip(1 - np.abs(far - 0.45 * m["size"]) / 0.03, 0, 1) * (0.4 + 0.6 * growl.level)
        rgb += (c["meat"] + (c["wet"] - c["meat"]) * gloss[:, None]) * (meat * dark * alive * (0.75 + 0.35 * growl.level))[:, None]
        rgb += c["meat"] * (wave * (1 - hand) * m["front"] * 0.55 * dark * alive)[:, None]

    rgb *= s.light

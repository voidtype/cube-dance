"""White flowers for the sea goddess. The floor of the frame is turquoise water. Pale petals are pushed off from one side and
drift away in threes, one two three, with the swell behind them, and the singer opens them.
At the drop she answers: a scaled gold tail comes up through the floor on two posts, fans its fin along the top of the frame
and slaps, and the petals are flung to the ceiling, where they rock and then flutter down the posts that are free.
Each slap comes up somewhere else. In the second drop the whole tail coils up round the frame instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mermaid of Bahia - Eden Prince Remix", "artist": "Basement Jaxx, Eden Prince", "bpm": 127.0, "seconds": 310}
SWATCHES = {"water": "#00d5c0", "deep": "#003a6b", "petal": "#fff4ee", "gold": "#ffb000", "scale": "#ff5e00"}
KNOBS = {"petals": Knob(1.0, 0.3, 1.4), "tail": Knob(1.0, 0.3, 1.3)}
PADS = {"slap": Pad("fire", "gold")}
CYCLE = 8  # beats from one slap to the next


def setup(cube):
    at = Place(cube)
    corners = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    away = [np.maximum(np.abs(at.x - sx), np.abs(at.z - sz)) for sx, sz in corners]  # along a rail from each post
    slant = [np.abs(np.abs(at.x - sx) - np.abs(at.z - sz)) for sx, sz in corners]
    # once round the frame in equal steps of length, 0 in the middle of the side the petals leave from
    lap = np.where(np.abs(at.z) >= np.abs(at.x), np.where(at.z > 0, at.x, 4 - at.x), np.where(at.x > 0, 2 - at.z, 6 + at.z)) / 8 % 1.0
    rail = np.where(at.corner, np.abs(at.y) > 0.9, ~at.post)
    floor, roof = rail & (at.y < 0), rail & (at.y > 0)
    low, high = np.flatnonzero(floor | (at.y < -0.6)), np.flatnonzero(roof)
    stands = [np.flatnonzero(a < np.where(at.post, 0.3, 0.24)) for a in away]  # the lights of each post
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": at, "away": away, "slant": slant, "lap": lap,
            "floor": floor, "roof": roof, "low": low, "high": high, "stands": stands, "trios": [], "sent": 0, "beat": 0, "clock": 99.0, "slaps": 0,
            "swell": 0.0, "bloom": 0.0, "splash": 9.0}


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    at, h, y = st["at"], st["hero"], st["at"].y
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["trios"].clear()
        st.update(clock=99.0, slaps=0, splash=9.0)
    alive = min(1.0, 4 * f.energy)
    st["bloom"] = 1.0 if h.note else max(st["bloom"] * np.exp(-beats / 0.7), 0.7 * h.level * h.shine)
    st["swell"] += beats / 8
    st["clock"] += beats
    st["splash"] += beats
    storm = s.storm > 0.35
    lap = st["lap"]

    if s.drop:
        st.update(beat=-1, slaps=-1)
    if ear.beat:
        st["beat"] += 1
    n = max(st["beat"], 0)
    slap = s.drop or f.pad["slap"].pressed or (storm and ear.beat and n % CYCLE == 0 and st["clock"] > 2)
    if slap:
        st["clock"], st["splash"] = 0.0, 0.0
        st["slaps"] += 1
    if (ear.beat and n % 4 == 0 and not storm and alive > 0.2) or s.drop:
        st["trios"] = st["trios"][-3:] + [[0.0, st["sent"]]]
        st["sent"] += 1

    # --- the water: a few long bands of light that slide past each other, only on the floor
    band = np.sin(6.283 * (3 * lap + st["swell"])) + np.sin(6.283 * (5 * lap - 0.7 * st["swell"]) + 1)
    lit = np.clip((band - 0.25) * 3, 0, 1) * st["floor"]
    rgb += c["water"] * (lit * (0.30 + 0.35 * ear.thump * s.drive) * alive * (0.5 if storm else 1))[:, None]
    rgb += c["deep"] * (st["floor"] * 0.20 * alive)[:, None]

    # --- the petals on the water, pushed out both ways from the front
    petals = np.zeros(at.n, np.float32)
    if not storm:
        low = st["low"]
        half, wet, up_a_post = np.minimum(lap, 1 - lap)[low] * 2, st["floor"][low], y[low]
        for one in st["trios"]:
            one[0] += beats
            gone = one[0] / 14
            if gone > 1:
                continue
            for i in range(3):
                place = 1.04 * (1 - (1 - gone) ** 1.7) - 0.085 * i
                turn = max(0.0, np.cos(2 * np.pi * (one[0] - i) / 3))  # one two three, one two three
                size = 0.018 + 0.013 * turn + 0.012 * st["bloom"]
                bob = 0.02 + 0.30 * turn  # as high as it gets on a post
                near = np.clip((size - np.abs(half - place)) * 260, 0, 1) * (wet | (up_a_post < -0.9 + bob))
                petals[low] = np.maximum(petals[low], near * (0.55 + 0.45 * turn) * min(1.0, 5 * (1 - gone)))
            wake = np.clip((0.03 - np.abs(half - 1.04 * (1 - (1 - gone) ** 1.7) + 0.27)) * 90, 0, 1) * wet
            rgb[low] += c["water"] * (wake * 0.8 * (1 - gone) * alive)[:, None]

    rgb *= s.light

    # --- the tail
    clock = st["clock"]
    if clock < CYCLE + 1 and (storm or clock < 4):
        coil = s.drops >= 2 and s.scene % 2 == 0
        first, roof = max(st["slaps"], 0) % 4, st["high"]
        pair = (first, (first + 1) % 4)
        ends = np.clip((7.4 - clock) / 0.9, 0, 1)  # sinks before the next slap
        high = -1.1 + 2.3 * min(1.0, 0.25 + 3 * clock) * ends
        spread = np.clip(clock / 0.7, 0, 1) * ends
        wave = 0.5 + 0.5 * np.cos(np.pi * clock)  # the fin folds and opens every two beats
        if coil:
            wrap = (lap - 0.30 * y - clock / 8 - 0.25 * st["slaps"]) % 0.5
            body = (wrap < 0.17) * (0.5 + 0.5 * (wrap > 0.02))
            rows = (y * 3.2 + np.abs(wrap * 18 % 1.0 - 0.5)) % 1.0
            fin = np.zeros(at.n, np.float32)
        else:
            body = np.zeros(at.n, np.float32)
            fin = np.zeros(at.n, np.float32)
            rows = np.zeros(at.n, np.float32)
            for p in pair:
                away, slant, stand = st["away"][p], st["slant"][p], st["stands"][p]
                body[stand] = y[stand] < high
                rows[stand] = ((y[stand] + slant[stand]) * 3.6 - 0.25 * clock) % 1.0
                length = (0.45 + 0.42 * wave) * spread
                ribs = (away * 6.5 % 1.0 < 0.62) | (away > length - 0.06)
                np.maximum(fin, (st["roof"] & (away < length) & (away >= 0.24) & ribs) * (1.0 - 0.45 * away), out=fin)
        shell = np.clip((0.68 - rows) * 12, 0, 1)
        gleam = np.clip(1 - np.abs(y - (-1.4 + 1.6 * (clock * 0.5 % 2))) / 0.3, 0, 1)
        power = (0.60 + 0.40 * ear.thump) * k["tail"]
        rgb += c["scale"] * (body * shell * rows * 1.3 * power)[:, None]
        rgb += c["gold"] * ((body * shell * (0.55 + 0.6 * gleam) + fin) * power)[:, None]

        # the petals it flung: up the free posts, a rock on the ceiling, then down again
        for i in range(12):
            wait = 0.12 * (i % 3)
            t = clock - wait
            if t < 0:
                continue
            up = min(1.0, t / 0.35)
            if t < 4.0:  # on the ceiling
                place = (i / 12 + 0.02 * np.sin(np.pi * (t + i)) + 0.010 * t) % 1.0
                gap = np.abs((lap[roof] - place + 0.5) % 1.0 - 0.5)
                petals[roof] = np.maximum(petals[roof], np.clip((0.013 + 0.006 * st["bloom"] - gap) * 400, 0, 1) * up)
            else:  # flutter down the two posts the tail isn't on
                stand = st["stands"][(first + 2 + i % 2) % 4]
                fall = 1.0 - 0.75 * (t - 4) + 0.10 * np.sin(np.pi * 2 * t + i) + 0.30 * (i // 2)
                petals[stand] = np.maximum(petals[stand], np.abs(y[stand] - fall) < 0.07)
    if st["splash"] < 1.5:  # the slap itself: water jumps up all four posts in torn columns
        tall = -1 + 1.5 * np.sin(np.pi * min(1.0, st["splash"] / 1.5)) * (0.35 + 0.65 * at.lane)
        burst = (y < tall) & (y > tall - 0.35) & at.post
        rgb += c["water"] * (burst * 0.9)[:, None]
    rgb *= (1 - 0.8 * petals)[:, None]
    rgb += c["petal"] * (petals * k["petals"] * alive * s.hero_light)[:, None]
    f.light("slap", c["gold"], 0.25 + 0.75 * max(0.0, 1 - clock / 3))

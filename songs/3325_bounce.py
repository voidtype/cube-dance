"""Light bouncing itself into a laser. The left and right ends of the cube are two dark mirrors and the
rails between them a rod of pink crystal. One red spark goes tock, tock between the mirrors, a trip a
beat, then two, four, eight, while the synth rings the rod into bright lobes: the higher the note, the
more of them. The drop goes straight through the mirror: a ruler-straight scarlet line leaps from corner to
corner, with its reflection, and draws a different star every bar. From the second drop two follow each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bounce (feat. Kelis) - Extended Mix", "artist": "Calvin Harris, Kelis", "bpm": 127.98, "seconds": 360}
SWATCHES = {"cherry": "#d00028", "scarlet": "#ff1408", "crystal": "#ff4f9a", "hot": "#ffe0dc"}

# Corners: 1 3 5 7 are the front (left low, left high, right low, right high). Each path is walked along
# edges, two a beat, and its left-right reflection is drawn with it. All of them begin at the front.
STARS = ((1, 3, 7, 6, 2, 0), (3, 1, 5, 4, 6, 7), (1, 5, 7, 3, 2, 6), (7, 5, 4, 0, 1, 3),
         (3, 7, 5, 1, 0, 2), (5, 7, 6, 4, 5, 1))


def setup(cube):
    at = Place(cube)
    front = np.clip(0.5 + 0.5 * at.z, 0, 1)
    rod = np.zeros(cube.n, np.float32)       # the four rails between the mirrors
    for a in (0, 1, 2, 3):
        rod[cube.route(a, a | 4)[0]] = 1
    end = (np.abs(at.x) > 0.8).astype(np.float32)
    return {"hero": Hero("lead", 340, 900), "score": Score(), "at": at, "rod": rod, "end": end,
            "near": (0.35 + 0.65 * front).astype(np.float32), "front": (at.z > 0.75).astype(np.float32),
            "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "side": (at.x > 0),
            "clock": 0.0, "lobes": 3.0, "ring": 0.0, "hit": np.zeros(2), "ago": np.full(2, 9.0), "clap": 0.0,
            "prism": (np.clip(1.25 - at.gaps.min(axis=1) * 6, 0, 1) * (0.35 + 0.65 * front)).astype(np.float32)}


def lock(st, f, span):
    """Beats going by, held to the deck's beat."""
    st["clock"] += f.dt / span
    if f.audio.bpm:
        off = (f.audio.beat - st["clock"] + 0.5) % 1 - 0.5
        st["clock"] += off * min(1.0, 8 * f.dt)
    return st["clock"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, x, y = s.ear, f.dt, st["x"], st["y"]
    if f.discontinuity:
        st["ago"][:] = 9
        st["ring"] = st["clap"] = 0.0
    now = lock(st, f, s.span)
    beats = dt / s.span
    alive = min(1.0, 4 * f.energy)
    drums = float(np.clip(1.6 * s.drive - 0.4, 0, 1))
    laser = drums * (1.0 if s.drops else 0.0)
    hold = 0.4 + 0.6 * float(np.clip((s.togo - 1) / 9, 0, 1))
    st["ago"] += beats

    # --- the sparks. Each crosses in a beat, so one lands on a mirror as the kick does
    if s.calm > 1:
        count = 2 ** int(min(3, s.calm // 14))
    elif not s.drops:
        count = 2 ** int(min(3, s.opened // 24))
    else:
        count = 4
    red, white, pink = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    glow = np.zeros_like(x)
    for j in range(count):
        trip = (now + 2 * j / count) % 2
        way = 1 if trip < 1 else -1
        spot = (2 * trip - 1) if way > 0 else (3 - 2 * trip)
        back = (spot - x) * way                         # how far behind the spark
        glow = np.maximum(glow, np.where(back > -0.07, np.clip(1 - back / 0.5, 0, 1) ** 2, 0))
    glow *= st["rod"] * st["near"]
    glow *= (1 - 0.75 * laser) * alive
    red += glow
    white += np.clip(glow * 3 - 2, 0, 1)

    # --- the mirrors: cold steel, and the kick's landing runs up and down from the middle
    if ear.beat or ear.kick and drums < 0.3:
        k = int(np.floor(now + 0.5)) % 2
        st["ago"][k] = 0.0
    if ear.snap:
        st["clap"] = 1.0
    for k in (0, 1):
        far = 0.2 + 2.6 * st["ago"][k]
        land = np.clip(1 - np.abs(np.abs(y) - far + 0.2) / 0.32, 0, 1) * max(0.0, 1 - st["ago"][k] / 1.1)
        here = st["end"] * (st["side"] == (k == 0))
        pink += land * here * st["near"] * ((0.6 + 0.4 * drums) * (1 - 0.6 * laser) * alive)

    # --- the crystal: lobes of a standing wave. The note sets how many, the bass how full
    if h.note:
        st["ring"] = 1.0
    st["ring"] *= np.exp(-beats / 0.45)
    st["lobes"] += (2 + round(5 * float(np.clip(h.pitch, 0, 1))) - st["lobes"]) * (1 - np.exp(-dt / 0.06))
    along = np.where(st["rod"] > 0, x, y)
    wave = np.abs(np.cos(np.pi * st["lobes"] * 0.5 * (along + 1)))
    lobe = np.clip((wave - 0.72) * 4.5, 0, 1)
    pump = (0.10 + 0.5 * drums * ear.thump + 0.25 * ear.rumble) * (1 - 0.8 * laser)
    cherry = lobe * st["rod"] * st["near"] * (1.4 * pump * alive)

    # --- through the mirror: a star a bar
    if laser > 0.02:
        bar, step = divmod(now, 4)
        star = STARS[int(bar) % len(STARS)]
        rider = 2 if s.drops > 1 else 1
        fade = min(1.0, (4 - step) / 0.4)
        beam = np.zeros_like(x)
        tip = np.zeros_like(x)
        for r in range(rider):
            for j in range(5):
                gone = step - 0.5 * j - 1.5 * r
                if gone <= 0:
                    break
                a, b = star[j], star[j + 1]
                if r:                               # the second one goes upside down
                    a, b = a ^ 2, b ^ 2
                for flip in (0, 4):
                    idx, way = f.cube.route(a ^ flip, b ^ flip)
                    head = gone / 0.35
                    on = way < head
                    keep = np.exp(-gone / 0.75)
                    beam[idx] = np.maximum(beam[idx], on * keep)
                    tip[idx] = np.maximum(tip[idx], on * np.clip(1 - (head - way) / 0.35, 0, 1))
        size = laser * fade * (0.6 + 0.4 * s.storm)
        red += beam * size
        white += tip * size
    # the clap sparkles in the eight prisms
    st["clap"] *= np.exp(-beats / 0.35)
    pink += st["prism"] * (st["clap"] * drums * 0.7)
    rgb += np.stack((red, white, pink, cherry), 1) @ np.stack([c[k] for k in ("scarlet", "hot", "crystal", "cherry")])

    rgb *= s.light * hold
    # --- the synth itself, last: the lobes at the front go white-pink as each note rings
    shine = lobe * np.where(st["rod"] > 0, st["near"], st["front"] * drums) * (0.8 * st["ring"] + 0.2 * h.shine * h.level)
    rgb *= (1 - 0.5 * np.clip(shine, 0, 1) * h.shine)[:, None]
    rgb += (shine * s.hero_light * (0.6 + 0.4 * hold))[:, None] * (0.75 * c["crystal"] + 0.35 * c["hot"])

"""A wiretap on an empty room. A loop of tape runs round the cube and records the ghost voice as it's sung: it
enters at the middle of the front and its hard lilac blocks travel round the floor square, while a flat level
band at ear height on the posts swells open whenever somebody who isn't there speaks. Quiet parts are just that,
drifting slowly upwards. At the drop the room answers: a second tape in mint plays the last two bars backwards round the top
square, the other way, and two level rings, one of each colour, pass through each other on the beat and burn
white where they meet. Later the rings tip over and wobble like a dropped plate, and the tape stutters.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9978220_Ghost_Voices_Original_Mix", "artist": "", "bpm": 120.0, "seconds": 266}
SWATCHES = {"lilac": "#b46cff", "mint": "#2cffa8", "white": "#f4f0ff", "room": "#2c1a66"}
LAP, FINE = 4, 16        # beats for a sound to go once round, and tape marks to a beat
LONG = LAP * FINE * 2


def setup(cube):
    at = Place(cube)
    lap = (0.25 - at.around) % 1.0                        # 0 in the middle of the front, growing to its right
    front = at.z > 0.70
    return {
        "hero": Hero("voice", 300, 1700), "score": Score(fade=False), "at": at, "front": front,
        "near": np.where(front, 1.0, 0.20).astype(np.float32),
        "mark": (lap * LAP * FINE).astype(int) % (LAP * FINE),
        "low": (at.y < -0.70), "high": (at.y > 0.70), "outer": at.z > 0.93,
        "tall": (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7),
        "tape": np.zeros(LONG, np.float32), "answer": np.zeros(LAP * FINE, np.float32),
        "wrote": 0.0, "peak": 0.0, "read": 0.0, "clock": 0.0, "hit": 0.0, "tick": 0.0, "wild": 0.0, "drift": 0.0, "swap": 0,
        "corner": np.flatnonzero(cube.corners & front), "bass": 0.0,
        "loud": 0.0, "full": 0.22, "up": False, "quiet": 0.0, "since": 0.0, "answers": 0, "usual": 0.4,
    }


def add(rgb, tone, amount):
    on = np.flatnonzero(amount > 0.004)
    if len(on):
        rgb[on] += np.outer(amount[on].astype(np.float32), tone)


def weight(f, s, m, step):
    """How heavy the low end is, from the raw sound. True on the frame the room answers.

    The empty room is five times quieter than the rest but has a beat too, so the usual ears take it for full weight.
    """
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        now = 0.4 * m.drive
    else:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16
        now = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    s["loud"] += (now - s["loud"]) * (1 - np.exp(-step / (0.12 if now > s["loud"] else 1.3)))
    s["full"] = max(0.22, s["loud"], s["full"] * np.exp(-step / 600))
    was = s["up"]
    s["up"] = s["loud"] > s["full"] * (0.36 if was else 0.55)
    s["since"] += step
    came = s["up"] and not was and (s["quiet"] > 8 or s["answers"] == 0)
    s["quiet"] = 0.0 if s["up"] else s["quiet"] + step
    if came:
        s["since"] = 0.0
        s["answers"] += 1
    return came


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, at, near = m.ear, s["at"], s["near"]
    if f.discontinuity:
        s["tape"][:] = 0
        s["answer"][:] = 0
        s.update(wrote=0.0, peak=0.0, read=0.0, clock=0.0, hit=0.0, tick=0.0, wild=0.0, drift=0.0, loud=0.0, full=0.22, up=False,
                 quiet=0.0, since=0.0, answers=0)
    step = f.dt / m.span
    came = weight(f, s, m, step)
    s["clock"] += step
    alive = min(1.0, 3 * f.energy)
    s["hit"] = 1.0 if ear.beat else s["hit"] * np.exp(-step / 0.4)
    s["tick"] = 1.0 if ear.snap else s["tick"] * np.exp(-step / 0.35)
    s["bass"] += (ear.rumble - s["bass"]) * (1 - np.exp(-step / 0.1))
    if came:
        s["clock"] = 0.0
    up = s["up"]
    s["wild"] += (up - s["wild"]) * (1 - np.exp(-step / (0.06 if up else 0.8)))
    wild, calm = s["wild"], 1 - s["wild"]
    hit, tick, clock = s["hit"], s["tick"], s["clock"]
    scene = int(s["since"] // 32) % 4 if up else 0
    first, second = (c["mint"], c["lilac"]) if s["answers"] > 1 and wild > 0.5 else (c["lilac"], c["mint"])

    # --- the tape: her level, written down sixteen times a beat
    s["peak"] = max(s["peak"], h.level * (1.0 if h.on else 0.5))
    s["wrote"] += step * FINE
    n = min(int(s["wrote"]), LONG)
    if n:
        s["wrote"] -= int(s["wrote"])
        s["tape"][n:] = s["tape"][:-n].copy()
        s["tape"][:n] = s["peak"]
        s["peak"] = 0.0
    if ear.beat and ear.beats % 8 == 0 or came:         # the room keeps two bars and says them back
        s["answer"][:] = s["tape"][:LAP * FINE]
    mark = s["mark"]
    if scene == 2 and wild > 0.5:                         # the tape catches: half-beat bites
        mark = mark // 8 * 8
    said = s["tape"][mark]
    s["read"] += step * FINE
    back = s["answer"][(mark + int(s["read"])) % (LAP * FINE)]

    # --- the empty room: a hum along the outer strips, and its walls when the bass leans on them
    hum = s["outer"] & (s["low"] | s["high"] & (wild > 0.5))
    add(rgb, c["room"], hum * (0.55 + 0.45 * np.sin(0.4 * clock)) * alive)
    if wild > 0.02:
        lean = s["tall"] & (at.up < 0.08 + 0.55 * s["bass"]) & s["front"]
        add(rgb, c["room"], lean * 1.0 * wild)

    # --- the two tapes, as hard blocks: louder is thicker as well as brighter
    s["usual"] += (h.level - s["usual"]) * (1 - np.exp(-step / 12))
    bar, gap = max(0.25, s["usual"]), mark % 8 < 6
    speak = np.clip((said - bar) * 6, 0, 1) * gap
    reply = np.clip((back - bar) * 6, 0, 1) * gap
    pulse = 0.45 + 0.35 * hit * wild + 0.15 * calm
    add(rgb, first, s["low"] * speak * near * pulse * alive)
    add(rgb, second, s["high"] * reply * near * pulse * wild)
    if calm > 0.02:                                       # in the quiet, only a ghost of it overhead
        add(rgb, c["lilac"], s["high"] * np.clip((s["tape"][LAP * FINE + mark] - 0.45) * 4, 0, 1) * near * 0.28 * calm * alive)

    # --- the rings
    if wild > 0.02:
        beat = f.audio.beat if f.audio.bpm else clock % 1.0
        ease = beat * beat * (3 - 2 * beat)
        trip = (clock // 1 % 2 + ease) if scene != 3 else clock % 2.0
        level = 1.05 * np.cos(np.pi * trip)               # floor to top in a beat, and back
        tip = 0.0
        if scene in (1, 3):                               # a dropped plate
            level *= 0.45
            tip = 0.75
        a = np.pi / 2 * clock
        slope = tip * (at.x * np.cos(a) + at.z * np.sin(a))
        thick = 0.13 + 0.10 * hit
        one = np.abs(at.y - level - slope) < thick
        two = np.abs(at.y + level + slope) < thick
        meet = np.abs(at.y - level - slope) + np.abs(at.y + level + slope) < 0.62
        body = (0.55 + 0.4 * hit) * wild * near
        add(rgb, first, (one & ~two) * body)
        add(rgb, second, (two & ~one) * body)
        add(rgb, c["white"], (meet & s["tall"]) * body)

        # The snare tears the signal at the front corners
        if ear.snap:
            s["swap"] += 1
        idx = s["corner"]
        torn = (at.run[idx] + s["swap"]) % 3
        rgb[idx] *= 1 - 0.8 * tick * wild
        rgb[idx] += np.outer((torn == 0) * tick * wild, first) + np.outer((torn == 1) * tick * wild, second)

    # --- the hero: a flat line at ear height, on the front posts, that opens when she speaks
    s["drift"] = (s["drift"] + step / 64) % 1.0 if calm > 0.5 else s["drift"] * np.exp(-step / 4)
    ear_high = 0.10 + 0.55 * np.sin(np.pi * s["drift"])
    shape = 0.045 + (0.42 * calm + 0.24 * wild) * h.level * (0.6 + 0.4 * h.shine)
    off = np.abs(at.y - ear_high)
    band = s["tall"] & (off < shape)
    if wild > 0.02:
        rgb[band & s["front"]] *= 1 - 0.7 * h.level
    core = band & (off < 0.4 * shape + 0.02)
    lit = (0.35 + 0.65 * h.level) * alive
    add(rgb, first, band * near * lit)
    add(rgb, c["white"], (core & s["front"]) * lit * 0.8)
    # And at the middle of the front floor, where the sound goes onto the tape
    gate = s["low"] & s["front"] & (np.abs(at.x) < 0.05 + 0.22 * h.level)
    add(rgb, c["white"], gate * lit * 0.9)
    np.clip(rgb, 0, 1, out=rgb)

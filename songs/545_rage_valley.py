"""A valley drawn in contour lines, for a song that shouts down one.

Crimson lines are stacked up two opposite walls, steep as a V, with a black gap between them. The
growl is the hero: a hot jagged thing that lives in the gap along the valley floor, and every time it
opens its mouth the lines above it are torn into teeth. Kicks shove the walls inward and they spring
back. In a breakdown the walls sink away and only echoes climb them. The drop slams them together, the
lines crushed white where they meet, and then they spring apart. Every eight bars the ground changes:
a steep V, a valley that snakes, a ridge upside down, and a gorge that bites from top and bottom.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rage Valley", "artist": "Knife Party", "bpm": 128.0, "seconds": 299}
SWATCHES = {"crimson": "#e00018", "deep": "#5c0016", "crush": "#fff1ea", "growl": "#ff8a2a", "dusk": "#6a1034"}
KNOBS = {"steep": Knob(1.0, 0.4, 1.6), "growl": Knob(1.0, 0, 1.5)}
PADS = {"slam": Pad("fire", "crush"), "echo": Pad("fire", "crimson")}


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("bass", 55, 330), "score": Score(), "at": at,
        "side": np.where(at.x >= 0, 1.0, -1.0).astype(np.float32),
        "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "z": at.z.astype(np.float32),
        "gap": 0.2, "speed": 0.0, "climb": 0.0, "slam": 0.0, "rise": 0.45, "worm": 0.0,
        "echoes": [], "jaw": 0.0, "worm_to": 0.2,
        "loud": 0.0, "usual": 0.0, "most": 1e-3, "settled": 0.0, "landed": 99.0, "power": 0.6,
    }


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, dt, span, x, y, z = m.ear, f.dt, m.span, s["x"], s["y"], s["z"]
    beats = dt / span
    if f.discontinuity:
        s["echoes"].clear()
        s.update(gap=0.2, speed=0.0, slam=0.0)
    alive = min(1.0, 4 * f.energy)
    drive = m.drive
    scene = (m.scene + 3 * max(0, m.drops - 1)) % 4 if m.drops else 0
    jaws = scene == 3 and drive > 0.4  # the gorge bites from above and below
    s["jaw"] += (jaws - s["jaw"]) * (1 - np.exp(-beats / 0.4))

    # How loud this part is, against the last bar or so and against the loudest so far. Some of
    # the drops here come with no breakdown before them, just a sudden wall of sound.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    s["loud"] += (now - s["loud"]) * (1 - np.exp(-beats / 0.8))
    s["usual"] += (now - s["usual"]) * (1 - np.exp(-beats / 6))
    s["most"] = max(s["usual"], s["most"] * np.exp(-beats / 800), 1e-3)
    s["power"] += (np.clip((s["loud"] / s["most"] - 0.4) / 0.55, 0, 1) - s["power"]) * (1 - np.exp(-beats / 0.7))
    power = s["power"]
    s["settled"] += beats
    surge = ear.beat and s["settled"] > 16 and s["loud"] > max(1.28 * s["usual"], 0.45 * s["most"], 0.02)
    if surge or m.drop:
        s["settled"], s["landed"], s["power"] = 0.0, 0.0, 1.0
        s["echoes"].clear()
    s["landed"] += beats
    if s["landed"] < 16:  # the drums take a moment to be believed after a drop
        drive = max(drive, 0.9)

    # --- the walls: a heavy spring, shoved by every kick, slammed by the drop -----------
    sunk = min(1.0, m.calm / 24)
    rest = (0.30 - 0.46 * power) * drive + (1 - drive) * (0.35 + 0.40 * sunk)
    if m.drop or surge or f.pad["slam"].pressed:
        s["slam"], s["gap"], s["speed"] = 1.0, -0.75, 0.0
    elif ear.beat and drive > 0.4:
        s["speed"] -= 2.4 + 2.2 * power + 1.4 * (ear.beats % 4 == 0)
    pull = 5.2  # radians a beat
    step = min(beats, 0.12)
    s["speed"] += (pull * pull * (rest - s["gap"]) - 2 * 0.32 * pull * s["speed"]) * step
    s["gap"] = float(np.clip(s["gap"] + s["speed"] * step, -0.8, 0.95))
    s["slam"] *= np.exp(-beats / 1.6)
    slam = s["slam"]
    goal = 1.0 if m.drops else min(1.0, 0.45 + m.opened / 110)
    s["rise"] += (goal - s["rise"]) * (1 - np.exp(-beats / 2))

    # --- how far each light is into the rock ------------------------------------------
    j = s["jaw"]
    steep = f.knob["steep"]
    bend = 0.42 * np.sin(2.6 * y - 0.8 * s["climb"]) if scene == 1 else 0.0
    lean = (1 - y) / 2 if scene == 2 else (y + 1) / 2  # a ridge is a valley upside down
    vee = np.abs(x - bend) - s["gap"] - 1.15 * steep * lean
    if j > 0.02:  # teeth above and below: the posts open in the middle
        bite = np.abs(y) - 0.9 * s["gap"] - 0.42 - 0.18 * np.cos(np.pi * 3 * x)
        rock = vee * (1 - j) + bite * j
    else:
        rock = vee
    solid = np.clip(rock * 14, 0, 1)
    if s["rise"] < 0.99:
        solid = solid * np.clip((s["rise"] - (y + 1) / 2) * 12, 0, 1)

    # --- contour lines, torn into teeth by the growl ------------------------------------
    growl = h.level * alive * f.knob["growl"]
    s["climb"] += beats * (0.16 + 0.42 * drive + 0.9 * growl * drive) * (-1 if f.reverse else 1)
    teeth = np.abs((1.7 * (x + z) + 2.0 * y) % 1.0 - 0.5) * 2 - 0.5
    way = s["side"] if scene == 1 else 1.0  # one wall climbs as the other falls
    packed = 1.0 + 0.9 * slam
    line = packed * (1.15 * y + 1.25 * np.abs(x) - 0.7 * z) + 0.85 * growl * drive * teeth - way * s["climb"]
    line = np.abs(line % 1.0 - 0.5) * 2  # 0 in the middle of a line
    thick = (0.17 + 0.18 * growl + 0.18 * power + 0.10 * ear.thump) * drive + (0.19 - 0.10 * sunk) * (1 - drive)
    line = np.clip((thick - line) * 7, 0, 1) * solid
    depth = np.clip(rock, 0, 1)
    warm = line * (0.42 + 0.45 * power * drive + 0.35 * ear.thump * drive) * (1 - 0.35 * depth)
    rgb += c["crimson"] * (warm * alive)[:, None]
    rgb += c["deep"] * (solid * (1 - line) * (0.10 + 0.50 * max(0.0, growl - 0.75) * power) * alive)[:, None]

    # The lip of each wall, so the V can be read. The snare cracks along it.
    lip = np.clip(1.6 - np.abs(rock - 0.05) / 0.07, 0, 1)
    rgb += c["crimson"] * (lip * (0.30 + 0.5 * drive) * alive)[:, None]
    rgb += c["crush"] * (lip * ear.crack * drive * 0.95 * alive)[:, None]

    # --- echoes climb the walls when the drums are gone --------------------------------
    calm = 1 - drive
    if (ear.kick or ear.snap) and drive < 0.6 and (not s["echoes"] or s["echoes"][-1][0] > 0.6) or f.pad["echo"].pressed:
        s["echoes"] = s["echoes"][-4:] + [[-0.1, 1.0 if len(s["echoes"]) % 2 else -1.0]]
    for echo in s["echoes"]:
        echo[0] += beats * 0.75
        front = 1.35 * echo[0]
        ring = (y + 1) * 0.75 + 0.55 * (1 - np.abs(x)) + 0.25 * (1 - z) - front
        ring = np.clip(1.4 - np.abs(ring) / 0.09, 0, 1) + 0.25 * np.clip(1 + ring / 0.35, 0, 1) * (ring < 0)
        rgb += (c["crimson"] * 0.7 + c["crush"] * 0.3) * (ring * np.exp(-echo[0] / 1.7) * (0.25 + 0.75 * calm) * (1 - 0.65 * sunk)
                * (0.35 + 0.65 * (s["side"] == echo[1])) * alive)[:, None]
    s["echoes"] = [e for e in s["echoes"] if e[0] < 3.2]
    if calm > 0.05:  # dusk in the bottom of the valley
        mist = np.clip(-0.45 + 0.35 * ear.voice + 0.18 * np.sin(2 * x + 0.5 * s["climb"] * 6) - y, 0, 0.5) * 2
        rgb += c["dusk"] * (mist * calm * alive * 0.55)[:, None]

    # --- the slam: white where the two walls meet, burning back out to the posts ---------
    if slam > 0.02:
        reach = 1.25 * (1 - slam) + 0.18
        off = np.abs(y) if j > 0.5 else np.abs(x)
        crushed = np.clip((reach - off) * 6, 0, 1) * (0.35 + 0.65 * line)
        rgb += c["crush"] * (crushed * np.clip(1.5 * slam, 0, 1) * 1.1)[:, None]
    rgb *= m.light * np.clip(1.5 * s["loud"] / max(s["usual"], 1e-3) - 0.35, 0.2, 1)  # a hole before a drop is a hole here too

    # --- the growl itself, along the valley floor ---------------------------------------
    # It snaps to one side or the other on each note, further out the more it opens.
    if h.note:
        s["worm_to"] = -np.sign(s.get("worm_to", 1.0) or 1.0) * (0.12 + 0.5 * h.pitch)
    s["worm"] += (s.get("worm_to", 0.2) - s["worm"]) * (1 - np.exp(-beats / 0.12))
    long = 0.16 + 0.62 * growl
    low = np.clip((-0.62 + 0.45 * growl - y) * 8, 0, 1)
    if scene == 2 and drive > 0.4:  # under the ridge it hangs from the top
        low = np.maximum(low * 0.4, np.clip((y - 0.62 + 0.45 * growl) * 8, 0, 1))
    body = np.clip((long - np.abs(x - s["worm"])) * 9, 0, 1) * low * (0.35 + 0.65 * (z > -0.2))
    jag = 0.12 + 0.88 * (np.abs((3.2 * x + 3 * y + 2.2 * s["climb"]) % 1.0 - 0.5) < 0.31)
    loud = (0.25 + 0.95 * growl) * alive * m.hero_light * (0.45 + 0.55 * drive)
    rgb *= (1 - 0.85 * body * min(1.0, loud))[:, None]
    rgb += (c["growl"] + (c["crush"] - c["growl"]) * min(1.0, 0.45 * growl * h.pitch)) * (body * jag * loud)[:, None]
    f.light("slam", c["crush"], 0.2 + 0.8 * slam)

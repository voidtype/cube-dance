"""The moment a clutch starts to bite, and then the moment it grabs.

The front of the cube is a steel-blue disc turning hard on its pads. A dull bronze disc waits at the
back, not turning, and while the song is quiet it slides up the rails towards the blue one until they
touch, judder, smell of heat and part again. When the weight lands they lock: blue and bronze pads
wedge together into one plate that fills the whole cube and lurches round on every kick, jolts sideways
on the snare and glows white-hot along its joins with the bass. Every eight bars it changes gear: big
slow pads, a plate that slips and catches up, one that spins off its centre, and a stack squeezed flat.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Biting Point", "artist": "Chords", "bpm": 88.0, "seconds": 152}
SWATCHES = {"steel": "#2f7dff", "bronze": "#b8621b", "heat": "#ff5a10", "white": "#fff4e0"}
KNOBS = {"speed": Knob(1.0, 0.3, 2.0), "heat": Knob(1.0, 0, 1.5)}
PADS = {"grab": Pad("fire", "white"), "pedal": Pad("hold", "steel")}
TEETH = (2, 4, 3, 3)  # pads on each disc, for each gear


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("bass", 50, 300), "score": Score(fade=False), "at": at,
        "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "z": at.z.astype(np.float32),
        "near": ((at.z + 1) / 2).astype(np.float32), "front": np.clip((at.z - 0.72) * 12, 0, 1).astype(np.float32),
        "blue": 0.0, "bronze": 0.0, "rush": 0.0, "drag": 0.0, "grip": 0.0, "place": -1.0, "judder": 0.0,
        "shove": 0.0, "side": 1.0, "heat": 0.0, "clock": 0.0, "wobble": 0.0, "hits": 0, "grab": 0.0,
        "loud": 0.0, "usual": 0.0, "most": 0.40, "landed": 99.0, "locked": False, "touched": False, "squeeze": 0.0,
    }


def pads(turn, count, wide):
    """Blocks round a disc with hard sides, and the thin join where each one shoves the next."""
    way = (turn * count) % 1.0
    off = np.abs(way - 0.5) - wide / 2
    hard = 30.0 / count
    return np.clip(0.5 - off * hard, 0, 1), np.clip(1.6 - np.abs(way - 0.75) * 60.0 / count, 0, 1)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, dt, x, y, z = m.ear, f.dt, s["x"], s["y"], s["z"]
    beats = dt / m.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        s.update(grip=0.0, place=-1.0, judder=0.0, landed=99.0, locked=False, grab=0.0)

    # --- how hard the engine is pulling ---------------------------------------------
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    s["loud"] += (now - s["loud"]) * (1 - np.exp(-beats / 0.5))
    s["usual"] += (now - s["usual"]) * (1 - np.exp(-beats / 5))
    s["most"] = max(s["usual"], s["most"] * np.exp(-beats / 600), 0.40)
    power = float(np.clip((s["loud"] / s["most"] - 0.25) / 0.6, 0, 1))
    pulling = ear.rumble > 0.3 and s["loud"] > 0.56 * s["most"]
    s["landed"] += beats
    grab = m.drop or f.pad["grab"].pressed or pulling and not s["locked"] and s["landed"] > 12 and ear.beat
    if grab:
        s["landed"], s["grab"], s["rush"], s["hits"], s["judder"] = 0.0, 1.0, 1.0, 0, 1.0
        s["side"] = -s["side"]
    # A chorus can start with nothing under it. Then the plates only bite for a moment.
    s["locked"] = (pulling or s["locked"] and s["loud"] > 0.48 * s["most"] or s["landed"] < 5) and not f.pad["pedal"].held
    pedal = float(np.clip((3.4 - m.togo) / 1.5, 0, 1)) if m.togo < 3.4 and s["landed"] > 8 else 0.0
    if ear.beat:
        s["hits"] += 1
    gear = (s["hits"] // 16) % 4 if s["locked"] else 0
    changing = s["locked"] and s["hits"] % 16 == 15 and s["landed"] > 8  # the pedal goes down between gears
    count = TEETH[gear]

    # --- the two discs --------------------------------------------------------------
    s["clock"] = (s["clock"] + beats / 8) % 1.0 if not s["locked"] else 0.0
    slide = np.clip((s["clock"] - 0.15) / 0.6, 0, 1)
    slide = slide * slide * (3 - 2 * slide)
    if s["clock"] > 0.93:
        slide = 1 - (s["clock"] - 0.93) / 0.07
    goal = 1.0 if s["locked"] else (0.96 * slide if m.drops or m.since < 900 else 0.35 * slide)
    goal *= 1 - 0.8 * pedal
    goal -= 0.35 * changing
    s["grip"] += (goal - s["grip"]) * (1 - np.exp(-beats / (0.06 if goal > s["grip"] and s["locked"] else 0.2)))
    grip = s["grip"]
    biting = float(np.clip((grip - 0.8) / 0.12, 0, 1))
    if biting > 0.5 and not s["touched"]:
        s["judder"] = 1.0
    s["touched"] = biting > 0.3
    s["judder"] *= np.exp(-beats / 0.9)
    if ear.kick:
        s["rush"] = 1.0
    if ear.snap and s["locked"]:
        s["shove"], s["side"] = 1.0, -s["side"]
    s["rush"] *= np.exp(-beats / 0.22)
    s["shove"] *= np.exp(-beats / 0.30)
    s["grab"] *= np.exp(-beats / 1.3)
    s["wobble"] = (s["wobble"] + beats * 7) % 1.0
    shake = 0.022 * np.sin(TAU * s["wobble"]) * (s["judder"] * biting + 0.35 * h.level * (gear == 1))
    pull = f.knob["speed"] * way
    turn = pull * beats * (0.10 + 0.05 * power + 0.42 * s["rush"] * (0.35 + 0.65 * s["locked"]) + 0.12 * pedal) * alive
    s["blue"] = (s["blue"] + turn) % 1.0
    if s["locked"]:
        behind = (s["blue"] - s["bronze"] + 0.5) % 1.0 - 0.5
        # In second gear it slips, and only the snare makes it catch up
        s["drag"] = 1 - np.exp(-beats / 0.05) if gear != 1 or s["shove"] > 0.55 else 0.0
        s["bronze"] = (s["bronze"] + behind * s["drag"]) % 1.0
    else:
        s["bronze"] = (s["bronze"] + turn * 0.7 * biting * (0.5 + 0.5 * np.sin(TAU * s["wobble"]))) % 1.0

    off = 0.55 * s["side"] * (1 - s["shove"] * 0.5) if gear == 2 else 0.30 * s["side"] * s["shove"]
    angle = np.arctan2(y, x - off) / TAU
    lock = float(s["locked"]) * grip
    twist = 0.10 * (1 - z) * lock  # locked, the plate runs right through the cube with a slant to it
    wide = 0.26 + 0.05 * power * lock + 0.07 * ear.thump * lock
    on_blue, edge_blue = pads(angle - s["blue"] + shake + twist, count, wide)
    on_bronze, edge_bronze = pads(angle - s["bronze"] + 0.5 / count - shake + twist, count, wide)
    if gear == 3 and s["locked"]:  # a stack of plates between the pads, squeezed flat by the kick
        s["squeeze"] += (1 - s["squeeze"]) * (1 - np.exp(-beats / 0.3))
        flat = y * (1.6 + 1.5 * s["rush"]) + 0.35 * s["shove"] * s["side"]
        stack = (flat + 2 * way * s["blue"]) % 1.0
        post = np.abs(y) < 0.8
        on_blue = np.where(post, stack < 0.36, on_blue)
        on_bronze = np.where(post, (stack > 0.5) & (stack < 0.86), on_bronze)
        seam = np.abs(stack - 0.43) < 0.05
        edge_blue = np.where(post, seam, edge_blue)
        edge_bronze = np.where(post, seam, edge_bronze)

    near, front = s["near"], s["front"]
    through = near * near * (0.65 + 0.35 * power)
    held = 1 - 0.75 * pedal
    # Blue: always turning on the crowd's side
    where = front * (1 - lock) + lock * np.maximum(front, 0.62 * through)
    level = (0.38 + 0.22 * power + 0.45 * s["rush"]) * held
    rgb += c["steel"] * (on_blue * where * level * alive * 1.15)[:, None]
    # Bronze: a plate sliding up the rails, dull until it grips
    far = np.abs(z - (2 * grip - 1))
    sheet = np.clip((0.24 - far) * 14, 0, 1)
    glow = min(1.0, s["heat"])
    metal = c["bronze"] + (c["heat"] - c["bronze"]) * 0.8 * glow
    if lock < 0.99:
        body = sheet * (0.35 + 0.65 * on_bronze) + 0.45 * front * on_bronze * biting
        rgb += metal * (body * (1 - lock) * (0.62 + 0.25 * grip) * alive * (1 - 0.4 * pedal))[:, None]
    rgb += metal * (on_bronze * where * lock * level * alive * 1.25)[:, None]

    # --- heat: the joins glow with the bass, wherever the two are rubbing ---------------
    rub = biting * (0.35 + 0.65 * s["judder"]) if not s["locked"] else (0.25 + 0.75 * h.level)
    s["heat"] += (min(1.0, rub * (0.6 + 0.4 * power)) - s["heat"]) * (1 - np.exp(-beats / (0.7 if rub > s["heat"] else 2.5)))
    joins = np.maximum(edge_blue, edge_bronze * (gear in (1, 3)))
    hot = joins * where * rub * f.knob["heat"] * alive * held
    rgb *= (1 - 0.7 * np.clip(hot, 0, 1))[:, None]
    rgb += (c["heat"] + (c["white"] - c["heat"]) * min(1.0, 0.45 * h.level * lock + s["shove"] * 0.5)) * (hot * 1.1)[:, None]
    if not s["locked"] and biting > 0.02:  # the smell of it, drifting up off the bottom rail
        haze = np.clip(0.2 + 0.5 * np.sin(3 * x + TAU * s["blue"] * 2) - np.abs(y + 1 - 1.6 * (s["clock"] - 0.6) * 2.5), 0, 0.5)
        rgb += c["heat"] * (haze * front * biting * alive * 0.8)[:, None]

    # The grab itself: every pad welded white, from the middle of the front outwards
    if s["grab"] > 0.03:
        weld = np.maximum(on_blue, on_bronze) * np.clip((1 - s["grab"]) * 5 - (1 - near) * 2, 0, 1)
        rgb += c["white"] * (weld * s["grab"] ** 3 * 0.6 * (0.4 + 0.6 * power))[:, None]
    rgb *= 1 - 0.55 * pedal * (m.togo < 2.2)
    f.light("grab", c["white"], 0.2 + 0.8 * s["grab"])

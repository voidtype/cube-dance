"""A syringe, a poison, and a race between them.

The front left post is the syringe: a clear mint dose with a white plunger on it. Black-violet poison
seeps along the edges from the farthest corner of the cube and takes the front a rail at a time, while
the dose fills drop by drop. The drop of the song slams the plunger. Mint races through the same veins
and drives the poison back, and from then on every kick is another push. The riff is the cure working:
each note stamps one hard block of white-mint on the front. The fight changes every eight bars: the pump,
a tug of war along one line, needles in all four corners, and two streams running past each other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Antidote - Extended", "artist": "Swedish House Mafia, Knife Party", "bpm": 128.0, "seconds": 373}
SWATCHES = {"mint": "#1effa0", "clear": "#e8fff4", "poison": "#6a12e0", "bruise": "#2c0670", "edge": "#d030ff"}
KNOBS = {"dose": Knob(1.0, 0.3, 1.5), "poison": Knob(1.0, 0, 1.5)}
PADS = {"inject": Pad("fire", "mint"), "relapse": Pad("hold", "poison")}
STAMPS = (0, 3, 6, 1, 4, 7, 2, 5)  # where the riff's blocks land, going round the front


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    vein = ((1 + x) + (1 + y) + (1 - z)) / 2  # edges from the needle, 3 at the far corner
    square = (np.arctan2(y, x) / TAU * 8 + 0.5) % 8  # eight blocks round the front, one in each corner
    return {
        "hero": Hero("lead", 380, 1000), "score": Score(), "x": x, "y": y, "z": z, "vein": vein.astype(np.float32),
        "needles": np.where(np.abs(y) > 0.9, (1 + y) / 2 + np.maximum(1 - np.abs(x), 1 - np.abs(z)) * 0.6, (1 + y) / 2).astype(np.float32),
        "barrel": (at.x < -0.72) & (at.z > 0.72), "front": np.clip((z - 0.70) * 12, 0, 1).astype(np.float32),
        "near": (0.45 + 0.55 * np.clip(z * 3 + 0.5, 0, 1)).astype(np.float32),
        "block": square.astype(np.float32), "ragged": (0.16 * np.sin(5 * x + 3 * y) + 0.22 * (at.lane - 0.5)).astype(np.float32),
        "dose": 0.3, "plunge": 0.0, "creep": 0.5, "waves": [], "ooze": 0.0, "rush": 99.0, "lunge": 0.0, "line": 1.5,
        "stamps": [], "count": 0, "drips": [], "on": 0.0, "loud": 0.0, "most": 0.42, "stream": 0.0, "flank": 0,
    }


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        for name in ("waves", "stamps", "drips"):
            s[name].clear()
        s.update(rush=99.0, creep=0.5, lunge=0.0)
    vein, y, near, front, barrel = s["vein"], s["y"], s["near"], s["front"], s["barrel"]

    # --- is the medicine running? -----------------------------------------------------
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    s["loud"] += (now - s["loud"]) * (1 - np.exp(-beats / 0.6))
    s["most"] = max(s["loud"], s["most"] * np.exp(-beats / 900), 0.42)
    goal = float(np.clip((s["loud"] / s["most"] - 0.72) / 0.12, 0, 1)) * (ear.rumble > 0.12)
    inject = m.drop or f.pad["inject"].pressed
    if inject:
        s["rush"], s["plunge"], s["on"] = 0.0, 1.0, 1.0
        s["stamps"].clear()
    s["rush"] += beats
    if s["rush"] < 6:
        goal = 1.0
    s["on"] += (goal - s["on"]) * (1 - np.exp(-beats / (0.4 if goal > s["on"] else 1.2)))
    on = s["on"] * (1 - 0.8 * f.pad["relapse"].held)
    sick = 1 - on
    fight = (m.scene + max(0, m.drops - 1)) % 4 if m.drops and s["rush"] > 30 else 0

    # --- the poison -----------------------------------------------------------------------
    worst = 0.75 + 1.75 * min(1.0, m.calm / 72) if m.calm > 1 else 0.55 + 1.1 * min(1.0, m.opened / 56)
    target = worst * sick + (0.85 + 0.35 * ear.rumble) * on
    s["creep"] += (target - s["creep"]) * (1 - np.exp(-beats / (3.0 if target > s["creep"] else 0.7)))
    if ear.snap or ear.beat and sick > 0.6:
        s["lunge"] = 1.0
    s["lunge"] *= np.exp(-beats / 0.45)
    s["ooze"] += beats * way * (0.10 + 0.22 * on)
    reach = 3 - vein + s["ragged"] - s["creep"] - 0.20 * s["lunge"]  # below 0 is poisoned
    taken = np.clip(-reach * 10, 0, 1)
    clots = np.sin(TAU * (vein * 1.6 + s["ooze"] + s["ragged"] * 1.5)) + 0.35 * np.sin(TAU * (vein * 3.7 - 1.3 * s["ooze"]))
    clots = np.clip(clots * 3 + 0.4, 0, 1)
    tip = np.clip(1.4 - np.abs(reach + 0.05) / 0.09, 0, 1)
    if fight in (1, 3) and on > 0.5:
        taken = taken * 0  # those two draw their own
        tip = tip * 0
    ill = f.knob["poison"] * alive * near
    rgb += c["poison"] * (taken * clots * ill * (0.42 + 0.25 * s["lunge"]))[:, None]
    rgb += c["bruise"] * (taken * (1 - clots) * ill * 0.42)[:, None]
    rgb += c["edge"] * (tip * ill * (0.45 + 0.55 * s["lunge"]))[:, None]

    # --- the medicine --------------------------------------------------------------------
    if ear.beat and on > 0.4:
        s["plunge"] = 1.0
        s["flank"] += 1
        s["waves"] = s["waves"][-3:] + [[0.0, s["flank"]]]
    s["plunge"] *= np.exp(-beats / 0.25)
    s["stream"] += beats * way * 0.5 * (0.6 + 0.8 * s["plunge"])
    mint = np.zeros_like(vein)
    head = np.zeros_like(vein)
    for wave_ in s["waves"]:
        wave_[0] += beats
        at = 1.45 * wave_[0]
        if fight == 2:  # four needles: left posts and right posts take turns, and meet along the top
            behind = at * 0.8 - s["needles"]
            pick = np.where((s["x"] > 0) == bool(wave_[1] % 2), 1.0, 0.16)
        else:
            behind = at - vein
            pick = 1.0
        body = np.clip(behind * 14, 0, 1) * np.clip((0.44 - behind) * 6, 0, 1) * pick
        mint = np.maximum(mint, body)
        head = np.maximum(head, np.clip(1.3 - np.abs(behind - 0.05) / 0.06, 0, 1) * pick)
    s["waves"] = [w for w in s["waves"] if w[0] < 3.0]
    if on > 0.02 and fight in (0, 2):
        tint = near * on * alive * f.knob["dose"]
        rgb *= (1 - 0.9 * mint * on)[:, None]
        rgb += c["mint"] * (mint * tint * (0.72 + 0.3 * ear.rumble))[:, None]
        rgb += c["clear"] * (head * tint * 0.65)[:, None]
    elif on > 0.02 and fight == 1:  # a tug of war: the kick shoves the line, the poison creeps back
        s["line"] += beats * -1.1
        if ear.beat:
            s["line"] = min(2.6, s["line"] + 0.95 + (0.55 if ear.beats % 4 == 0 else 0.0))
        s["line"] = max(0.7, s["line"])
        gap = vein + 0.4 * s["ragged"] - s["line"]
        good = np.clip(-gap * 12, 0, 1) * ((vein * 1.9 - 1.4 * s["stream"]) % 1.0 < 0.50)
        bad = np.clip(gap * 12, 0, 1) * ((vein * 1.9 + 0.7 * s["stream"]) % 1.0 < 0.44)
        clash = np.clip(1.5 - np.abs(gap) / 0.07, 0, 1)
        tint = near * on * alive
        rgb += c["mint"] * (good * tint * (0.55 + 0.35 * s["plunge"]))[:, None]
        rgb += c["poison"] * (bad * tint * (0.60 + 0.4 * ear.rumble))[:, None]
        rgb += c["clear"] * (clash * tint * (0.6 + 0.5 * s["plunge"]))[:, None]
    elif on > 0.02:  # two streams running past each other, mint gaining a little on every kick
        one = (vein * 1.0 - s["stream"]) % 1.0
        two = (vein * 1.0 + s["stream"]) % 1.0
        good = np.clip((0.34 + 0.16 * s["plunge"] - one) * 14, 0, 1)
        bad = np.clip((0.26 - two) * 14, 0, 1) * (1 - good)
        meet = good * np.clip((0.26 - two) * 14, 0, 1)
        tint = near * on * alive
        rgb += c["mint"] * (good * tint * 0.85)[:, None]
        rgb += c["poison"] * (bad * tint * 1.0)[:, None]
        rgb += c["clear"] * (meet * tint * 0.7)[:, None]

    # The first push: one wave through everything, burning the poison off ahead of it
    if s["rush"] < 6:
        far = 1.5 * s["rush"]
        cured = np.clip((far - vein) * 9, 0, 1)
        burn = np.clip(1.4 - np.abs(vein - far) / 0.16, 0, 1)
        flood = cured * np.clip(1.25 - 0.22 * s["rush"], 0, 1) * ((vein * 2.2 - 3 * s["rush"]) % 1.0 < 0.52)
        rgb *= (1 - 0.95 * cured * np.clip(1.6 - 0.4 * s["rush"], 0, 1))[:, None]
        rgb += c["mint"] * (flood * near * 0.95)[:, None]
        rgb += c["clear"] * (burn * near * 1.1)[:, None]
    rgb *= m.light

    # --- the syringe, on the crowd's left ----------------------------------------------------
    s["dose"] += ((0.18 + 0.74 * min(1.0, max(m.calm, 0.6 * m.opened * (m.drops == 0)) / 56)) - s["dose"]) * (1 - np.exp(-beats / 2)) if on < 0.5 else 0.0
    if on >= 0.5:  # four pushes to a refill, a quarter of the dose on each beat
        left = 0.0 if s["rush"] < 3 else (3 - ear.beats % 4) / 4 + 0.10
        s["dose"] += (left - s["dose"]) * (1 - np.exp(-beats / 0.10))
    up = (y + 1) / 2
    top = 0.10 + 0.78 * s["dose"]
    marks = 0.35 + 0.65 * ((up * 9) % 1.0 < 0.76)  # the scale on the glass
    liquid = np.clip((top - up) * 26, 0, 1) * marks * barrel
    plug = np.clip(1.5 - np.abs(up - top - 0.05) / 0.035, 0, 1) * barrel
    rod = ((up > top + 0.05) & barrel) * 0.10
    glass = min(1.0, alive + 0.1) * m.hero_light * (1 - 0.25 * on)
    rgb *= (1 - barrel * (0.90 * sick + 0.45 * on))[:, None]
    rgb += c["mint"] * (liquid * glass * (0.62 + 0.30 * ear.voice + 0.25 * s["plunge"]))[:, None]
    rgb += c["clear"] * ((plug + rod) * glass)[:, None]
    # Drop by drop, every note of the quiet parts falls into the dose
    if h.note and on < 0.5:
        s["drips"] = s["drips"][-4:] + [1.0]
    fallen = []
    for drip in s["drips"]:
        drip -= beats * 0.9
        if drip > top:
            fallen.append(drip)
            rgb += c["clear"] * (np.clip(1.5 - np.abs(up - drip) / 0.045, 0, 1) * barrel * m.hero_light)[:, None]
    s["drips"] = fallen

    # --- the riff: one hard block of cure for each note ------------------------------------------
    if h.note and on > 0.3 and s["rush"] > 1.5:
        s["count"] += 1
        s["stamps"] = s["stamps"][-2:] + [[0.0, STAMPS[s["count"] % 8]]]
    for one in s["stamps"]:
        one[0] += 0.0 if h.on and one is s["stamps"][-1] else beats
        glow = np.exp(-one[0] / 0.30)
        if glow < 0.04:
            continue
        off = np.abs((s["block"] - 0.5 - one[1] + 4) % 8 - 4)
        cell = np.clip((0.47 - off) * 16, 0, 1) * front
        rgb *= (1 - 0.85 * cell * glow)[:, None]
        rgb += (c["clear"] * 0.65 + c["mint"] * 0.35) * (cell * glow * m.hero_light * alive * 1.05)[:, None]
    s["stamps"] = [one for one in s["stamps"] if one[0] < 1.4]
    f.light("inject", c["mint"], 0.2 + 0.8 * s["dose"])

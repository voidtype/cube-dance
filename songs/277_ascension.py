"""Climbing out of the atmosphere. The cube is six shells of air. Every eight bars of beat the
top one left flares, goes from blue to black, and comes back as stars.

1. The climber (hero): each note of the lead burns one amber step higher on the next post, a
   spiral stair whose old steps cool to red. At the top it starts again from the ground.
2. The air: tilted blades of cloud that fall past, seen only in the shells still left. The
   floor of space is a hard cyan line. Breakdowns cut the engine: clouds float, stars show.
3. First drop: the sound barrier. Ice-white shock cones tear down past the frame, then the
   stages part: two sheets fly away from a burning gap.
4. Second drop: orbit. The curved blue limb of a planet far bigger than the cube rolls round
   it, with the sun riding its rim. Once the air is gone the star shells turn against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, skin, turned

API = 1
SONG = {"title": "Ascension", "artist": "KOAN Sound", "bpm": 172, "seconds": 272}
SWATCHES = {"air": "#0a4dff", "deep": "#1a0f9c", "line": "#38e1ff", "ice": "#d8f4ff",
            "burn": "#ff9a1f", "cool": "#c81e00", "star": "#fff3dc"}
KNOBS = {"stars": Knob(1.0, 0, 1.6), "air": Knob(1.0, 0, 1.5), "climb": Knob(1.0, 0.2, 2.5)}
PADS = {"shock": Pad("fire", "ice"), "orbit": Pad("hold", "air")}
SHELLS, CELLS, STEPS, TAU = 6, 150, 5, 2 * np.pi
SPIRAL = (0, 1, 2, 3)


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "around"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    up = np.clip(at.up, 0, np.float32(0.9999))
    shell = (up * SHELLS).astype(int)
    # Sky longitude leans with height, so stars slide up the posts as well as along the rails
    sky = at.around + 0.17 * at.y
    row = cube.rng.random((SHELLS, CELLS))
    pick = np.where(row < 0.085, 0.45 + 0.55 * cube.rng.random((SHELLS, CELLS)), 0)
    step = [np.flatnonzero((at.quarter == SPIRAL[i % 4]) & (np.abs(at.x) > 0.72) & (np.abs(at.z) > 0.72)
                           & (np.abs(up - (i + 0.5) / STEPS) < 0.5 / STEPS)) for i in range(STEPS)]
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "up": up, "shell": shell, "sky": sky, "pick": pick.astype(np.float32), "step": step,
            "heat": np.zeros(STEPS), "foot": 0, "gone": 0, "flare": 9.0, "beats": 0, "fall": 0.0,
            "turn": np.zeros(SHELLS), "roll": 0.0, "shock": 9.0, "kick": 0.0, "side": 0, "orbit": 0.0}


def render(f, rgb):
    v, k, c = f.state, f.knob, f.colour
    h, g, up, xyz = v["hero"], v["at"], v["up"], v["xyz"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v["heat"][:] = 0
        v.update(gone=0, beats=0, flare=9.0, shock=9.0, kick=0.0)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    # --- how high we are: a shell of air is lost every eight bars
    if s.ear.beat and s.drive > 0.4:
        v["beats"] += 1
        if v["beats"] % 32 == 0:
            v["gone"], v["flare"] = min(v["gone"] + 1, 2 * SHELLS), 0.0
    if s.drop:
        v["gone"] = max(v["gone"], 3 if s.drops == 1 else SHELLS)
        v["flare"], v["shock"], v["beats"] = 0.0, 0.0 if s.drops == 1 else 9.0, 0
    if f.pad["shock"].pressed:
        v["shock"] = 0.0
    v["flare"] += beats
    v["shock"] += beats
    gone = v["gone"]
    left = max(0, SHELLS - gone)
    floor = left / SHELLS  # above this is space
    storm = s.storm if s.drops else 0.0
    v["fall"] += way * beats * k["climb"] * (0.035 + 0.13 * s.drive)
    v["roll"] += way * beats * (0.02 + 0.05 * storm)
    orbiting = max(float(f.pad["orbit"].held), storm * (s.drops >= 2))

    # --- space: hard little stars, shells turning against each other once the air is gone
    spin = np.where(np.arange(SHELLS) >= 2 * SHELLS - gone, 0.012, 0.0018)
    v["turn"] = (v["turn"] + way * beats * spin * np.where(np.arange(SHELLS) % 2, 1, -1)) % 1
    where = (v["sky"] + v["turn"][v["shell"]]) % 1 * CELLS
    cell = where.astype(int)
    twinkle = 0.75 + 0.25 * np.sin(cell * 2.4 + 0.35 * v["fall"] * TAU)
    stars = v["pick"][v["shell"], cell] * twinkle
    fresh = v["shell"] == left  # the shell just lost waits in the dark before its stars come
    stars = stars * (up >= floor) * np.where(fresh, np.clip((v["flare"] - 5) / 4, 0, 1), 1.0)
    lit = np.flatnonzero(stars)
    rgb[lit] += (stars[lit] * k["stars"] * (0.8 - 0.3 * storm))[:, None] * c["star"]

    # --- air: three tilted blades of cloud falling through what's left
    if left:
        below = up < floor
        air = np.zeros(len(up), np.float32)
        for i in range(3):
            lean = TAU * i / 3 + 0.6 * v["roll"]
            tilt = up + 0.16 * (g.x * np.cos(lean) + g.z * np.sin(lean))
            gap = (tilt + v["fall"] + i / 3) % 1.0
            air = np.maximum(air, (gap < 0.075) * (1.0 - 0.22 * i))
        air *= below * k["air"] * (0.55 + 0.35 * s.ear.rumble) * (1 - 0.65 * storm)
        on = np.flatnonzero(air)
        high = 0.6 * up[on, None]
        rgb[on] += air[on, None] * (c["air"] * (1 - high) + c["deep"] * high)
        # The edge of space, one hard line
        line = np.abs(up - floor + 0.008) < 0.014
        rgb[line] += c["line"] * (0.45 + 0.3 * s.ear.thump) * (1 - 0.5 * storm)
    if v["flare"] < 5 and gone <= SHELLS:  # it burns off from its rim downwards, then black
        q = v["flare"] / 5
        rim = floor + (1 - q) / SHELLS
        lost = (up >= floor) & (up < rim) & fresh
        rgb[lost] += c["line"] * 0.8 * (1 - q) ** 0.6

    # --- engine: beats burn under two opposite feet, snares under the other two
    v["kick"] *= np.exp(-beats / 0.35)
    if s.ear.beat or s.ear.snap:
        v["kick"], v["side"] = 1.0, 0 if s.ear.beat else 1
    burn = (g.quarter % 2 == v["side"]) & (np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8) & (up < 0.17 * v["kick"])
    rgb[burn] += c["cool"] * 0.9 * v["kick"] * s.drive

    # --- the drops
    if storm > 0.02 and not orbiting or v["shock"] < 4:
        if s.scene % 2 == 0 or v["shock"] < 4:
            # Sound barrier: shock cones tear down past the frame, a new one every two beats
            q = (v["shock"] if v["shock"] < 4 else s.ear.beats % 2 + min(f.audio.beat, 0.999)) % 2 / 2
            p = turned(xyz, v["roll"] * TAU, 0, 0.42)
            wide = np.hypot(p[:, 0], p[:, 2])
            power = max(storm, 0.6)
            for late in (0, 1):  # the last one is still leaving as the next arrives
                behind = 1.9 - 2.5 * (q + late) - p[:, 1] - wide / 0.9  # metres behind the skin
                rgb += (np.clip(1.6 - np.abs(behind) / 0.09, 0, 1) * power)[:, None] * c["ice"]
                wake = (behind > 0.16) & (behind < 0.75) & (behind * 7 % 1.0 < 0.6)
                rgb += (wake * (1 - behind) * power)[:, None] * c["air"]
        else:
            # Stages part over four beats, two sheets leaving a burning gap
            q = (s.ear.beats % 4 + min(f.audio.beat, 0.999)) / 4
            p = turned(xyz, v["roll"] * TAU, 0.45, 0.3)
            away = np.abs(p[:, 1])
            gap = 0.08 + 1.5 * q ** 0.7
            rgb += (skin(away - gap, 0.24) * storm)[:, None] * c["ice"]
            rgb += ((away < 0.45 * (1 - q) ** 1.5) * storm)[:, None] * c["burn"]
    if orbiting > 0.02:
        # A planet far bigger than the cube: only its rim cuts the frame, rocking on each beat
        a = v["roll"] * TAU
        rise = 0.35 * np.sin(0.5 * a) + 0.10 * s.ear.thump
        far = np.array([2.3 * np.cos(a), -1.5 + rise, 2.3 * np.sin(a)], np.float32)
        d = ball(xyz - far, 2.75)
        limb = np.clip(1.5 - np.abs(d) / 0.11, 0, 1)
        haze = (d < 0) & (d > -0.95) & (((d + 3) * 5 + v["fall"] * 2) % 1.0 < 0.55)
        rgb += (limb * orbiting)[:, None] * c["line"]
        rgb += (haze * orbiting)[:, None] * c["air"]
        # The sun rides the rim, a disc with a hard side
        b = (s.ear.beats + min(f.audio.beat, 0.999)) / 16 * TAU
        side = np.array([-np.sin(a), 0, np.cos(a)], np.float32)
        out = -far / np.linalg.norm(far)
        ray = out + 0.55 * np.sin(b) * side + np.array([0, 0.3 * np.cos(b), 0], np.float32)
        sun = far + 2.75 * ray / np.linalg.norm(ray)
        near = np.linalg.norm(xyz - sun, axis=1)
        disc = near < 0.42 + 0.14 * s.ear.thump
        rgb[disc] = rgb[disc] * (1 - orbiting) + c["burn"] * orbiting
        if s.scene % 2:  # and later its light crosses the cube as one thin blade
            blade = np.abs(xyz @ side - 1.5 * np.sin(b + 1.6)) < 0.05
            rgb[blade & (d > 0)] += c["burn"] * 0.7 * orbiting

    rgb *= s.light * (1 - (0.45 - 0.25 * storm) * h.shine)

    # --- the climber, last and on top
    v["heat"] *= np.exp(-beats / 1.3)
    if h.note:
        v["foot"] = (v["foot"] + 1) % STEPS
        v["heat"][v["foot"]] = 1.0
    if h.on:
        v["heat"][v["foot"]] = max(v["heat"][v["foot"]], 0.55 + 0.45 * h.level)
    for i, hot in enumerate(v["heat"]):
        if hot > 0.03:
            glow = c["ice"] * max(0, hot - 0.8) * 2 + c["burn"] * hot + c["cool"] * (1 - hot) * min(1, 2 * hot)
            rgb[v["step"][i]] = np.minimum(1, glow) * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)

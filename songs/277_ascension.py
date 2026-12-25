"""Climbing out of the atmosphere. The cube is six shells of air. Every eight bars of beat the
top one left flares, goes from blue to black, and comes back as stars.

1. The climber (hero): each note of the lead burns one amber step higher on the next post, a
   spiral stair whose old steps cool to red. At the top it starts again from the ground.
2. The air: tilted blades of cloud that fall past, seen only in the shells still left. The
   floor of space is a hard cyan line. Exhaust runs out over
   the ground on each beat. Two solid contrails wrap the frame, one on each side, blue in the
   air and ice above it, longer with every shell. Breakdowns cut the engine: clouds float.
3. First drop: the sound barrier. A cyan shock cone from above and a burning one from below slam
   through each other, ice-white only where they cross, and strike solid ice along the floor
   and up one foot, then the other. Then the stages part round a burning gap. In the verses after it the spent stages tumble down past the frame, cooling to red.
4. Second drop: orbit. The curved blue limb of a planet far bigger than the cube rolls round
   it, with the sun riding its rim. In the quiet after it a black world with one lit crescent
   slides past the stars.
5. Third drop, even if the deck came in late: eclipse. A sun bursts open round the post the climber stands on, and a black moon
   takes one bite out of it on every beat until only a ring of fire is left.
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


def cones(rgb, p, offset, width, power, c):
    """A cyan cone pointing up and a burning one pointing down. Ice where their skins cross."""
    wide = np.hypot(p[:, 0], p[:, 2]) / 0.9
    down = np.clip(1.5 - np.abs(offset[0] - p[:, 1] - wide) / width, 0, 1)
    rise = np.clip(1.5 - np.abs(offset[1] + p[:, 1] - wide) / width, 0, 1)
    both = np.minimum(down, rise)
    for light, tint in ((down - both, c["line"]), (rise - both, c["burn"]), (both, c["ice"])):
        on = np.flatnonzero(light)
        rgb[on] += light[on, None] * power * tint


def which_drop(track, heard):
    """The deck knows how many choruses have come, even after a late start or a jump. Else count."""
    if track is None or not track.phrases or track.elapsed is None:
        return heard
    kinds = [p.kind == "chorus" for p in track.phrases if p.time < track.elapsed + 0.5]
    return sum(b and not a for a, b in zip([False] + kinds, kinds)) or heard


def contrail(cube):
    """How far each light is along a closed way round all the posts: rail, up, rail, down. 8 edges."""
    way = np.full(cube.n, -1.0, np.float32)
    stops = (0, 4, 6, 7, 5, 1, 3, 2, 0)
    # Floor rail, post up, top rail, post down and so on, so half a lap away is the far side
    for i, (a, b) in enumerate(zip(stops[:-1], stops[1:])):
        lights, along = cube.route(a, b)
        fresh = way[lights] < 0
        way[lights[fresh]] = i + along[fresh]
    return way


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
    leg = [np.flatnonzero((at.quarter == q) & (np.abs(at.x) > 0.72) & (np.abs(at.z) > 0.72)) for q in SPIRAL]
    # From each foot, along its two rails and up its post
    strike = [np.abs(cube.xyz - cube.corner_xyz[q]).sum(axis=1).astype(np.float32) / 2.6 for q in (5, 0, 4, 1)]
    return {"way": contrail(cube), "strike": strike, "trail": 0.0, "wake": 0.0, "act": 0, "mark": 0,
            "hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "up": up, "shell": shell, "sky": sky, "pick": pick.astype(np.float32), "step": step,
            "foot_gap": 1 - np.minimum(np.abs(at.x), np.abs(at.z)),
             "leg": leg,
            "heat": np.zeros(STEPS), "foot": 0, "gone": 0, "flare": 9.0, "beats": 0, "fall": 0.0,
            "turn": np.zeros(SHELLS), "roll": 0.0, "shock": 9.0, "kick": 0.0, "side": 0, "aim": 0.0,
            "still": 0.0, "ember": np.full(STEPS, 9.0)}


def render(f, rgb):
    v, k, c = f.state, f.knob, f.colour
    h, g, up, xyz = v["hero"], v["at"], v["up"], v["xyz"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v["heat"][:] = 0
        v["ember"][:] = 9
        v.update(still=0.0, act=0, mark=0, gone=0, beats=0, flare=9.0, shock=9.0, kick=0.0)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    # --- how high we are: a shell of air is lost every eight bars
    if s.ear.beat and s.drive > 0.4:
        v["beats"] += 1
        if v["beats"] % 32 == 0:
            v["gone"], v["flare"] = min(v["gone"] + 1, 2 * SHELLS), 0.0
    if s.drop:
        n = which_drop(f.track, s.drops)
        v["act"] = 3 if n >= 3 and n % 2 else min(n, 2)
        v["gone"] = max(v["gone"], 3 if v["act"] == 1 else SHELLS)
        v["flare"], v["shock"], v["beats"] = 0.0, 0.0 if v["act"] == 1 else 9.0, 0
        v["mark"] = s.ear.beats
        v["aim"] = (SPIRAL[v["foot"] % 4] + 0.5) * TAU / 4 - v["roll"] * TAU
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
    eclipse = storm if v["act"] == 3 and s.scene % 2 == 0 else 0.0
    orbiting = max(float(f.pad["orbit"].held), storm * (v["act"] >= 2) * (not eclipse))
    beat = min(f.audio.beat, 0.999)
    # With the engine off after a drop, a dark world drifts in
    v["still"] += ((s.drops >= 1 and s.drive < 0.4) - v["still"]) * (1 - np.exp(-beats / 4))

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

    if v["still"] > 0.03:  # a black world hides the stars, and only its edge shows
        a = v["roll"] * TAU * 2
        d = ball(xyz - np.array([1.7 * np.cos(a), 0.5 * np.sin(2 * a), 1.7 * np.sin(a)], np.float32), 1.6)
        rgb[d < 0] *= 1 - v["still"]
        # The sun is behind its shoulder: one solid crescent, hard on both sides
        toward = np.array([-1.1 * np.sin(a), 0.6, 1.1 * np.cos(a)], np.float32)
        shade = ball(xyz - np.array([1.7 * np.cos(a), 0.5 * np.sin(2 * a), 1.7 * np.sin(a)], np.float32) + toward, 1.6)
        rgb[(d < 0) & (shade > 0)] = c["air"] * v["still"]
        rgb[(np.abs(d) < 0.09) & (shade > 0)] = c["line"] * v["still"]
        rgb[(np.abs(d) < 0.05) & (shade <= 0)] = c["line"] * 0.6 * v["still"]

    # --- air: tilted blades of cloud falling through what's left, one more and steeper with every shell
    if left:
        below = up < floor
        air = np.zeros(len(up), np.float32)
        for i in range(min(3, 1 + gone)):
            lean = TAU * i / 3 + 0.6 * v["roll"]
            tilt = up + (0.08 + 0.07 * min(gone, 4)) * (g.x * np.cos(lean) + g.z * np.sin(lean))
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

    # --- two contrails wrap the frame on opposite sides, in the climb and in the thin verses
    show = s.drops == 0 or v["act"] == 1 and (s.scene % 2 == 1 or storm < 0.35) and storm < 0.6
    v["wake"] += (float(show) * (1 - v["still"]) - v["wake"]) * (1 - np.exp(-beats / 1.5))
    v["trail"] = (v["trail"] + way * beats * k["climb"] * (0.12 + 0.13 * s.drive)) % 8
    if v["wake"] > 0.03:
        back = (v["trail"] - v["way"]) % 4
        body = (back < 0.7 + 0.1 * min(gone, 6)) & (v["way"] >= 0)
        rgb[body & (up < floor)] = c["air"] * v["wake"]
        rgb[body & (up >= floor)] = c["line"] * 0.85 * v["wake"]
        rgb[body & (back < 0.16)] = c["ice"] * v["wake"]

    # --- engine: beats burn under two opposite feet, snares under the other two
    v["kick"] *= np.exp(-beats / 0.35)
    if s.ear.beat or s.ear.snap:
        v["kick"], v["side"] = 1.0, 0 if s.ear.beat else 1
    burn = (g.quarter % 2 == v["side"]) & (np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8) & (up < 0.17 * v["kick"])
    rgb[burn] += c["cool"] * 0.9 * v["kick"] * s.drive
    if s.drops == 0 and gone:  # the exhaust splashes out over the ground, further with every shell
        head = min(1.0, 0.3 + 0.2 * gone) * beat ** 0.6
        gap = head - v["foot_gap"]
        ground = (up < 0.1) & (g.quarter % 2 == s.ear.beats % 2) & (gap > 0)
        rgb[ground & (gap < 0.34)] = c["cool"] * s.drive
        rgb[ground & (gap < 0.14)] = c["burn"] * s.drive

    # --- the drops
    wild = float(np.clip((storm - 0.6) / 0.2, 0, 1))  # a chorus, not the verses after it
    if v["shock"] < 2:
        # The sound barrier: two thick cones meet round the middle and tear through each other
        q = v["shock"] / 2
        way_through = 2.5 - 2.6 * q ** 0.8
        cones(rgb, turned(xyz, v["roll"] * TAU, 0, 0.42), (way_through, way_through), 0.1 + 0.27 * (1 - q) ** 2, 1.0, c)
    elif storm > 0.02 and not orbiting and not eclipse:
        act = s.scene % 3
        if wild and act == 0:
            # A cone every two beats, falling, then rising
            q = (s.ear.beats % 2 + beat) / 2
            p = turned(xyz, v["roll"] * TAU, 0, 0.42)
            cones(rgb, p, (3.4 - 3.4 * q, 3.4 - 3.4 * ((q + 0.5) % 1)), 0.15, wild, c)
            # and where it strikes the ground, solid ice runs along the floor and up one foot
            n = s.ear.beats - v["mark"]
            q = (n % 4 + beat) / 4
            rgb[v["strike"][n // 4 % 4] < 0.85 - 0.5 * q] = c["ice"] * wild
        elif wild and act == 1:
            # Stages part over four beats, two sheets leaving a burning gap
            q = (s.ear.beats % 4 + beat) / 4
            p = turned(xyz, v["roll"] * TAU, 0.45, 0.3)
            away = np.abs(p[:, 1])
            gap = 0.08 + 1.5 * q ** 0.7
            rgb += (skin(away - gap, 0.24) * wild)[:, None] * c["ice"]
            rgb += ((away < 0.45 * (1 - q) ** 1.5) * wild)[:, None] * c["burn"]
        else:
            # A spent stage tumbles past, burning on top and cooling as it falls
            q = (s.ear.beats % 8 + beat) / 8
            turn = s.ear.beats // 8 * 2.4
            p = turned(xyz, turn, 0.5 * q, 0.12 + 0.6 * q, (0, 1.9 - 3.8 * q, 0))
            power = min(1.0, 2.5 * storm)
            rgb[np.abs(p[:, 1]) < 0.17] = (c["burn"] * (1 - q) + c["cool"] * q) * power
            rgb[np.abs(p[:, 1] + 0.27) < 0.05] = c["line"] * power
    if eclipse > 0.02:
        a = v["roll"] * TAU + v["aim"]
        out = np.array([np.cos(a), 0, np.sin(a)], np.float32)
        side = np.array([-np.sin(a), 0, np.cos(a)], np.float32)
        burst = np.exp(-1.2 * s.since)
        d = ball(xyz - 1.1 * out, 1.7 + 0.4 * burst)
        step = (s.ear.beats - v["mark"]) % 16 + min(1.0, 2.5 * beat) ** 2 * (3 - 2 * min(1.0, 2.5 * beat))  # it jumps on the beat
        moon = ball(xyz - 1.4 * out - side * (3.0 - 6.0 * step / 16) - np.array([0, 0.25, 0], np.float32), 1.2)
        rgb[d < 0.12] *= 1 - eclipse
        rgb[(d < 0) & (moon > 0)] += (c["burn"] * (1 - 0.6 * burst) + c["star"] * 0.6 * burst) * eclipse
        rgb[(d < 0.05) & (np.abs(moon) < 0.06)] = c["ice"] * eclipse
        flare = 0.12 + 1.5 * beat ** 0.7  # a shell of fire leaves it on each beat
        rgb[(np.abs(d - flare) < 0.06) & (moon > 0)] += c["cool"] * (1 - 0.5 * beat) * eclipse
        if s.scene % 4 == 2:  # and the last time the shock wave comes back through it
            q = (s.ear.beats % 4 + beat) / 4
            p = turned(xyz, a, 0, 0.42)
            wave = np.abs(3.4 - 3.4 * q - p[:, 1] - np.hypot(p[:, 0], p[:, 2]) / 0.9) < 0.2
            rgb[wave & (d > 0)] = c["line"] * eclipse
            rgb[wave & (d < 0)] = c["ice"] * eclipse
    if orbiting > 0.02:
        # A planet far bigger than the cube: only its rim cuts the frame, rocking on each beat
        a = v["roll"] * TAU
        rise = 0.35 * np.sin(0.5 * a) + 0.10 * s.ear.thump
        far = np.array([2.3 * np.cos(a), -1.5 + rise, 2.3 * np.sin(a)], np.float32)
        d = ball(xyz - far, 2.75)
        land = np.exp(-0.9 * s.since)  # it slams in thick, then thins to a rim
        limb = np.clip(1.5 - np.abs(d) / (0.11 + 0.21 * land), 0, 1)
        haze = (d < 0) & (d > -0.95) & (((d + 3) * 5 + v["fall"] * 2) % 1.0 < 0.55)
        clear = max(orbiting, float(np.clip(2.5 * (storm - 0.08), 0, 1)))  # the rim stays hard in a thin verse
        rgb += (limb * clear)[:, None] * c["line"]
        rgb += (haze * orbiting)[:, None] * c["air"]
        # The sun rides the rim, a disc with a hard side
        b = (s.ear.beats + beat) / 16 * TAU
        side = np.array([-np.sin(a), 0, np.cos(a)], np.float32)
        out = -far / np.linalg.norm(far)
        ray = out + 0.55 * np.sin(b) * side + np.array([0, 0.3 * np.cos(b), 0], np.float32)
        sun = far + 2.75 * ray / np.linalg.norm(ray)
        near = np.linalg.norm(xyz - sun, axis=1)
        disc = near < 0.42 + 0.14 * s.ear.thump
        rgb[disc] = rgb[disc] * (1 - clear) + c["burn"] * clear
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
    v["ember"] += beats
    if h.note:
        v["ember"][v["foot"]] = 0.0  # each note also throws a spark up its post
    for i, hot in enumerate(v["heat"]):
        if hot > 0.03:
            glow = c["ice"] * max(0, hot - 0.8) * 2 + c["burn"] * hot + c["cool"] * (1 - hot) * min(1, 2 * hot)
            here = v["step"][i]
            rgb[here] = rgb[here] * (1 - min(1, 1.6 * hot)) + np.minimum(1, glow) * s.hero_light
        rise = (i + 1) / STEPS + 0.5 * v["ember"][i]
        if rise < 1:
            here = v["leg"][i % 4]
            rgb[here[np.abs(up[here] - rise) < 0.022]] = c["star"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)

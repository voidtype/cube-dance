"""A desert, a riff and a storm. Built for the trance anthem of that name, all seven minutes.

The kick is a thumper in the dunes: each one sends a wave through the sand, and the sand
climbs the frame as the intro goes on. In a breakdown it all runs back down like an
hourglass under a night sky. The riff is heard note by note: every du is a cell of light
that steps round the cube, sixteen to a lap, as high as its pitch. A second breakdown brings
the sun up. The drops are a wall of sand crossing the cube, then the storm itself, with the
riff cutting through it and lightning inside. The second storm is the bigger one.

Nothing here is timed to a recording. It follows what it hears, so edits and remixes work.
A deck helps the builds wind up at the right moment.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"sand": "#ffa62b", "ember": "#ff3d00", "bone": "#fff0d0", "night": "#2a1bd6",
            "bolt": "#7fe9ff"}
KNOBS = {
    "riff": Knob(1.0, 0, 1.5),
    "wind": Knob(1.0, 0.2, 2.5),
    "sand": Knob(0.8, 0.1, 1.2),
    "lightning": Knob(0.8, 0, 1.2),
}
PADS = {"wall": Pad("fire", "bone"), "lightning": Pad("fire", "bolt"), "storm": Pad("hold", "sand"),
        "hush": Pad("hold", "night")}
LAP = 16  # notes to go once round the cube


def _streaks(rng, along, up):
    """Blown sand: noise smeared along the wind. Wraps both ways, 0 to 1."""
    noise = np.fft.rfft2(rng.standard_normal((64, 512)))
    fy, fx = np.fft.fftfreq(64)[:, None] * 64, np.fft.rfftfreq(512)[None] * 512
    tex = np.fft.irfft2(noise * np.exp(-np.square(fx / along) - np.square(fy / up)))
    order = np.argsort(np.argsort(tex.ravel())).reshape(tex.shape)  # every level equally common
    return (order / tex.size).astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T / 1.35
    rng = cube.rng
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    y01 = cube.xyz01[:, 1]
    return {
        "ear": Listener(),
        "y": y01, "x": x, "z": z, "around": np.arctan2(z, x) / (2 * np.pi) % 1.0,
        "post": np.isin(np.arange(cube.n), np.flatnonzero(cube.posts)),
        "grain": rng.random(cube.n).astype(np.float32),
        "lane": rng.random(len(cube.runs))[run], "pace": (0.7 + 0.6 * rng.random(len(cube.runs)))[run],
        "far": _streaks(rng, 14, 12), "near": _streaks(rng, 34, 22),
        "corner_gap": [np.linalg.norm((cube.xyz - c)[:, [0, 2]], axis=1) + 0.5 * np.abs(cube.xyz[:, 1] + 1.3)
                       for c in cube.corner_xyz[[0, 1, 5, 4]]],
        # what's heard
        "lead": 0.0, "lead_full": 1e-3, "pitch": 0.5, "last_level": 0.0, "riff_on": 0.0, "riff_held": 0.0, "bright": 0.0,
        "bright_full": 1e-3, "tension": 0.0,
        # what's going on
        "level": 0.12, "storm": 0.0, "storms": 0, "calm_for": 0.0, "wall": 9.0, "spin": 0.0, "fall": 0.0,
        "drift": 0.0, "waves": [], "notes": [], "step": None, "at": 0, "bolts": [], "bolt_wait": 0.0,
        "since_note": 9.0, "thump": 0.0, "night": 0.0, "sun": 0.0, "raging": False, "steady": 0.0, "began": 0, "worm": [], "twist": 0.0,
    }


def listen_for_riff(f, s):
    """The lead's level, brightness and pitch from the raw waveform. True on a new note."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        level, high, pitch = f.audio.mid * 0.5, f.audio.treble * 0.5, s["pitch"]
    else:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        # A 192-point window samples at about 4.4 kHz, so a bin is 4.3 Hz wide
        lead = spec[86:256]
        level, high = float(np.sqrt(np.square(lead).sum())), float(np.sqrt(np.square(spec[256:]).sum()))
        ring = lead + 0.6 * spec[172:512:2]  # a note also has its octave
        pitch = float(np.log2((86 + int(ring.argmax())) / 86) / np.log2(256 / 86))
    dt = f.dt
    s["lead_full"] = max(level, s["lead_full"] * np.exp(-dt / 200), 1e-3)
    s["bright_full"] = max(high, s["bright_full"] * np.exp(-dt / 200), 1e-3)
    loud = min(1.0, level / (0.6 * s["lead_full"]))
    rise = loud - s["last_level"]
    s["last_level"] = loud if rise > 0 else s["last_level"] + (loud - s["last_level"]) * (1 - np.exp(-dt / 0.03))
    s["lead"] += (loud - s["lead"]) * (1 - np.exp(-dt / 0.03))
    s["bright"] += (min(1.0, high / (0.5 * s["bright_full"])) - s["bright"]) * (1 - np.exp(-dt / 1.5))
    s["riff_on"] += (loud - s["riff_on"]) * (1 - np.exp(-dt / 0.8))
    if loud > 0.15:
        s["pitch"] = pitch
    s["riff_held"] += (loud - s["riff_held"]) * (1 - np.exp(-dt / 2.0))
    s["since_note"] += dt
    return rise > 0.12 and s["since_note"] > 0.07


def render(f, rgb):
    s, k, c, a = f.state, f.knob, f.colour, f.audio
    ear, dt, y = s["ear"].hear(f), f.dt, s["y"]
    if f.discontinuity:
        s["notes"].clear(), s["waves"].clear(), s["bolts"].clear()
        s.update(storm=0.0, storms=0, level=0.12, calm_for=0.0, wall=9.0, step=None, night=0.0, sun=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    # One pulse a beat, however busy the bass is
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-dt / 0.17)
    note = listen_for_riff(f, s)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-dt / (up if to > s[name] else down or up)))

    # --- where we are in the song ---------------------------------------------
    # One boom in a breakdown isn't the kick coming back, and a kick alone isn't the drop
    s["steady"] = s["steady"] + dt if ear.drive > 0.8 else 0.0
    if s["steady"] > 2.5:
        s["raging"] = True
    elif ear.drive < 0.4 and s["wall"] > 7:  # a drop may start before its bass does
        s["raging"] = False
    song = f.track if f.track and f.track.phrase else None
    due = song and (song.phrase.kind == "chorus" or song.next_phrase and song.next_phrase.kind == "chorus"
                    and song.next_phrase_in < 4)
    # With no deck to say a chorus is here, ask more of the riff
    full = s["riff_held"] > (0.62 if due else 0.95 if song else 0.71) and (ear.drop or s["steady"] > 1.2)
    if full and s["storm"] < 0.5 or f.pad["wall"].pressed:
        if full:
            s["storms"] += 1
            s["raging"] = True
        s["wall"], s["began"], s["storm"] = 0.0, ear.beats, 1.0
    drive = (ear.drive if s["wall"] > 7 else max(ear.drive, 0.85)) * (1.0 if s["raging"] else 0.2) * (1 - f.pad["hush"].held)
    s["calm_for"] = s["calm_for"] + dt if drive < 0.5 else 0.0
    s["wall"] += dt / 1.3
    riff = float(np.clip((s["riff_held"] - 0.58) / 0.10, 0, 1))
    holding = drive * riff if s["storm"] > 0.15 else 0.0
    ease("storm", max(holding, f.pad["storm"].held), 0.25, 1.8)
    storm = s["storm"]
    # A long drop moves on every eight bars: storm, twister, sandworm, everything
    part = (ear.beats - s["began"]) // 32 % 4
    scene = ((3, 1, 2, 0) if s["storms"] >= 2 else (0, 1, 2, 3))[part]
    big = min(1.0, 0.55 + 0.45 * (s["storms"] >= 2))
    building = (1 - drive) * np.clip(1.5 * s["bright"] - 0.15, 0, 1) * min(1.0, s["calm_for"] / 12)
    ease("tension", max(building * 0.8, ear.lift * (1 - drive)), 1.0, 0.5)
    tension = s["tension"]
    ease("night", (1 - drive) * alive, 2.0, 0.6)
    ease("sun", tension * (1 - drive) * (s["storms"] >= 1), 1.0, 0.25)
    # Thumps bank the sand up. A breakdown drains it, and a build piles it to the brim.
    if ear.beat and drive > 0.5:
        s["level"] += (0.62 - s["level"]) * 0.012
    ease("level", 0.10 + 0.95 * tension**1.5 if drive < 0.5 else s["level"], 1.2, 5.0)

    # --- the desert -------------------------------------------------------------
    s["drift"] += way * dt * k["wind"] * (0.25 + 0.5 * ear.rumble)
    if ear.beat and drive > 0.3:
        s["waves"] = s["waves"][-3:] + [[0.0, s["at"] % 4]]
        s["at"] += 1
    swell = np.zeros_like(y)
    for wave in s["waves"]:
        wave[0] += dt * 5.0
        swell += np.exp(-np.square((s["corner_gap"][wave[1]] - wave[0]) / 0.30)) * np.exp(-wave[0] / 2.2)
    dune = s["level"] * (1 + 0.30 * np.sin(2.1 * s["x"] + 1.3 * s["z"] + 1.7 * s["drift"])
                         + 0.22 * np.sin(3.7 * s["z"] - 2.3 * s["x"] - 1.1 * s["drift"]))
    depth = dune + 0.16 * swell * drive - y
    bed = np.clip(depth * 9, 0, 1)
    crest = np.exp(-np.square(depth / 0.035)) * (y > 0.02)
    shimmer = 0.35 + 0.65 * np.square(np.sin(6.283 * (s["grain"] + s["drift"] * (0.4 + s["grain"]))))
    warm = np.clip(1 - depth * 1.6, 0, 1)[:, None]
    body = c["ember"] * 0.75 + (c["sand"] - c["ember"] * 0.75) * warm
    sand = k["sand"] * alive * (0.30 + 0.25 * ear.rumble * drive) * (1 - 0.8 * storm)
    rgb += body * (bed * shimmer * sand)[:, None]
    rgb += c["bone"] * (crest * 0.55 * k["sand"] * alive * (1 - storm))[:, None]
    rgb += c["sand"] * (swell * bed * drive * 0.9 * (1 - 0.6 * storm))[:, None]
    # Each kick also throws light up from the ground
    rgb += c["ember"] * (s["thump"] * drive * np.clip(0.55 - y, 0, 1) * (1.1 - 0.8 * storm))[:, None]

    # Loose grains: kicked up by the hats, or running down through the hourglass
    s["fall"] += way * dt * (0.55 + 0.6 * drive + 1.4 * tension) * (1 if drive > 0.5 or tension > 0.45 else -1)
    trail = (y * 1.5 - s["fall"] * s["pace"] + s["lane"]) % 1.0 * 1.0
    grains = np.exp(-trail / 0.07) if drive > 0.5 or tension > 0.45 else np.exp(-(1 - trail) / 0.07)
    many = 0.55 * ear.air * drive * (1 - storm) + (1 - drive) * (0.55 + 0.35 * tension)
    rgb += c["sand"] * (grains * (s["lane"] < 0.35 + 0.6 * tension) * many * alive * k["sand"])[:, None]

    # --- night, stars and the sun -------------------------------------------------
    dark = s["night"] * (1 - s["sun"])
    if s["night"] > 0.01:
        rgb += c["night"] * (dark * (0.05 + 0.30 * y**2) * (0.8 + 0.2 * np.sin(0.7 * f.t + 4 * s["x"])))[:, None]
        star = (s["grain"] > 0.965) * (y > 0.3) * np.square(np.sin(f.t * (0.6 + 2 * s["lane"]) + 90 * s["grain"]))
        rgb += c["bone"] * (star * dark * 0.9)[:, None]
    if s["sun"] > 0.01:
        up = s["sun"]
        far = np.sqrt(np.square(s["x"]) + np.square(s["z"] - 1.0) + np.square(2 * y - 1 - (-1.5 + 2.0 * up)))
        size = 0.35 + 1.15 * up**2
        disc = np.exp(-np.square(np.maximum(far - size, 0) / (0.25 + 0.5 * up)))
        rgb += (c["ember"] + (c["sand"] - c["ember"]) * up) * (disc * (0.15 + 0.55 * up))[:, None]

    # --- the storm ------------------------------------------------------------------
    s["spin"] += way * dt * k["wind"] * (0.10 + 0.22 * storm * (0.6 + 0.8 * ear.rumble) + 0.35 * tension**2)
    wall, reveal = s["wall"], 1.0
    if wall < 1.6:
        # One wall for the first storm. For the second, two that meet in the middle.
        place = (0.8 * s["x"] + 0.6 * s["z"]) / 1.4
        place = 1 - 2 * np.abs(place) if s["storms"] >= 2 else place
        front = -1.15 + 2.4 * wall
        reveal = np.clip((front - place) * 5, 0, 1)
        edge = np.exp(-np.square((place - front) / 0.16))
    if storm > 0.01:
        row = (y * 40 + 6 * s["spin"]).astype(int) % 64
        far = s["far"][row, ((s["around"] - s["spin"]) * 512).astype(int) % 512]
        near = s["near"][(row * 2 + 9) % 64, ((s["around"] + 0.05 * y - 1.7 * s["spin"]) * 512).astype(int) % 512]
        if s["storms"] >= 2:  # the second storm has a wind going the other way as well
            near = np.maximum(near, s["near"][(row + 31) % 64, ((s["around"] + 1.3 * s["spin"]) * 512).astype(int) % 512])
        thick = 0.55 * far**2.2 + 0.75 * near**5
        gust = (0.42 + 0.25 * ear.rumble + 0.22 * s["thump"]) * big
        if scene == 1:  # two arms wound round the frame
            s["twist"] += way * dt * (0.45 + 0.25 * ear.rumble)
            arm = np.abs((2 * (s["around"] - s["twist"]) + 1.3 * y) % 1.0 - 0.5) * 2
            thick = thick * 0.08 + np.clip(1 - arm / (0.30 + 0.35 * y), 0, 1) * (0.7 + 1.1 * near)
        elif scene == 2:  # clear air, so the worm shows
            thick = thick * 0.06
            rgb += c["night"] * (0.16 * storm * (0.4 + 0.6 * y))[:, None]
        else:
            thick = thick * (0.55 + 0.20 * (scene == 3))
        hot = np.clip(1.3 * near**4, 0, 1)[:, None]
        rgb += ((c["ember"] + (c["sand"] - c["ember"]) * (0.2 + 0.8 * far)[:, None]) * (1 - hot)
                + c["bone"] * hot) * (thick * gust * storm * k["sand"] * 1.15)[:, None]

    # --- the worm -----------------------------------------------------------------------
    if storm > 0.4 and scene == 2 or s["worm"]:
        worm = s["worm"]
        if ear.beat and (scene == 2 and storm > 0.4):
            at, was = (worm[-1][1], worm[-1][0]) if worm else (0, 0)
            turns = [at ^ d for d in (4, 2, 1) if at ^ d != was]
            worm.append([at, int(turns[int(f.cube.rng.integers(len(turns)))]), 0.0])
        for leg in worm:
            leg[2] += dt * (a.bpm or 130) / 60  # an edge a beat
        s["worm"] = worm = [leg for leg in worm if leg[2] < 3.6]
        for start, end, gone in worm:
            idx, along = f.cube.route(start, end)
            behind = gone - along  # beats since the head went by
            skin = np.clip(behind * 12, 0, 1) * np.clip((2.6 - behind) * 1.5, 0, 1)
            rings = 0.35 + 0.65 * np.square(np.sin(np.pi * 4 * behind))  # a ring for every du
            mouth = np.exp(-np.square(behind / 0.07))
            rgb[idx] += c["ember"] * (skin * rings * (0.55 + 0.45 * s["thump"]) * 1.3)[:, None]
            rgb[idx] += c["bone"] * (mouth * 1.2)[:, None]

    # --- the riff ---------------------------------------------------------------------
    # With a steady beat, notes land on its sixteenths. Otherwise wherever they're heard.
    if a.beat_confidence > 0.5 and a.bpm:
        step = int((a.beats + a.beat) * 4)
        played = step != s["step"] and s["lead"] > 0.10
        s["step"] = step
        place = step % LAP
    else:
        played, s["step"] = note, None
        place = (s["notes"][-1][1] + 1) % LAP if s["notes"] else 0
    if played:
        s["since_note"] = 0.0
        s["notes"] = s["notes"][-11:] + [[0.0, place, s["pitch"], 0.25 + 0.75 * s["lead"]]]
    for one in s["notes"]:
        one[0] += dt
    folds = 1 if storm < 0.4 else (1, 1, 1, 2)[scene]
    spin = -1 if (scene % 2 and storm > 0.4) != f.reverse else 1
    heard = np.clip((s["riff_on"] - 0.45) / 0.2, 0, 1) if drive > 0.5 else np.clip(1.5 * s["riff_on"] - 0.1, 0, 1)
    loudest = k["riff"] * alive * (0.15 + 0.85 * heard) * (1 - 0.45 * (scene == 2) * storm)
    top = y > 0.5
    # When everything is going at once, the riff turns to lightning so it still stands out
    blue = (scene == 3) * storm
    spark = c["bone"] + (c["bolt"] - c["bone"]) * blue
    for age, place, pitch, strength in s["notes"]:
        glow = strength * np.exp(-age / 0.22)
        if glow < 0.03:
            continue
        turn = place / LAP * spin
        gap = np.abs((s["around"] - turn) * folds % 1.0 - 0.5) * -1 + 0.5  # in laps, 0 on the note
        cell = np.clip(1.25 - gap / folds * LAP * 1.15 / f.size, 0, 1)
        high = np.exp(-np.square((y - pitch) / 0.20))
        level = np.where(s["post"], high, np.where(top, pitch, 1 - pitch) ** 1.5)
        level = level + (0.45 + 0.35 * high - level) * storm  # in the storm a note is a whole column
        fresh = np.exp(-age / 0.05)
        tone = c["ember"] + (c["sand"] - c["ember"]) * min(1.0, 1.6 * pitch)
        rgb += (cell * level * glow * loudest * 1.5)[:, None] * (tone + (spark - tone) * (fresh + (1 - fresh) * 0.6 * blue))

    # --- lightning ----------------------------------------------------------------------
    s["bolt_wait"] -= dt
    if f.pad["lightning"].pressed or (ear.snap and storm > 0.6 and s["bolt_wait"] < 0):
        s["bolt_wait"] = 1.3 - 0.5 * (s["storms"] >= 2)
        at, legs = int(f.cube.rng.integers(8)), []
        for i, turn in enumerate(f.cube.rng.permutation([4, 2, 1])):  # to the far corner
            idx, along = f.cube.route(at, at ^ int(turn))
            legs.append((idx, (along + i) / 3))
            at ^= int(turn)
        s["bolts"] = s["bolts"][-2:] + [[0.0, legs]]
    for bolt in s["bolts"]:
        bolt[0] += dt
        for idx, along in bolt[1]:
            flash = np.exp(-bolt[0] / 0.16) * np.clip((bolt[0] * 15 - along) * 8, 0, 1)
            jag = 0.45 + 0.55 * np.sin(120 * along) ** 2
            rgb[idx] += c["bolt"] * (flash * jag * k["lightning"] * 1.3)[:, None]

    if wall < 1.6:
        rgb *= (0.04 + 0.96 * reveal)[:, None]
        rgb += c["bone"] * (edge * min(1.0, 2.5 * (1.6 - wall)))[:, None]
    corners = f.cube.corners
    shown = reveal[corners] if wall < 1.6 else np.ones(int(corners.sum()))
    rgb[corners] += c["bone"] * (0.5 * s["thump"] * storm * shown)[:, None]
    f.light("wall", c["bone"], 0.2 + 0.8 * tension)
    f.light("storm", c["sand"], 0.2 + 0.8 * storm)

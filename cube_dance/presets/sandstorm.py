"""A desert, a riff and a storm. Built for the trance anthem of that name, all seven minutes.

The riff is the star. Every du is heard as it's played and lands as a white-hot block that
jumps round the cube, holding as long as the note does, and everything else dims to let it
through. The intro is bare and hard: one post per kick, then pairs, then a ring climbing the
frame, with the riff cutting in. In a breakdown the sand runs down like an hourglass under a
night sky, and the second one brings the sun up. Before a drop it all fades to black, the
riff last. Then a wall of sand crosses the cube, and the storm blows with lightning inside.

Nothing here is timed to a recording. It follows what it hears, so edits and remixes work.
Lengths are in beats, so it keeps its shape at any pitch. The fade to black needs a deck to
say the drop is coming.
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
LAP = 8  # notes to go once round the cube: a post, a side, a post...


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
        "which": (np.arctan2(z, x) / (np.pi / 2) % 4).astype(int),  # the post in each quarter, going round
        "grain": rng.random(cube.n).astype(np.float32),
        "lane": rng.random(len(cube.runs))[run], "pace": (0.7 + 0.6 * rng.random(len(cube.runs)))[run],
        "far": _streaks(rng, 14, 12), "near": _streaks(rng, 34, 22),
        "corner_gap": [np.linalg.norm((cube.xyz - c)[:, [0, 2]], axis=1) + 0.5 * np.abs(cube.xyz[:, 1] + 1.3)
                       for c in cube.corner_xyz[[0, 1, 5, 4]]],
        # what's heard
        "loudest": 1e-3, "on": False, "dip": 9.0, "pitch": 0.5, "riff_on": 0.0, "riff_held": 0.0, "bright": 0.0,
        "bright_full": 1e-3, "tension": 0.0,
        # what's going on
        "level": 0.12, "storm": 0.0, "storms": 0, "calm_for": 0.0, "wall": 9.0, "spin": 0.0, "fall": 0.0,
        "drift": 0.0, "waves": [], "notes": [], "place": 0, "at": 0, "opened": 0, "hits": np.zeros(4), "off": 0.0, "slam": 0.0,
        "ready": False, "rested": False, "riff_for": 0.0, "light": 1.0, "riff_light": 1.0, "wait": 0.0, "bolts": [], "bolt_wait": 0.0,
        "since_note": 9.0, "thump": 0.0, "night": 0.0, "sun": 0.0, "raging": False, "steady": 0.0, "began": 0, "worm": [], "twist": 0.0,
    }


def listen_for_riff(f, s, span=0.44):
    """Pick the lead out of the raw waveform. True on each new note.

    The riff is a clean tone between about 400 and 850 Hz, with a gap before every du. Kicks
    and hats are as loud there but have no pitch, so a note has to stand clear of the rest.
    """
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 64:
        level, loud, clear, high, pitch = f.audio.mid * 0.1, 0.35, 9.0, f.audio.treble * 0.5, s["pitch"]
    else:
        mono = np.asarray(wave).mean(axis=1)
        # A 192-point window samples at about 4.4 kHz, so a bin is 4.3 Hz wide
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        lead, rest = spec[92:198], np.sort(spec[70:465])[:236]
        level, clear = float(lead.max()), float(lead.max() / (rest.mean() + 1e-4))
        loud = float(np.sqrt(np.square(mono).mean()))
        high = float(np.sqrt(np.square(spec[256:]).sum()))
        pitch = float(np.log2((92 + int(lead.argmax())) / 92) / np.log2(198 / 92))
    s["loudest"] = max(s["loudest"] * np.exp(-dt / 300), s["loudest"] + (loud - s["loudest"]) * (1 - np.exp(-dt / 1.0)), 1e-3)
    s["bright_full"] = max(high, s["bright_full"] * np.exp(-dt / 200), 1e-3)
    s["bright"] += (min(1.0, high / (0.5 * s["bright_full"])) - s["bright"]) * (1 - np.exp(-dt / 1.5))
    level /= 0.17 * s["loudest"]  # about 1 on a full note
    was = s["on"]
    s["on"] = clear > (3.5 if was else 5.0) and level > (0.38 if was else 0.55)
    s["since_note"] += dt
    # Within one breath of sound a note that swells again is a new one
    s["dip"] = min(s["dip"], level) if was else 9.0
    again = was and s["on"] and level > 0.55 and level > 1.8 * s["dip"] + 0.1
    new = s["since_note"] > 0.06 and (s["on"] and not was or again)
    if new or s["on"] and s["since_note"] < 0.05:
        s["pitch"] = pitch
    if new:
        s["dip"] = level
    elif s["on"]:
        s["dip"] = min(s["dip"] * np.exp(dt / 0.5), level)
    s["riff_on"] += (s["on"] - s["riff_on"]) * (1 - np.exp(-dt / (0.10 if s["on"] else 0.45)))
    s["riff_held"] += (s["on"] - s["riff_held"]) * (1 - np.exp(-dt / (4.5 * span)))
    return new


def render(f, rgb):
    s, k, c, a = f.state, f.knob, f.colour, f.audio
    ear, dt, y = s["ear"].hear(f), f.dt, s["y"]
    if f.discontinuity:
        s["notes"].clear(), s["waves"].clear(), s["bolts"].clear()
        s.update(storm=0.0, storms=0, level=0.12, calm_for=0.0, wall=9.0, night=0.0, sun=0.0, opened=0, ready=False, rested=False)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    # One pulse a beat, however busy the bass is
    span = 60 / a.bpm if a.bpm else 0.44  # seconds in a beat
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-dt / (0.38 * span))
    note = listen_for_riff(f, s, span)

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-dt / (up if to > s[name] else down or up)))

    # --- where we are in the song ---------------------------------------------
    # One boom in a breakdown isn't the kick coming back, and a kick alone isn't the drop
    s["steady"] = s["steady"] + dt if ear.drive > 0.8 else 0.0
    if s["steady"] > 2.5:
        s["raging"] = True
    elif s["opened"] < 8 and ear.beat and ear.rumble > 0.4:
        s["raging"] = True  # the first kicks of the song
    elif ear.drive < 0.4 and s["wall"] > 7 and s["opened"] >= 8:  # a drop may start before its bass does
        s["raging"] = False
    song = f.track if f.track and f.track.phrase else None
    nearly = song and song.next_phrase and song.next_phrase.kind == "chorus" and song.phrase.kind != "chorus"
    togo = song.next_phrase_in / span if nearly and song.next_phrase_in is not None else 99.0  # beats
    due = song and (song.phrase.kind == "chorus" or togo < 8)
    # With no deck to say a chorus is here, ask more of the riff
    full = s["riff_held"] > (0.30 if due else 0.60 if song else 0.42) and (ear.drop or s["steady"] > 2.7 * span)
    # Only a breakdown earns a drop, unless we were mixed in halfway through one
    s["riff_for"] = s["riff_for"] + dt if s["riff_held"] > 0.35 and s["raging"] else 0.0
    s["rested"] = s["rested"] or s["calm_for"] > 16 * span
    full = full and (s["rested"] or not s["storms"] and s["riff_for"] > 16 * span)
    if s["storm"] < 0.5 and s["wall"] > 7 and full:
        s["ready"] = True
    # Heard, and on the beat. If the deck says it's a moment away, wait for that beat.
    go = s["ready"] and togo > 90 and (ear.beat or ear.kick or not due)
    go = go or s["ready"] and togo < 0.3 and ear.beat
    # Some drops bring the bass in late. In the dark, the riff on the chorus's first beat will do.
    go = go or s["wait"] > 0 and (togo < 0.15 or togo > 90) and ear.beat and s["riff_held"] > 0.3 and alive > 0.5
    if s["ready"] and not full and s["steady"] == 0 and not due:
        s["ready"] = False
    if go or f.pad["wall"].pressed:
        if go:
            s["storms"] += 1
            s["raging"], s["rested"] = True, False
        s["ready"] = False
        s["wall"], s["began"], s["storm"], s["slam"] = 0.0, ear.beats, 1.0, 1.0
    drive = (ear.drive if s["wall"] > 7 and s["opened"] >= 8 else max(ear.drive, 0.85)) * (1.0 if s["raging"] else 0.2) * (1 - f.pad["hush"].held)
    s["calm_for"] = s["calm_for"] + dt if drive < 0.5 else 0.0
    s["wall"] += dt / (3 * span)
    s["slam"] *= np.exp(-dt / (0.6 * span))
    riff = float(np.clip((s["riff_held"] - 0.18) / 0.12, 0, 1))
    holding = drive * riff if s["storm"] > 0.15 else 0.0
    ease("storm", max(holding, f.pad["storm"].held), 0.25, 1.8)
    storm = s["storm"]
    # Out of a breakdown, fade to black over the last eight beats. The riff goes last, and the
    # final beat is dark. A loop or a jump puts the lights straight back, and so does a drop
    # that never comes.
    if s["calm_for"] > 16 * span and togo < 8:
        s["wait"] = 2.5 * span
        dim, dim_riff = np.clip((togo - 1) / 6, 0, 1) ** 1.5, np.clip((togo - 1) / 2.5, 0, 1)
    else:
        s["wait"] = s["wait"] - dt if togo > 90 and s["wall"] > 7 else 0.0
        dim = dim_riff = 0.0 if s["wait"] > 0 else 1.0
    ease("light", dim, 0.05 if s["wall"] < 1 else 0.5, 0.05)
    ease("riff_light", dim_riff, 0.05 if s["wall"] < 1 else 0.5, 0.05)
    # A long drop moves on every eight bars: storm, twister, sandworm, everything
    part = (ear.beats - s["began"]) // 32 % 4
    scene = ((3, 1, 2, 0) if s["storms"] >= 2 else (0, 1, 2, 3))[part]
    big = min(1.0, 0.55 + 0.45 * (s["storms"] >= 2))
    building = (1 - drive) * np.clip(1.5 * s["bright"] - 0.15, 0, 1) * min(1.0, s["calm_for"] / 12)
    ease("tension", max(building * 0.8, ear.lift * (1 - drive)), 1.0, 0.5)
    tension = s["tension"]
    ease("night", (1 - drive) * alive * (s["calm_for"] > 3), 2.0, 0.6)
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
    bare = 1 - 0.65 * drive * (1 - storm)  # the intro keeps the ground low and dark
    sand = k["sand"] * alive * bare * (0.30 + 0.25 * ear.rumble * drive) * (1 - 0.8 * storm)
    rgb += body * (bed * shimmer * sand)[:, None]
    rgb += c["bone"] * (crest * 0.55 * k["sand"] * alive * (1 - storm))[:, None]
    rgb += c["sand"] * (swell * bed * drive * 0.9 * (1 - 0.6 * storm))[:, None]
    # Each kick also throws light up from the ground
    rgb += c["ember"] * (s["thump"] * drive * np.clip(0.55 - y, 0, 1) * (1.1 - 0.8 * storm))[:, None] * (0.4 + 0.6 * storm)

    # --- the intro and outro: bare, hard shapes ---------------------------------------
    act = min(3, s["opened"] // 32) if not s["storms"] else 3
    bare = drive * (1 - storm)
    s["hits"] *= np.exp(-dt / (0.55 * span))
    s["off"] *= np.exp(-dt / (0.3 * span))
    if ear.beat and drive > 0.5:
        n = s["opened"]
        s["opened"] += 1
        if act == 0:
            s["hits"][[0, 2, 1, 3][n % 4]] = 1.0  # one post, then the one across from it
        elif act == 1 or n % 2 == 0:
            s["hits"][[n // (act // 2 + 1) % 2, n // (act // 2 + 1) % 2 + 2]] = 1.0  # diagonal pairs
    elif ear.kick and s["thump"] < 0.4:
        s["off"] = 1.0  # a kick between beats is a fill
    if bare > 0.01:
        rgb += c["bone"] * (s["post"] * s["hits"][s["which"]] ** 1.5 * bare * 1.1)[:, None]
        rgb[f.cube.corners] += c["bone"] * (s["off"] * bare)
        if act >= 1:  # the backbeat draws the top square
            back = s["thump"] * (ear.beats % 2 == 0) * bare
            rgb += c["ember"] * ((y > 0.93) * ~s["post"] * back * 1.2)[:, None]
        if act >= 2:  # a ring goes up a notch a beat, and starts again every two bars
            notch = (s["opened"] % 8 + 0.5) / 8
            rgb += c["sand"] * ((np.abs(y - notch) < 0.055) * s["post"] * bare * (0.5 + 0.7 * s["thump"]))[:, None]
            # and the bass, off the beat, fills the floor square
            rgb += c["sand"] * ((y < 0.07) * ~s["post"] * ear.rumble * (1 - s["thump"]) * bare * 0.8)[:, None]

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
            leg[2] += dt / span  # an edge a beat
        s["worm"] = worm = [leg for leg in worm if leg[2] < 3.6]
        for start, end, gone in worm:
            idx, along = f.cube.route(start, end)
            behind = gone - along  # beats since the head went by
            skin = np.clip(behind * 12, 0, 1) * np.clip((2.6 - behind) * 1.5, 0, 1)
            rings = 0.35 + 0.65 * np.square(np.sin(np.pi * 4 * behind))  # a ring for every du
            mouth = np.exp(-np.square(behind / 0.07))
            rgb[idx] += c["ember"] * (skin * rings * (0.55 + 0.45 * s["thump"]) * 1.3)[:, None]
            rgb[idx] += c["bone"] * (mouth * 1.2)[:, None]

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

    # Everything else makes way for the riff
    hero = s["riff_on"] * min(1.0, k["riff"])
    rgb *= (1 - (0.45 + 0.25 * (drive < 0.5)) * hero) * s["light"]
    if wall < 1.6:
        rgb *= (0.04 + 0.96 * reveal)[:, None]
        rgb += c["bone"] * (edge * min(1.0, 2.5 * (1.6 - wall)))[:, None]
    corners = f.cube.corners
    shown = reveal[corners] if wall < 1.6 else np.ones(int(corners.sum()))
    rgb[corners] += c["bone"] * (0.5 * s["thump"] * storm * (1 - 0.8 * s["riff_on"]) * shown)[:, None]
    rgb += c["bone"] * (0.8 * s["slam"] * min(1.0, 4 * s["storm"]))

    # --- the riff ---------------------------------------------------------------------
    if note:
        s["since_note"] = 0.0
        s["place"] += -1 if f.reverse else 1
        s["notes"] = s["notes"][-5:] + [[0.0, s["place"] % LAP, s["pitch"]]]
    folds = 2 if storm > 0.4 else 1  # in the storm there's one on each side
    top = y > 0.5
    for i, one in enumerate(s["notes"]):
        # The newest holds while the note does. The others burn out behind it.
        one[0] += 0.0 if s["on"] and one is s["notes"][-1] else dt
        glow, ember = np.exp(-one[0] / (0.13 * span)), np.exp(-one[0] / (0.45 * span))
        if ember < 0.03:
            continue
        gap = 0.5 - np.abs((s["around"] - one[1] / LAP) * folds % 1.0 - 0.5)
        cell = np.clip(3.2 - gap / folds * LAP * 5.6 / f.size, 0, 1)  # a block with hard sides
        # High notes lean to the top of the frame and low ones to the bottom
        lean = np.where(s["post"], 1.0, 0.45 + 0.75 * np.where(top, one[2], 1 - one[2]))
        tone = c["bone"] * (1.5 * glow) + c["ember"] * (0.40 * ember * (1 - glow))
        rgb += (cell * lean * k["riff"] * alive * s["riff_light"])[:, None] * tone
    f.light("wall", c["bone"], 0.2 + 0.8 * tension)
    f.light("storm", c["sand"], 0.2 + 0.8 * storm)

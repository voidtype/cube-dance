"""A box is tumbling in the dark and nobody can see it. Only when the snare fires the flash is it caught, as one hard
white still with three shaded sides, and each still yellows and browns like an old print while the next is taken.

The darkroom (breakdown): a low red safelight, and one print at a time coming up out of the grain on the front.
The drop: the stills are played back as a flick-book, two poses to the beat, and the box finally moves. Each kick
throws it at the crowd, each snare pops the four photo corners of the front, and the bass runs a strip of amber
film holes along the rails. Then it's a double exposure, then the negative (a black box in orange film), then a
contact sheet. The second time round the book starts on the double exposure, flicked backwards."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Snapshot", "artist": "Disphonia", "bpm": 172, "seconds": 239}
SWATCHES = {"flash": "#f4f7ff", "print": "#ffd58a", "sepia": "#c8641c", "brown": "#5a1c08", "safelight": "#ff0a12",
            "film": "#ff7a10", "cold": "#5fb4ff"}
AGES = (0.0, 0.7, 2.4, 5.5, 9.0)  # beats: white, then print, sepia, brown, gone


def setup(cube):
    at = Place(cube)
    front = at.z > 0.78
    tri = np.abs(at.x) + np.abs(at.y)  # the slanted mounts that hold a photo by its corners
    return {
        "hero": Hero("bass"), "score": Score(fade=False), "at": at, "xyz": cube.xyz.astype(np.float32),
        "front": front, "mount": (front & (tri > 1.62)).astype(np.float32),
        "rail": np.abs(at.y) > 0.8, "sway": np.where(at.y > 0, 1.0, -1.0) * at.x,
        "eye": (np.linalg.norm(cube.xyz - cube.corner_xyz[3], axis=1) < 0.24).astype(np.float32),
        "stills": [], "pose": 0, "half": 0.0, "pop": 0.0, "punch": 0.0, "wait": 9.0, "film": 0.0,
        "on": False, "thin": 0.0, "heard": 0.0, "play": 0.0, "since": 999.0, "calm": 0.0, "plays": 0,
        "sub": 0.0, "quick": 0.0, "new": 9.0, "left": None, "paper": 0.0, "paper_pose": 3, "paper_mask": None, "slam": 0.0,
    }


def _clear(s):
    s["stills"].clear()
    s.update(sub=0.0, quick=0.0, new=9.0, left=None, on=False, thin=0.0, heard=0.0, play=0.0, since=999.0, calm=0.0, plays=0, paper=0.0,
             paper_mask=None, slam=0.0)


def _pose(s, k, punch=0.0, mirror=False, at=None, size=1.0):
    """The box in its k-th position: how brightly each light is caught, 0 outside and three greys inside."""
    turn = -1.0 if mirror else 1.0
    if at is None:  # it doesn't only turn: it's tossed from side to side across the front
        at = (turn * 0.85 * np.sin(0.8 * k + 0.6), 0.65 * np.sin(1.25 * k))
    p = turned(s["xyz"], turn * 0.42 * k, 0.55 + 0.35 * np.sin(0.3 * k), turn * 0.21 * k,
               (at[0], at[1], 0.72 + 0.2 * punch))
    half = size * (1 + 0.12 * punch)
    side = np.abs(p).argmax(axis=1)  # which of its sides this light is nearest
    shade = np.array((1.0, 0.5, 0.16), np.float32)[side]
    return shade * (box(p, half, 0.94 * half, half) < 0)


def _aged(c, beats):
    tones = np.stack((c["flash"], c["print"], c["sepia"], c["brown"], c["brown"] * 0))
    return np.array([np.interp(beats, AGES, tones[:, j]) for j in range(3)], np.float32)


def _playing(f, s, song):
    """Has the full weight of the bass landed? True on the beat it does. In the quiet parts under half of the sound
    is low, at full power nearly all of it is, so this needs nothing to compare with and works from anywhere."""
    beats, wave = f.dt / song.span, f.audio.wave
    share = 0.9 * (song.ear.rumble > 0.4) * song.drive
    if wave is not None and len(wave) >= 32:
        mono = np.mean(wave, axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        n = len(total) // 16
        low = np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n)))
        whole = np.sqrt(np.mean(np.square(mono)))
        share = min(1.0, low / (whole + 1e-4)) * (whole > 0.02)
    s["sub"] += (share - s["sub"]) * (1 - np.exp(-beats / 1.6))
    s["quick"] += (share - s["quick"]) * (1 - np.exp(-beats / 0.5))
    # On the first beat of a new phrase, if the deck knows, a moment of it is enough
    left = getattr(f.track, "next_phrase_in", None) if f.track else None
    s["new"] = 0.0 if left is not None and s["left"] is not None and left > s["left"] + 1 else s["new"] + beats
    s["left"] = left
    s["heard"] += beats
    s["since"] += beats
    s["thin"] = s["thin"] + beats if s["sub"] < 0.5 else 0.0
    go = not s["on"] and s["sub"] > 0.66 and s["heard"] > 4 and (song.ear.kick or song.ear.beat)
    go = go or not s["on"] and s["new"] < 1.2 and s["quick"] > 0.7 and s["heard"] > 4
    if go:
        s.update(since=0.0, slam=1.0, half=1.0, on=True)
        s["plays"] += 1
    elif s["thin"] > 4 and s["since"] > 16:
        s["on"] = False
    s["calm"] = 0.0 if s["on"] else s["calm"] + beats
    s["play"] += (s["on"] - s["play"]) * (1 - np.exp(-beats / (0.05 if s["on"] else 0.8)))
    return go


def render(f, rgb):
    s, c = f.state, f.colour
    if f.discontinuity:
        _clear(s)
    at, bass = s["at"], s["hero"]
    song = s["score"].follow(f, bass)
    ear, beats = song.ear, f.dt / song.span
    alive = min(1.0, 3 * f.energy)
    _playing(f, s, song)
    play = s["play"]
    s["wait"] += beats
    for name, fall in (("pop", 0.45), ("punch", 0.4), ("slam", 1.6)):
        s[name] *= np.exp(-beats / fall)

    # --- taking the picture -------------------------------------------------------
    running = play > 0.5
    if running:
        scene = (int(s["since"] // 32) + (s["plays"] > 1)) % 4
        back = s["plays"] % 2 == 0
        if ear.kick:
            s["punch"] = 1.0
        if ear.snap and s["wait"] > 0.7:
            s["pop"], s["wait"] = 1.0, 0.0
        s["half"] += 2 * beats
        if s["half"] >= 1:  # the next page of the book
            s["half"] %= 1.0
            s["pose"] += -1 if back else 1
            k = 0.5 * s["pose"]
            if scene == 3:  # a contact sheet: four small prints, each a few pages apart
                still = np.zeros(at.n, np.float32)
                for j, (x, y) in enumerate(((-1.05, 1.05), (1.05, 1.05), (1.05, -1.05), (-1.05, -1.05))):
                    small = 0.72 + 0.2 * s["punch"] * (j % 2 == s["pose"] // 2 % 2)
                    still = np.maximum(still, _pose(s, k + 2.5 * j, 0.4, j % 2 == 1, (x, y), small))
            else:
                still = _pose(s, k, s["punch"])
            s["stills"] = s["stills"][-2:] + [[0.0, still]]
            s["other"] = _pose(s, k + 2, 0.0, True) if scene == 1 else None
    elif ear.snap and s["wait"] > 1.6 and f.energy > 0.05:  # one flash, one still
        s["pop"], s["wait"] = 1.0, 0.0
        s["pose"] += 3
        s["stills"] = s["stills"][-1:] + [[0.0, _pose(s, s["pose"])]]

    # --- the darkroom -------------------------------------------------------------
    dark = (1 - play) * alive
    if dark > 0.01:
        low = np.clip((-0.45 - at.y) * 4, 0, 1)
        rgb += c["safelight"] * ((0.07 + 0.08 * ear.rumble) * low * dark)[:, None]
        # the red eye steadies itself before each flash
        rgb += c["safelight"] * (s["eye"] * dark * (0.4 + 0.6 * min(1.0, s["wait"] / 2)))[:, None]
    if dark > 0.01 and s["plays"] > 0 and s["calm"] > 1:
        if s["paper_mask"] is None or s["paper"] > 16:
            s["paper"] = 0.0
            s["paper_pose"] += 5
            s["paper_mask"] = np.maximum(_pose(s, s["paper_pose"]), 0.8 * s["front"] * (np.abs(at.y) > 0.86))
        s["paper"] += beats
        up = np.clip(s["paper"] / 10, 0, 1) ** 0.7 * np.clip((16 - s["paper"]) / 1.5, 0, 1)
        grain = np.clip((up * 1.1 - at.grain) * 6, 0, 1)
        tone = c["safelight"] + (c["print"] - c["safelight"]) * up * 0.55
        rgb += tone * (s["paper_mask"] * grain * dark * (0.45 + 0.3 * ear.voice))[:, None]

    # --- the stills, oldest underneath ----------------------------------------------
    speed = 4.5 if running else 1.0  # pages of the book fade sooner than prints on the wall
    for one in s["stills"]:
        one[0] += beats * speed
    s["stills"] = [one for one in s["stills"] if one[0] < AGES[-1]]
    negative = running and scene == 2
    if negative and s["stills"]:
        # the film is lit from behind in bands that run with it, and the box is the hole
        s["film"] += beats * (1.0 + 1.0 * bass.level)
        band = ((1.5 * at.y + 0.5 * at.x - 0.5 * s["film"]) % 1.0 < 0.62).astype(np.float32)
        hole = 1 - np.minimum(1, 3 * s["stills"][-1][1])
        rgb += c["film"] * (band * hole * (0.30 + 0.35 * bass.level + 0.2 * s["punch"]) * play)[:, None]
        edge = np.clip(s["stills"][-1][1] - s["stills"][0][1], 0, 1)
        rgb += c["cold"] * (edge * 0.9 * play)[:, None]
    else:
        for i, (age, still) in enumerate(s["stills"]):
            newest = i == len(s["stills"]) - 1
            glow = 1.0 if newest else 0.75
            rgb[:] = np.maximum(rgb, _aged(c, age) * (still * glow * alive)[:, None])
        if running and scene == 1 and s.get("other") is not None:  # the second exposure, in cold blue
            rgb += c["cold"] * (s["other"] * (0.55 + 0.3 * bass.level) * play)[:, None]

    # --- the film strip and the photo corners -----------------------------------------
    if play > 0.01 and not negative:
        s["film"] += beats * (0.35 + 0.9 * bass.level)
        hole = (s["sway"] * 3.5 - s["film"]) % 1.0 < 0.42
        rgb += c["film"] * (hole * s["rail"] * (0.16 + 0.7 * bass.level) * play)[:, None]
    mount = s["pop"] * (0.95 if running else 0.35) * alive
    if mount > 0.01:
        rgb[:] = np.maximum(rgb, c["flash"] * (s["mount"] * mount)[:, None])
    if s["slam"] > 0.02 and play > 0.5:  # the first pages are the brightest
        rgb *= 1 + 0.5 * s["slam"]
    rgb *= song.light

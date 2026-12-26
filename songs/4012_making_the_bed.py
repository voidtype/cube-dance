"""Making the bed for the third time. A square of cool white cotton is flung up each time the low
drum falls out: it balloons through the frame, hangs on the top square full of air and sinks down the
posts to the floor, where one wrinkle is always left travelling. Two lavender hands tuck it, one small
tug for every hit of the break, and it is never flat enough. When the bass goes missing for good the
sheet is pinned to the roof and shrinks to a thread. Then somebody jumps in: on that
beat the sheet snaps down all four posts in full white and the butter-yellow feathers burst at once, and it
bounces on as gathered walls. From the second
jump there are two of them, left and right bouncing against each other, and later twice as fast. Some feathers never get tidied away.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "majasbed3", "artist": "", "bpm": 190, "seconds": 479}
SWATCHES = {"cotton": "#dfeaff", "shade": "#5f7fd0", "hand": "#a060ff", "feather": "#ffae18"}

FEATHERS = 22


def _clear(s):
    s.update(cycle=8.0, gap=0.0, loud=1e-3, growl=0.0, top=0.0, storm=0.0, jumping=False, since=99.0, jumps=0,
             heard=0, wrinkle=0.0, thump=0.0, up=0.0, hands=[[9.0, 0], [9.0, 0]], side=0, tucks=0, left=0.0)
    s["born"][:] = 99.0


def setup(cube):
    at, rng = Place(cube), cube.rng
    at.x, at.y, at.z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    s = {"score": Score(fade=False), "hero": Hero("drums"), "at": at}
    # The front square's edges, then the sides of the top one: where feathers may fall
    legs = [(3, 7), (3, 1), (7, 5), (3, 7), (3, 1), (7, 5), (2, 3), (6, 7), (2, 0), (6, 4)]
    s["legs"] = [cube.route(a, b) for a, b in legs]
    s["falls"] = [abs(a - b) == 2 for a, b in legs]
    s["leg"] = np.arange(FEATHERS) % len(legs)
    s["born"] = np.full(FEATHERS, 99.0)
    s["home"], s["pace"] = rng.random(FEATHERS), 0.7 + 0.6 * rng.random(FEATHERS)
    # For each hand: along the bottom, along the top, and down its own post
    s["reach"] = [[cube.route(1, 5), cube.route(3, 7), cube.route(3, 1)],
                  [cube.route(5, 1), cube.route(7, 3), cube.route(7, 5)]]
    s["fold"] = np.where(np.sin(at.y * 17 + 2.0 * at.x) > 0.1, 1.0, 0.30).astype(np.float32)
    s["face"] = (0.30 + 0.70 * np.clip((at.z + 1) / 2, 0, 1) ** 1.5).astype(np.float32)
    s["crumbs"] = (at.grain > 0.90) & (at.y < -0.05) & (at.z > 0.6) & (np.sin(9 * at.y + 5 * at.x) > 0.55)
    s["posts"] = [np.flatnonzero((at.x * k > 0.7) & (at.z > 0.7)) for k in (-1, 1)]
    # Parts of the sums that never change
    s["delay"] = 0.9 * (1 - at.z)
    s["dome"] = 0.50 * (1 - at.x**2)
    s["crease"], s["lean"], s["tilt"] = 5 * at.x, np.sin(9 * at.x), 4 * at.x + 3 * at.z
    s["low_front"] = np.flatnonzero((at.z > 0.6) & (at.y < -0.6))
    s["low_side"] = np.flatnonzero((np.abs(at.x) > 0.7) & (at.y < -0.6))
    s["skirt"] = (s["fold"] * (at.y > -0.7) * s["face"] * np.where(at.z > 0.6, 1.0, 0.6)).astype(np.float32)
    s["hang"] = (s["fold"] * s["face"] * np.where(at.z > 0.6, 1.0, 0.5)).astype(np.float32)
    s["share"] = np.clip(0.5 + 1.2 * at.x, 0, 1).astype(np.float32)
    _clear(s)
    return s


def _near(leg, place, reach):
    """The few lights within reach of a place on an edge, and how far along they are."""
    idx, along = leg
    a, b = np.searchsorted(along, (place - reach, place + reach))
    return idx[a:b], along[a:b]


def _low(wave):
    """The sub, and the growl above it, straight from the sound."""
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    return float(np.sqrt(np.square(spec[1:3]).sum())), float(np.sqrt(np.square(spec[4:9]).sum()))


def _smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def render(f, rgb):
    s, c, a, dt = f.state, f.colour, f.audio, f.dt
    at, hero = s["at"], s["hero"]
    score = s["score"].follow(f, hero)
    ear = score.ear
    if f.discontinuity:
        _clear(s)
    # The live tempo may be heard at half speed, or not yet
    bpm = a.bpm * 2 if 0 < a.bpm < 130 else a.bpm
    beats = dt * (bpm if 165 < bpm < 215 else 190) / 60
    alive = 0.15 + 0.85 * min(1.0, 3 * f.energy)

    # --- what's heard: a sub that comes and goes, and a growl that only comes with the jump
    sub = growl = 0.0
    if a.wave is not None and len(a.wave) >= 64:
        sub, growl = _low(a.wave)
    s["loud"] = max(sub, s["loud"] * np.exp(-dt / 25), 1e-3)
    s["growl"] += (growl - s["growl"]) * (1 - np.exp(-dt / 3.0))
    s["heard"] += beats
    score.drop = False
    s["since"] += beats
    s["cycle"] = (s["cycle"] + beats) % 16
    s["thump"] *= np.exp(-beats / 0.8)
    if sub > 0.4 * s["loud"] and f.energy > 0.05:
        if s["gap"] > 5 and s["heard"] > 14:  # the weight lands: somebody jumps in
            s.update(jumping=True, since=0.0, top=0.0)
            s["jumps"] += 1
            s["born"][:] = 0.4 + 0.3 * s["home"]  # already in the air
            score.drop = True
        elif 2.9 < s["gap"] < 4.6:  # the hole in the drum pattern is where the sheet flies
            s["cycle"] = 5.0
        if s["gap"] > 0.3:
            s["thump"] = 1.0
        s["gap"] = 0.0
    else:
        s["gap"] += beats
    if s["jumping"]:
        s["top"] = max(s["top"], s["growl"])
        if s["since"] > 24 and s["growl"] < 0.46 * s["top"]:
            s["jumping"], s["left"], s["cycle"] = False, 1.0, 2.0  # the sheet is flung again
    s["storm"] += (s["jumping"] - s["storm"]) * (1 - np.exp(-beats / (0.12 if s["jumping"] else 1.5)))
    storm, bed = s["storm"], 1 - s["storm"]
    s["wrinkle"] = (s["wrinkle"] + beats / 7) % 1
    pinned = _smooth((s["gap"] - 4.2) / 0.8) * (f.energy > 0.02) * (s["heard"] > 14)

    # --- the sheet, thrown from the front so the back follows
    if bed > 0.02:
        local = s["cycle"] - s["delay"]
        lift = np.where(local < 6, _smooth((local - 2.0) / 1.3), 1 - _smooth((local - 5.5) / 8.0))
        if pinned > 0:
            lift = np.maximum(lift, pinned)
        air = 4 * lift * (1 - lift)
        height = 1.72 * lift - 0.86 + air * (s["dome"] + 0.10 * np.sin(s["crease"] + 0.9 * s["cycle"]))
        height = np.minimum(height, 0.86) + (0.05 * s["thump"]) * s["lean"] * air
        off = at.y - height
        cloth = np.clip(1.6 - np.abs(off) / 0.10, 0, 1)
        hung = np.maximum(air, 0.85 * lift)  # it hangs down the posts all the while it's up
        long = 0.25 + 0.55 * air + 0.75 * lift
        drape = (off < 0) * np.clip(1.25 + off / long, 0, 1) * hung  # hanging folds
        hem = np.clip(1.6 - np.abs(off + long) / 0.06, 0, 1) * hung * s["face"]
        flat = np.clip(1 - 9 * lift, 0, 1)  # lying on the floor, dimmer, with its wrinkle
        glow = cloth * (1.0 - 0.72 * flat - 0.35 * np.clip((lift - 0.9) * 10, 0, 1))
        for part, line, way, much in ((s["low_front"], at.x, 1, 0.75), (s["low_side"], at.z, -1, 0.5)):
            ridge = way * (2.2 * ((s["wrinkle"] + 0.45 * (way < 0)) % 1) - 1.1)
            glow[part] += much * flat[part] * np.clip(1.7 - np.abs(line[part] - ridge) / 0.13, 0, 1)
        if pinned > 0:  # held on the roof, and drawn in to one thread at the front
            keep = np.abs(at.x) < 1.05 - 1.0 * np.clip((s["gap"] - 4.8) / 3.8, 0, 1)
            glow *= 1 - pinned * (1 - keep * (at.z > 0.6))
        glow *= s["face"] * bed * alive * (1 - 0.45 * pinned)
        rgb += c["cotton"] * glow[:, None]
        rgb += c["shade"] * (drape * s["hang"] * 0.75 * (1 - pinned) * bed * alive)[:, None]
        rgb += c["cotton"] * (hem * 0.75 * (1 - pinned) * bed * alive)[:, None]

    # --- jumped in: gathered walls that bounce, with the feathers over them
    walls = -1.0
    if storm > 0.02:
        go = s["since"]
        each = 2 if s["jumps"] > 2 else 4  # beats in the air. Later on they get wilder.
        bounce = abs(np.sin(np.pi * go / each)) if go > each / 2 else 1.0
        if s["jumps"] > 1:  # two of them, never up together
            other = abs(np.cos(np.pi * go / each)) if go > each / 2 else 1.0
            share = s["share"]
            bounce = bounce * (1 - share) + other * share
        snap = 1 - np.exp(-go / 0.25)
        walls = -1.0 + snap * (0.55 + 1.15 * bounce) + 0.10 * np.sin(s["tilt"] + (1.6 * go) % 6.28318)
        off = at.y - walls
        hem = np.clip(1.7 - np.abs(off) / 0.13, 0, 1)
        body = (off < 0) * s["skirt"]
        rgb += c["cotton"] * (hem * s["face"] * storm)[:, None]
        rgb += c["shade"] * (body * (0.62 + 0.30 * ear.rumble) * storm)[:, None]
        part = s["low_front"]  # where they land
        down = 1 - (bounce if np.ndim(bounce) == 0 else bounce[part])
        rgb[part] += c["cotton"] * np.reshape(0.8 * storm * down * np.ones(len(part)), (-1, 1))

        if go < 4:  # the jump itself: the whole sheet comes down the posts at once
            fell = 1.05 - 2.2 * min(1.0, go / 0.2)
            white = (at.y > fell) * s["face"] * min(1.0, max(0.0, (4 - go) / 2.5))
            np.maximum(rgb, c["cotton"] * white[:, None], out=rgb)

    # Feathers come up with every landing and take their time coming down
    if s["jumping"] and int(s["since"] / 4) != int((s["since"] - beats) / 4):
        tired = np.flatnonzero(s["born"] > 7)[:12]
        s["born"][tired] = 0.6 * s["home"][tired]
        s["home"][tired] = f.cube.rng.random(len(tired))
    s["born"] += beats
    for i in np.flatnonzero(s["born"] < 11):
        age, k = s["born"][i], s["leg"][i]
        sway = np.sin(0.9 * age * s["pace"][i] + 6 * s["home"][i])
        if s["falls"][k]:
            place = -0.05 + age * 0.11 * s["pace"][i] + 0.035 * sway
        else:
            place = 0.08 + 0.84 * s["home"][i] + 0.10 * sway
        idx, along = _near(s["legs"][k], place, 0.05)
        fade = min(1.0, age / 0.4) * np.clip((11 - age) / 4, 0, 1)
        soft = np.clip(1.6 - np.abs(along - place) / 0.030, 0, 1) * fade
        rgb[idx] *= (1 - soft)[:, None]  # yellow even against the white sheet
        rgb[idx] += c["feather"] * (soft * 1.1)[:, None]
    if s["left"] > 0:  # some of them stay in the room
        rgb += c["feather"] * (s["crumbs"] * 0.35 * s["left"] * bed * alive)[:, None]

    # --- the hands, one tug for each hit
    if hero.note and f.energy > 0.05:
        s["side"] ^= 1
        s["tucks"] += 1
        s["hands"][s["side"]] = [0.0, s["tucks"] // 2]
    if bed > 0.02 and pinned < 1:  # a hand on each front post holds the hem
        grip = -0.45
        if s["cycle"] > 2:
            grip = 0.05 * np.sin(1.3 * s["cycle"]) + (0.0 if s["cycle"] < 7.5 else -0.45 * _smooth((s["cycle"] - 7.5) / 5))
        for part, hand in zip(s["posts"], s["hands"]):
            tug = max(0.0, np.sin(np.pi * min(1.0, hand[0] / 1.1)))
            held = np.clip(1.6 - np.abs(at.y[part] - grip - 0.22 * tug) / 0.15, 0, 1) * bed * (1 - pinned) * alive
            rgb[part] *= (1 - np.minimum(1, held))[:, None]
            rgb[part] += c["hand"] * (held * (0.65 + 0.35 * tug))[:, None]
    front = s["cycle"]
    high = front > 2.6 and front < 7.5 or pinned > 0.5 or s["jumping"]
    low = not high and (front > 13 or front < 2)
    gone = 1 - pinned
    for side, (hand, reach) in enumerate(zip(s["hands"], s["reach"])):
        hand[0] += beats
        pull = max(0.0, np.sin(np.pi * min(1.0, hand[0] / 1.1)))
        which = 1 if high else 0 if low else 2
        if low and hand[1] % 3 == 2:
            which = 2  # now and then, pull the corner down straight
        start = 0.10
        if which == 2:
            lifted = 1 - _smooth((front - 6) / 8.0) ** 0.8 if front > 6 else 0.0
            start = 0.93 - 0.86 * lifted
            pull = -pull if start > 0.6 else pull
        place = start + 0.34 * pull
        size = 0.055
        idx, along = _near(reach[which], (place + start) / 2, abs(place - start) / 2 + 0.11)
        fist = np.clip(1.8 - np.abs(along - place) / size, 0, 1)
        arm = 0.40 * ((along - start) * (along - place) < 0)
        strong = (0.35 + 0.65 * min(1.0, abs(pull) * 1.5)) * gone * alive
        block = np.maximum(fist, arm) * strong
        rgb[idx] *= (1 - np.minimum(1, 1.2 * block))[:, None]
        rgb[idx] += c["hand"] * (block * 1.3)[:, None]

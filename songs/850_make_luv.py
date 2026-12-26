"""A honey trap at the hotel bar. The posts are pencil stems, the top corners are two slim martini glasses,
left and right, and an olive rolls round each rim to a new spot on every sung note. Through the intro they
sit apart in the dark, and scene by scene they lean closer. In a breakdown they're drained: rims, olives and
a few lazy bubbles. The drop is the clink: a white flash along the front of the bar, sparks run down both stems, and
a thick river of peach pours over the whole roof from one glass into the other, fills it, runs over and puddles on the
floor. Every eight bars the other one pours. At the second drop both pour at once, peach and champagne meet in the
middle and the floor is flooded. The bass heaves the puddles, the kick thumps the glasses' feet, the snare rings them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "3742937_Make_Luv_Original_Mix", "artist": "", "bpm": 124.79, "seconds": 212}
SWATCHES = {"peach": "#ff5a2c", "champagne": "#ffc04a", "glass": "#9c5cff", "olive": "#5dff1e", "pimento": "#ff1020", "clink": "#fff2d8"}
KNOBS = {"olives": Knob(1.0, 0, 1.5), "pour": Knob(1.0, 0.3, 2.0)}
PADS = {"clink": Pad("fire", "clink"), "top up": Pad("hold", "champagne")}
LOW, SLIM = 0.18, 0.72  # where the bowl starts on its stem, and how wide it opens


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    m = float(np.abs(cube.corner_xyz).max())
    u, w = np.maximum(m - np.abs(x), 0), np.maximum(m - np.abs(z), 0)  # away from the stem, along the bar and across it
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube), "m": m,
            "x": x, "y": y, "z": z, "u": u, "w": w, "right": x > 0, "front": z > 0, "side": (x > 0).astype(int), "axis": np.hypot(u, w),
            "stem": (u < 0.3) & (w < 0.3), "bar": (y > m - 0.32) & (w < 0.32), "floor": (y < 0.32 - m) & (w < 0.32),
            "clink": np.sqrt(x**2 + (y - m) ** 2 + np.minimum(np.abs(z - m), np.abs(z + m)) ** 2),
            "roof": y > m - 0.36, "shelf": (y > m - 0.36) & (z > m - 0.36), "wet floor": (y < 0.36 - m) & (z > m - 0.36),
            "thump": 9.0, "ring": 9.0, "heave": 0.0, "wait": 0.0,
            "fizz": cube.rng.random(8).astype(np.float32),
            # what's going on
            "fill": np.array([0.55, 0.55]), "lean": 0.0, "slosh": np.zeros(2), "rock": np.zeros(2),
            "olive": np.array([-0.6, 0.6]), "goal": np.array([-0.6, 0.6]), "way": np.array([1.0, -1.0]), "plump": 0.0,
            "flow": 0.0, "spark": 99.0, "rise": 0.0, "pouring": 0.0, "turn": 0, "spill": 0.0}


def pour(rgb, c, **light):
    """Add several colours in one go."""
    rgb += np.stack([np.asarray(v, np.float32) for v in light.values()], 1) @ np.stack([c[k] for k in light])


def ease(now, goal, beats, slow):
    return now + (goal - now) * (1 - np.exp(-beats / slow))


def render(f, rgb):
    st, h, g, c = f.state, f.state["hero"], f.state["at"], f.colour
    s = st["score"].follow(f, h)
    ear, m, beats = s.ear, st["m"], f.dt / s.span
    x, y, u, w, right = st["x"], st["y"], st["u"], st["w"], st["right"]
    if f.discontinuity:
        st["spark"], st["pouring"], st["spill"], st["wait"] = 99.0, 0.0, 0.0, 0.0
    awake = min(1.0, 0.25 + 2.5 * f.energy)

    # --- the story: who's pouring, how close they lean
    soon = f.drop_in(3 * s.span) if s.calm > 1 else None  # if the deck can see it coming, the glasses are drained in time
    if s.drop or s.since < 8:
        st["wait"] = 0.0
    elif s.calm > 8:
        st["wait"] = 6.0  # they stay drained until the clink, even if the beat creeps back first
    elif s.calm == 0:
        st["wait"] = max(0.0, st["wait"] - beats)
    dry = s.since > 8 and (s.calm > 3 or soon is not None or st["wait"] > 0)
    st["thump"] = 0.0 if ear.beat and s.drive > 0.3 else st["thump"] + beats
    st["ring"] = 0.0 if ear.snap and s.drive > 0.3 else st["ring"] + beats
    st["heave"] = ease(st["heave"], ear.rumble * s.drive, beats, 0.08 if ear.rumble * s.drive > st["heave"] else 0.4)
    clink = s.drop or f.pad["clink"].pressed
    st["spark"] = 0.0 if clink else st["spark"] + beats
    st["turn"] = int(s.scene) % 2
    pours = s.drive > 0.5 and (s.drops > 0 or s.opened > 16) and not dry
    st["pouring"] = 1.0 if s.drop else ease(st["pouring"], float(pours), beats, 0.5)
    st["flow"] += beats * f.knob["pour"]
    giver = st["turn"]  # 0 the left glass, 1 the right
    lean = 0.12 if dry else 1.0 if s.since < 32 else 0.35 + 0.22 * min(3, s.opened // 32 % 4)
    st["lean"] = ease(st["lean"], lean, beats, 0.25 if s.since < 2 else 3.0)
    want = np.array([0.55, 0.55])
    if dry:
        want[:] = 0.02
    elif pours:
        want[giver], want[1 - giver] = 0.22, 1.08
    if f.pad["top up"].active:
        want[:] = 1.1
    st["fill"] = ease(st["fill"], want, beats, 1.5 if s.since < 4 else 5.0 if pours else 1.2)
    st["spill"] = ease(st["spill"], float(pours and st["fill"].max() > 0.85), beats, 2.0)
    # the wine rocks in the glass, pushed by the kick
    if ear.kick:
        st["rock"] += np.array([1.0, -1.0]) * (0.9 if ear.beats % 2 else -0.9)
    if beats:
        step = min(beats, 0.12)
        st["rock"] += (-9.0 * st["slosh"] - 1.6 * st["rock"]) * step
        st["slosh"] = np.clip(st["slosh"] + st["rock"] * step, -0.5, 0.5)

    # --- the two bowls: cones round the stems, opening wider as they lean in
    side = st["side"]
    reach = float(1 + 0.62 * st["lean"])
    r = np.hypot(u / reach, w / float(1 + 0.15 * st["lean"]))
    deep = (y - LOW + 0.02) * SLIM - r  # metres inside the cone
    bowl = np.clip(deep / 0.03 + 0.5, 0, 1)
    tilt = st["slosh"] + 0.35 * st["pouring"] * np.where(np.arange(2) == giver, 1.0, -0.3)
    top = (LOW + st["fill"] * (m + 0.1 - LOW) - 0.35 * tilt).astype(np.float32)[side] + tilt.astype(np.float32)[side] * u
    wet = bowl * np.clip((top - y) / 0.03 + 0.5, 0, 1)
    face = bowl * np.clip(1.5 - np.abs(top - y) / 0.05, 0, 1)  # the shining surface
    rim = np.clip(1.4 - np.abs(deep) / 0.045, 0, 1) * (y > LOW)
    foot = np.clip((0.34 - st["axis"]) / 0.03, 0, 1) * (y < 0.14 - m)
    stem = st["stem"] * (y < LOW) * (st["axis"] < 0.24)

    big = np.exp(-s.since / 16) if s.drops else 0.0  # the glasses blaze after a clink
    glow = wet * (np.where(st["stem"], 0.70, 0.60) + 0.15 * ear.thump + 0.45 * big) * awake * (0.4 if dry else 1.0)
    peach, gold = glow * ~right, glow * right
    if s.drops and s.since < 16:  # the shock runs down both stems, each in the other one's drink
        rush = st["stem"] * (y < LOW) * (LOW - y < s.since * 0.8) * (0.9 * (1 - s.since / 16))
        peach, gold = peach + rush * right, gold + rush * ~right
    white = face * 0.55 * awake
    ringing = np.exp(-st["ring"] / 0.4)
    white = white + rim * (0.9 * ringing * awake)
    violet = (0.55 * rim + (0.45 + 0.75 * np.exp(-st["thump"] / 0.35)) * foot + (0.42 - 0.2 * dry) * stem * np.where(st["front"], 1.0, 0.25)) * awake
    # each glass shines on the floor in front of it, as far as the bass throws it
    shine_ = st["wet floor"] * (u < 0.25 + 1.1 * st["heave"]) * ((u * 4.5 - st["flow"] * 0.5) % 1 < 0.75) * (0.25 + 0.65 * st["heave"]) * awake
    peach, gold = peach + shine_ * ~right, gold + shine_ * right

    # --- the pour: hard slugs of wine across the bar, and down into the other glass
    if st["pouring"] > 0.02:
        way = np.full(len(x), 1 if giver == 0 else -1, np.float32)
        gives = np.full(len(x), giver)
        if s.drops > 1:  # round the bar: the back goes the other way
            way = np.where(st["front"], way, -way)
            gives = np.where(st["front"], gives, 1 - gives)
        run = (x * way + m) / (2 * m)  # 0 at the glass that pours, 1 at the one that fills
        beads = (run * 3 - st["flow"] * 0.75) % 1.0
        slug = st["bar"] * (st["front"] | (s.drops > 1)) * ((beads > 0.34) & (beads < 0.9)) * (0.55 + 0.45 * beads)
        wine = slug * st["pouring"] * (0.55 + 0.45 * s.storm)
        # over the brim: it slides down the stem of the full glass and puddles along the floor
        if st["spill"] > 0.02:
            full = side != gives
            slide = ((m - y) * 0.9 + st["flow"] * -0.8) % 1.3
            drip = full * st["stem"] * (y < LOW) * (slide < 0.42)
            puddle = st["floor"] * full * np.clip((st["spill"] * 1.15 + 0.1 * np.sin(st["flow"] * np.pi / 2) - u) / 0.04, 0, 1)
            wine = wine + (drip * 0.8 + puddle * 0.45) * st["spill"]
        if s.since < 10:  # the clink spills the lot: a river over the whole roof, held for two bars
            fade = np.clip((10 - s.since) / 2, 0, 1)
            waves = np.where((run * 2.5 - st["flow"] * 0.9) % 1.0 < 0.80, 1.0, 0.30) * fade
            wine = wine * (1 - fade)
            if s.drops > 1:  # from both at once, and they meet in the middle
                both = st["roof"] * (u < s.since * 1.1) * waves
                peach, gold = peach + both * ~right, gold + both * right
            else:
                peach = peach + st["roof"] * (run < 0.12 + s.since * 0.55) * waves
        if s.drops > 1 and st["pouring"] > 0.5:  # and the floor never dries again
            tide = 0.72 + 0.28 * np.sin(st["flow"] * np.pi / 4)
            swell = (x * 2.2 + st["z"] * 1.7 + st["flow"] * 0.6) % 1.0 < 0.62
            gold = gold + (y < 0.36 - m) * (u < m * tide * min(1.0, s.since / 6 if s.since < 90 else 1.0)) * swell * (0.40 + 0.45 * st["heave"]) * awake
        peach, gold = peach + wine * (gives == 0), gold + wine * (gives == 1)

    # --- lazy bubbles up the stems when it's quiet
    st["rise"] += beats * 0.12
    quiet = np.clip(1 - s.drive * 1.6, 0, 1) if s.opened > 4 or s.drops else 0.6
    if quiet > 0.02:
        for k in range(3):
            up = (st["rise"] + st["fizz"][k] + g.quarter * 0.27) % 1.0
            dot = np.clip(1.6 - np.abs(y - (up * 2 * m - m)) / 0.05, 0, 1) * st["stem"]
            gold = gold + dot * 0.7 * quiet * awake
    pour(rgb, c, peach=peach, champagne=gold, clink=white, glass=violet)
    rgb *= s.light

    # --- the clink: sparks out from where the rims meet
    p = st["spark"]
    if p < 5:
        ring = np.clip(1.5 - np.abs(st["clink"] - 0.1 - 0.85 * p) / (0.07 + 0.03 * p), 0, 1)
        ring *= np.clip(1.2 - p / 4, 0, 1) * (g.lane > 0.25 * min(p, 2.5))
        heart = np.clip((0.42 - st["clink"]) / 0.05, 0, 1) * np.exp(-p / 0.8)
        reach_ = 1.35 if p < 0.8 else 1.35 * np.exp(-(p - 0.8) / 0.8)  # the whole front of the bar, then back into the corners
        flash = st["shelf"] * (u < reach_) * np.exp(-max(0.0, p - 0.8) / 1.2)
        fall = m - y - 1.15 * p
        sparks = st["front"] * st["stem"] * (np.abs(fall) < 0.55) * ((fall * 7 + 3 * g.lane) % 1 < 0.45) * np.clip(1.5 - p / 2.4, 0, 1)
        rgb *= (1 - np.clip(flash, 0, 1))[:, None]
        rgb += c["clink"] * np.maximum(np.maximum(ring, heart), np.maximum(flash, sparks))[:, None]

    # --- the olives: each sung note rolls them to a new place on the rim
    if h.note:
        st["goal"] += st["way"] * (0.45 + 0.35 * h.pitch)
        for k in range(2):
            if abs(st["goal"][k]) > 1:
                st["goal"][k] = np.sign(st["goal"][k]) * (2 - abs(st["goal"][k]))
                st["way"][k] *= -1
        st["plump"] = 1.0
    st["plump"] *= np.exp(-beats / 0.5)
    st["olive"] = ease(st["olive"], st["goal"], beats, 0.22)
    edge = (m - LOW) * SLIM
    q = st["olive"].astype(np.float32)[side]
    ou, ow = np.maximum(-q, 0) * edge * reach, np.maximum(q, 0) * edge
    size = 0.15 + 0.07 * st["plump"] + 0.03 * h.level
    gap = np.sqrt((u - ou) ** 2 + (w - ow) ** 2 + (y - m) ** 2)
    olive = np.clip((size - gap) / 0.02 + 0.5, 0, 1) * min(1.3, f.knob["olives"])
    pip = np.clip((0.055 - gap) / 0.015 + 0.5, 0, 1)
    shine = (0.5 + 0.5 * max(h.level, st["plump"])) * s.hero_light * awake
    dark = np.clip((size + 0.13 - gap) / 0.02, 0, 1)
    rgb *= (1 - dark)[:, None].astype(np.float32)
    pour(rgb, c, olive=olive * (1 - pip) * shine, pimento=pip * shine)

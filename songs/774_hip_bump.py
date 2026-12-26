"""Hips. Two big round peach blocks sit on the bottom corners of the front, with one clean dark gap between them,
and swing side to side on the beat. Each time they reach a post they bump it, and the whole post above them flashes
solid purple for half a beat. After a drop the bump is so hard that it shoots back over the roof and down the back
post as well. A snare makes them jiggle. Up on the top rail a pair of eyes follows them, opening on every word:
I see you, baby. On the drop both hips slam outwards at once, one solid purple ring goes up the
front, over the top and down the back, and then they shake so fast they blur. Later they grind in slow circles, get
down low and come back up, and part and clap, and every new move is sent off with another ring.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I See You Baby (feat. Gramma Funk) - Fatboy Slim Radio Edit", "artist": "Groove Armada, Gramma Funk", "bpm": 129.99, "seconds": 247}
SWATCHES = {"peach": "#ff6a30", "blush": "#ff2a4d", "purple": "#8a12ff", "eye": "#fff0e0", "plum": "#4a0a7a"}
KNOBS = {"hips": Knob(1.0, 0.6, 1.3)}
PADS = {"shake": Pad("hold", "purple"), "bump": Pad("fire", "peach")}
BLUR, GRIND, LOW, CLAP, BUMP = range(5)


def setup(cube):
    at = Place(cube)
    F = np.flatnonzero(at.z > 0.76)
    x, y = at.x[F].astype(np.float32), at.y[F].astype(np.float32)
    # How far along the way up the front, back over the roof and down behind
    way = np.where(at.z > 0.76, at.y, np.where(at.y > 0.76, 2 - at.z, np.where(at.z < -0.76, 4 - at.y, -9)))
    over = np.flatnonzero(way > -5)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "F": F, "x": x, "y": y,
            "post": (np.abs(x) > 0.72).astype(np.float32), "frame": ((np.abs(x) > 0.72) | (y > 0.72)).astype(np.float32),
            "over": over, "way": way[over].astype(np.float32),
            "rail": np.flatnonzero((y > 0.86) & (np.abs(x) < 0.80)),
            # From the top of each front post back along the roof and down the back post
            "arch": [np.flatnonzero((at.z <= 0.76) & (at.x * sign > 0.72) & ((at.y > 0.72) | (at.z < -0.72))) for sign in (-1, 1)],
            "side": 1.0, "sway": 0.0, "apart": 0.90, "height": -0.90, "down": 0.0, "flash": [9.0, 9.0], "ring": 9.0,
            "last": -1, "jig": 0.0, "open": 0.0, "look": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    x, y = st["x"], st["y"]
    if f.discontinuity:
        st["flash"], st["ring"] = [9.0, 9.0], 9.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.45 and s.since < 900 or f.pad["shake"].held
    if storm:  # shake for eight bars, then grind, get low, clap; the second drop starts from the clap
        scene = (BLUR, GRIND, LOW, BLUR, CLAP)[(s.scene + 3 * (s.drops > 1) * (s.drops - 1)) % 5]
        if s.since < 16 or f.pad["shake"].held:
            scene = BLUR  # every drop begins with the shake
    else:
        scene = (BUMP, GRIND, BUMP, LOW)[s.opened // 32 % 4]
    slam = s.since < 1.5
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-b / beats))

    # --- a new move is sent off with a ring, and so is a drop
    st["ring"] += b
    if s.drop or storm and s.since < 900 and s.scene != st["last"] and ear.beat and s.since > 8:
        st["ring"] = 0.0
    st["last"] = s.scene

    # --- where the hips are. They get to the post exactly on the beat, and wait there.
    if ear.beat:
        st["side"] *= -1
    phase = float(f.audio.beat) % 1.0
    beat = ear.beats + phase
    groove = 0.35 + 0.65 * s.drive
    swing = st["side"] * np.tanh(2.2 * np.cos(np.pi * phase)) / np.tanh(2.2)
    sway, height, apart, r = 0.36 * swing, -0.90, 0.90, 1.0
    if scene == BLUR:
        sway = 0.24 * np.sin(4 * np.pi * phase)
    elif scene == GRIND:
        turn = np.pi * beat / 2
        sway, height = 0.38 * np.cos(turn), -0.60 + 0.34 * np.sin(turn)
    elif scene == LOW:
        st["down"] = ease(st["down"], 1.0 if ear.beats // 4 % 2 == 0 else 0.0, 0.8)
        height, sway = 0.35 - 1.40 * st["down"], 0.5 * sway
    elif scene == CLAP:
        sway, apart = 0.0, 0.35 + 1.15 * abs(np.sin(np.pi * phase))
    if slam:
        sway, apart, height = 0.0, 1.12, -0.90
    quick = 0.03 if slam else 0.06
    st["sway"] = ease(st["sway"], sway * groove * f.knob["hips"], quick)
    st["apart"] = ease(st["apart"], apart, quick)
    st["height"] = ease(st["height"], height, 0.12)
    if ear.snap and s.drive > 0.35:
        st["jig"] = 1.0
    st["jig"] = ease(st["jig"], 0.0, 0.18)
    r = (r + 0.12 * st["jig"] + 0.04 * ear.thump) * f.size ** 0.3
    middle, up = st["sway"], y - np.float32(st["height"])

    # --- the hips: solid, hard-edged, with a dark line all round and a dark gap between
    solid = room = 0
    ghosts = (-0.20, 0.0, 0.20) if scene == BLUR and not slam else (0.0,)  # so fast there are three of everything
    for off in ghosts:
        d = np.hypot(np.abs(x - np.float32(middle + off)) - np.float32(st["apart"]), up) - np.float32(r)
        solid = solid + np.clip(0.5 - d * 25, 0, 1) / len(ghosts)
        room = np.maximum(room, np.clip(1.5 - d * 14, 0, 1))
    gap = np.clip((np.abs(x - np.float32(middle * (0.4 if scene == BLUR else 1.0))) - np.float32(0.13)) * 25, 0, 1)
    if scene == CLAP and phase < 0.25 and s.drive > 0.35:
        gap = 1.0                                                          # clapped shut
    solid = solid * gap
    round_ = np.clip(up * np.float32(0.5 / r) + 0.75, 0.25, 1)             # lit from above, so they look round
    glow = (0.72 if storm else 0.52) + 0.18 * ear.thump * s.drive
    fr = (solid * round_ * np.float32(glow))[:, None] * c["peach"]
    fr += (solid * (1 - round_) * np.float32(0.6 * glow))[:, None] * c["blush"]
    fr += (solid * np.float32(0.15 * st["jig"]))[:, None] * c["eye"]
    clear = 1 - room

    # --- the bump: the whole post above the hip, solid, for half a beat
    hit = ear.beat and s.drive > 0.35
    if scene == GRIND or scene == LOW:
        hit = hit and ear.beats % 2 == 0
    if hit or s.drop or f.pad["bump"].pressed:
        both = storm and scene in (BLUR, LOW) or s.drop
        for i in (0, 1):
            if both or (st["sway"] > 0) == bool(i) and scene != CLAP or scene == CLAP and ear.beats % 2 == i:
                st["flash"][i] = 0.0
    purple = np.zeros(len(x), np.float32)
    for i, sign in enumerate((-1, 1)):
        st["flash"][i] += b
        if st["flash"][i] < 0.5:
            purple += st["post"] * (x * sign > 0)
            if storm:                                                      # hard enough to shoot over the roof too
                rgb[st["arch"][i]] += c["purple"] * np.float32(0.85 * alive)
    fr += (purple * clear * np.float32(alive))[:, None] * c["purple"]
    # the rest of the frame waits in dim plum
    fr += (st["frame"] * (1 - purple) * clear * np.float32((0.35 if storm else 0.55) * (0.5 + 0.5 * h.level)))[:, None] * c["plum"]
    rgb[st["F"]] += fr * np.float32(alive)

    # --- one solid ring, up the front, over the top and down the back
    if st["ring"] < 3.2:
        head = np.float32(-1.0 + 2.0 * st["ring"])
        band = np.clip((np.float32(0.34) - np.abs(st["way"] - head)) * 20, 0, 1)[:, None]
        px = np.flatnonzero(band[:, 0])
        rgb[st["over"][px]] = rgb[st["over"][px]] * (1 - band[px]) + band[px] * c["purple"] * alive
    rgb *= s.light

    # --- I see you: two eyes on the top rail, watching
    if h.note:
        st["open"] = 1.0
    st["open"] = ease(st["open"], 0.45 * h.level, 0.7)
    st["look"] = ease(st["look"], np.clip(middle * 0.9, -0.35, 0.35), 0.35)
    rail = st["rail"]
    away = np.abs(np.abs(x[rail] - np.float32(st["look"])) - np.float32(0.30))
    lid = 0.05 + 0.13 * st["open"]
    eyes = np.clip((lid - away) * 30, 0, 1) * (0.15 + 0.85 * st["open"])
    rail = st["F"][rail]
    rgb[rail] *= (1 - np.clip(1.6 - away / 0.22, 0, 1) * min(1.0, 2 * st["open"]))[:, None]
    rgb[rail] += c["eye"] * (eyes * alive * s.hero_light * 1.2)[:, None]
    f.light("shake", c["purple"], 0.3 + 0.7 * ear.thump)

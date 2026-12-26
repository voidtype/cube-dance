"""A hat far too big for the man. A dented camel crown with a dark ribbon and a floppy brim fills the
top of the cube, and below it there are only two white cuffs, clapping. Every clap bumps the hat up
and it flops back over where his eyes should be. The choir lifts and tilts it and there's nothing but
butter-yellow daylight underneath. Each chorus brings more pairs of cuffs, and by the last one the
crown has popped like a lid and the light goes straight up and out of the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Happy", "artist": "Pharrell Williams", "bpm": 159.96, "seconds": 232}
SWATCHES = {"camel": "#a8480c", "ribbon": "#3a0f04", "brim": "#ffa050", "cuff": "#ffffff",
            "butter": "#ffd81a", "noon": "#fff09a"}


def setup(cube):
    at = Place(cube)
    floor, roof = at.y < -0.80, at.y > 0.80
    front, back = at.z > 0.80, at.z < -0.80
    left, right = at.x < -0.80, at.x > 0.80
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "at": at,
        "hat": at.z > -0.05,                            # the crown leans out at the crowd
        "post": at.post | at.corner & (np.abs(at.x) > 0.8) & (np.abs(at.z) > 0.8),
        # Where each pair of hands works, and the way they move: his own, then the friends who turn up
        "hands": [(np.flatnonzero(m), w[m]) for m, w in (
            (floor & front, at.x), (floor & left, at.z), (floor & right, at.z), (roof & front, at.x), (floor & back, at.x))],
        "lift": 0.0, "speed": 0.0, "apart": 0.8, "tilt": 0.0, "lean": 1.0, "claps": 0, "turn": 0.0, "pop": 0.0,
        "choir": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(lift=0.0, speed=0.0, apart=0.8, tilt=0.0, pop=0.0)
    alive = min(1.0, 3 * f.energy)
    sing = float(np.clip(s.storm * 2.5 - 1.5, 0, 1))        # the chorus only
    hold = float(np.clip((s.togo - 0.5) / 9, 0.25, 1)) if s.togo < 10 and s.since > 20 else 1.0
    clap = ear.snap or ear.beat and st["apart"] > 0.44 and ear.beats % 2 == 1

    # --- how the hat moves: a floppy thing on a spring ------------------------------------
    if clap:
        st["claps"] += 1
        st["apart"], st["lean"] = 0.0, -st["lean"]
        st["speed"] += 0.34 + 0.16 * sing
    elif ear.beat:
        st["speed"] += 0.16
    step = min(beats, 0.25)
    st["speed"] += (-7.0 * st["lift"] - 1.7 * st["speed"]) * step
    st["lift"] = float(np.clip(st["lift"] + st["speed"] * step, -0.25, 0.5))
    st["choir"] += (max(h.level * 0.5, sing) - st["choir"]) * (1 - np.exp(-beats / 0.6))
    st["tilt"] += (st["lean"] * (0.07 + 0.25 * st["choir"]) - st["tilt"]) * (1 - np.exp(-beats / 0.35))
    st["pop"] += (float(s.drops >= 4 and sing > 0.5) - st["pop"]) * (1 - np.exp(-beats / 0.4))
    st["turn"] += beats
    pop, scene = st["pop"], s.scene % 4
    # Hands fly open after a clap, then drift in again, ready for the next
    st["apart"] += (0.46 - st["apart"]) * (1 - np.exp(-beats / 0.28))

    height = -0.12 + 0.55 * st["choir"] + 1.1 * st["lift"] - 0.25 * (1 - hold)
    brim = height + st["tilt"] * g.x + 0.10 * g.z
    over = g.y - brim

    # --- daylight, where a face ought to be ------------------------------------------------
    if sing > 0.01:
        under = (over < -0.20) & st["post"]
        if scene == 0:                                     # wide open
            day = under
        elif scene == 1:                                   # one side dances, then the other
            day = under & (np.sign(g.x * g.z) == (1 if ear.beats % 2 else -1)) | under & (g.y < -0.55)
        elif scene == 2:                                   # slats of sun coming down a step a beat
            fall = np.floor(st["turn"] * 2) / 2
            day = under & ((g.y * 1.6 + fall * 0.5) % 1.0 < 0.55)
        else:                                              # beams fanned out from under the hat
            fan = np.arctan2(g.x, brim + 0.25 - g.y) + 0.35 * st["tilt"]
            day = (over < -0.20) & ((fan * 2.4 + 0.25 * np.floor(st["turn"])) % 1.0 < 0.45)
        near = np.where(g.z > 0, 1.0, 0.55)
        rgb += c["butter"] * (day * near * (0.62 + 0.38 * ear.thump) * sing * alive)[:, None]
        # The horns and the high voices put a paler edge along the top of the light
        rgb += c["noon"] * ((np.abs(over + 0.27) < 0.07) * st["post"] * h.level * sing)[:, None]

    # --- the hat ----------------------------------------------------------------------------
    hat = st["hat"]
    crown = hat & (over > 0.10)
    dent = np.abs(g.x - 0.5 * st["tilt"]) < 0.15 + 0.10 * ear.thump
    felt = (0.50 + 0.30 * ear.thump) * np.where(dent & (g.y > 0.8), 0.12, 1.0)
    if pop > 0.02:                                         # the lid's off
        felt = felt * np.where(over > 0.45, 1 - pop, 1.0)
    paint = alive * (0.35 + 0.65 * hold)
    rgb[crown] = c["camel"] * (felt[crown] * paint)[:, None]
    ribbon = hat & (over > 0.10) & (over < 0.34)
    rgb[ribbon] = c["ribbon"] * (paint * (0.6 + 0.4 * ear.rumble))
    edge = np.abs(over) < 0.10
    rgb[edge & hat] = c["brim"] * paint
    rgb[edge & ~hat] = c["brim"] * (0.5 * paint)
    if pop > 0.02:                                         # daylight straight up and out
        rise = (g.y * 0.9 - st["turn"] * 0.5) % 1.0
        shaft = (over > 0.38) & st["post"] & (rise < 0.55)
        rgb[shaft] = c["butter"] * (pop * (0.7 + 0.3 * ear.thump))
        gleam = (g.y > 0.8) & ~st["post"] & (np.abs(np.abs(g.x) - 0.9 * (1 - ear.thump)) < 0.16)
        rgb[gleam] = c["noon"] * (pop * ear.thump)

    # --- the hands ----------------------------------------------------------------------------
    rgb *= s.light
    hit = float(np.exp(-st["apart"] / 0.16))
    friends = 5 if s.drops >= 4 else min(4, max(1, s.drops))
    pairs = st["hands"][:friends if sing > 0.4 else 1]
    for i, (where, along) in enumerate(pairs):
        apart = 0.19 + st["apart"]
        gap = np.abs(np.abs(along) - apart)
        cuff = gap < 0.18
        bare = gap < 0.28                                  # a dark sleeve keeps them clear of the light
        rgb[where[bare]] *= 0.05
        rgb[where[cuff]] = c["cuff"] * ((0.72 + 0.28 * hit) * alive * max(s.hero_light, 0.15) * (1.0 if i == 0 else 0.8))
        if hit > 0.05:                                     # the smack
            spark = np.abs(np.abs(along) - 0.36 - 0.9 * st["apart"]) < 0.05
            rgb[where[spark]] = c["noon"] * hit

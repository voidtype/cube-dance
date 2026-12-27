"""A white second hand under the floor. Each height remembers an older position
of the hand, so the high whine winds it into a screw. The kick punches two
holes through indigo time, and the snare slices it down from the roof.
In the break the hand stops from the feet up. At impact it straightens, then
runs backwards against its copper future. The return folds time at the waist.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Timewarp VIP", "artist": "Sub Focus", "bpm": 174, "seconds": 263}
SWATCHES = {"ice": "#c8f5ff", "indigo": "#4419f6", "copper": "#ff5012", "arc": "#108aff"}


def setup(cube):
    g = Place(cube)
    angle = (np.arctan2(g.x, g.z) * (2 / np.pi)).astype(np.float32)
    up = g.up.astype(np.float32)
    # Delay lines with 96 taps. Full height and two hinged half heights.
    row = np.rint(up * 96).astype(int)
    return dict(score=Score(), hero=Hero("lead", 295, 485), bass=Hero("bass", 52, 205),
                a=angle, row=row, fold=abs(2 * row - 96), delay=np.linspace(0, 1, 97),
                front=np.where(g.z > 0, 1., .29).astype(np.float32),
                low=(np.abs(angle) + up).astype(np.float32),
                high=(abs(angle) + 1 - up).astype(np.float32),
                y=up, post=g.post, history=[], clock=0., phase=0., kick=9., cut=9.,
                rate=0., impulse=0., pitch=.5, mark=0)


def band(d, width):
    return np.clip((width - np.abs(d)) * 45 + .5, 0, 1)


def arc(a, p):
    delta = a - p
    return delta - 2 * np.rint(delta * .5)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(history=[], clock=0., phase=0., kick=9., cut=9., rate=0.,
                 impulse=0., mark=0, hero=Hero("lead", 295, 485), bass=Hero("bass", 52, 205))
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    bass = w["bass"].hear(f.audio, e, f.dt, s.span)
    w["clock"] += dt
    if s.drop:
        w["mark"] = e.beats
        w["phase"] = .48 if s.drops % 2 else -.48
        w["history"] = []
    n = e.beats - w["mark"]
    phrase, scene = n // 8 % 4, n // 32 % 4
    go = max(s.drive, .72 * e.drive)
    hit = min(1., max(0., (10 - s.since) / 2))
    live = min(1., 3.4 * f.energy)
    w["kick"] = 0 if e.kick or s.drop else w["kick"] + dt
    w["cut"] = 0 if e.snap else w["cut"] + dt
    w["impulse"] *= np.exp(-dt / .32)
    if h.note:
        w["pitch"] = h.pitch
        w["impulse"] = 1
    # A clipped, pitched turn on the attack. Every fourth pair of bars brakes.
    direction = (-1 if s.drops % 2 else 1) * (-1 if scene == 2 else 1)
    halt = phrase == 3 and n % 8 >= 6 or s.togo < 2
    speed = (.13 + go * (.46 + .21 * (phrase % 2)) + .39 * bass.level +
             (.45 + w["pitch"]) * w["impulse"])
    if s.calm > 4:
        speed = .12 + .6 * w["impulse"] if h.on else .035
    w["rate"] += ((0 if halt else direction * speed) - w["rate"]) * (1 - np.exp(-dt * 14))
    w["phase"] += w["rate"] * dt
    t, p = w["clock"], w["phase"]
    hist = w["history"]
    hist.append((t, p))
    while len(hist) > 2 and hist[1][0] < t - 1.6:
        hist.pop(0)
    times, phases = zip(*hist)
    lag = w["delay"] * (1.36 if scene == 1 else 1.)
    axis = w["fold"] if (s.drops >= 2) != (scene == 3) else w["row"]
    past = np.interp(t - lag, times, phases)
    # Straight at the hit, a spring recoil before the old twist catches up.
    past += direction * lag * 1.22 * np.sin(5 * s.since) * np.exp(-1.45 * s.since)
    a, front = w["a"], w["front"]
    d = arc(a, past.astype(np.float32)[axis])
    future = arc(a, (p + direction * lag * (1.05 + .35 * bass.level)).astype(np.float32)[axis])
    width = .058 + .028 * go + .037 * h.shine + .058 * hit
    # The bass drags a dark blue afterimage away from the sharp white blade.
    offset = .21 + .26 * bass.level
    wake = band(d + direction * offset, .035 + .067 * bass.level)
    rgb += (wake * front**2 * (.39 + .47 * go))[:, None] * c["indigo"]
    if s.drops or phrase in (1, 3):
        mirror = band(future, .037 + .026 * go + .055 * hit)
        rgb += (mirror * front**2 * (.25 + .5 * go + .3 * hit))[:, None] * c["copper"]
    # Fold a radial wave around the two bottom corners. The snare shears
    # the upper half across the grain in the opposite direction.
    if w["kick"] < 1.25:
        r = .17 + 1.62 * w["kick"]
        kick = band(w["low"] - r, .143 + .065 * hit)
        rgb += c["arc"] * (kick * (.5 + .55 * go) * front)[:, None]
    if w["cut"] < .86:
        r = .37 + 1.88 * w["cut"]
        cut = band(w["high"] - r + .23 * a * (1 if phrase < 2 else -1), .114)
        rgb += c["copper"] * (cut * front * (.34 + .65 * go))[:, None]
    # A fixed pair of bearings on the front holds the hand through a rest.
    height = .5 + .31 * np.sin(1.8 * p + w["pitch"] * 3)
    teeth = band(w["y"] - np.where(a > 0, height, 1 - height), .056 + .04 * bass.level)
    rgb += (teeth * w["post"] * front**2 * (.42 + .53 * bass.level))[:, None] * c["arc"]
    hold = .34 + .66 * min(1., max(0., s.togo) / 8)
    rgb *= s.light * hold * (1 - .24 * h.shine)
    hand = band(d, width) * front
    rgb += (hand * (.52 + .45 * h.level + .36 * w["impulse"] + .54 * hit)
            * s.hero_light * (.45 + .55 * hold))[:, None] * c["ice"]
    rgb *= live * (.84 + .25 * hit)

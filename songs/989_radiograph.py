"""Humano under a fluoroscope. A cyan slit travels up paired shins, past a ladder
of ribs to a toothed jaw. Each synth attack parks a second exposure at its pitch.
The kick folds the knees and the clap cracks the clavicles. The first drop leaves
red steel pins behind the slit. Later scans cross, split, then expose both spines."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Humano - Victor Ruiz Remix", "artist": "Dubfire/Oliver Huntemann/Victor Ruiz", "bpm": 125.0, "seconds": 499}
SWATCHES = {"film": "#0056cd", "ray": "#00f3ff", "bone": "#dcffff",
            "steel": "#ff1007", "joint": "#078b9f"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Extend each spine onto the rim of the table so the plate never stalls at a joint.
    spine = cube.posts | cube.corners
    p = np.flatnonzero(spine)
    u = (y[p] + 1) * .5
    ribs = np.abs((u - .5) * 9 - np.rint((u - .5) * 9))
    bars = np.flatnonzero(cube.rails)
    side = np.abs(x[bars]) > np.abs(z[bars])
    axis = np.where(side, z[bars], x[bars]) * 1.3
    return dict(score=Score(), lead=Hero("lead", 302, 755), p=p, u=u,
                right=x[p] > 0, front=z[p] > 0, ribs=ribs, cross=cube.diagonals[p],
                bars=bars, top=y[bars] > 0, side=side, axis=axis,
                near=(z[bars] > 0) | side, beat=0., kick=9., snap=9.,
                pitch=.5, plate=.1, pins=np.zeros(len(p), np.float32), n=0)


def expose(rgb, idx, colour, power):
    lit = np.flatnonzero(power > .012)
    where, val = idx[lit], power[lit].astype(np.float32)
    for i in range(3):
        rgb[where, i] += colour[i] * val


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["lead"]
    s = d["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        d["pins"].fill(0)
        d.update(kick=9., snap=9., plate=.1, pitch=.5, n=0, beat=0.)
    if s.drop:
        d["beat"], d["plate"] = 0., 0.
    d["beat"] += db
    d["kick"] = 0. if e.kick else d["kick"] + db
    d["snap"] = 0. if e.snap else d["snap"] + db
    if h.note:
        d["pitch"] = .16 + .68 * h.pitch
        d["n"] += 1
    hit = np.exp(-h.since / (.32 * s.span))
    drive = max(s.drive, min(1., (10 - s.since) / 2))
    mass = min(1., e.rumble * 1.3)
    block = int(d["beat"] // 8)
    flip, split = block % 2, block // 2 % 2
    mode = (s.scene + max(0, s.drops - 1)) % 4
    glow = min(1., f.energy * 3.5)
    open_up = min(1., max(0., (s.togo - .5) / 8))
    first = max(0., min(1., (10 - s.since) / 2))
    # Move the film continuously even between widely spaced kicks.
    d["plate"] += db * (.055 + drive * (.10 + .09 * mass) + .08 * split)
    u, front, right, ribs = d["u"], d["front"], d["right"], d["ribs"]
    sweep = 1 - abs(d["plate"] % 2 - 1)
    other = (right & bool(split or mode == 1)) ^ (~front & bool(flip)) ^ bool(mode == 3)
    dist = np.abs(u - np.where(other, 1 - sweep, sweep))
    if (mode == 2 and split) or (s.drops >= 2 and first):
        dist = np.minimum(dist, np.abs(u - 1 + sweep))
    active = .094 + .085 * drive + .036 * first
    plate = np.clip((active - dist) * 28, 0, 1)
    stripe = (dist < .045) | ((dist < active) & (ribs < .21))
    strength = np.where(front, 1., .31 * drive)
    expose(rgb, d["p"], c["film"], plate * strength * .5 * front)
    expose(rgb, d["p"], c["ray"], stripe * (front | (dist < .036)) * strength * (.55 + .3 * e.thump))
    # Red implants cool in place. A new exposure only heats the pins it actually touches.
    pins = d["pins"]
    pins *= np.exp(-db / (1.8 + 3 * drive))
    if s.drops:
        np.maximum(pins, ((dist < .13) | (first > .85)) * (ribs > .397) *
                   (front | ((u > .18) & (u < .82) & bool(s.drops >= 2))) * max(first, s.storm), out=pins)
        expose(rgb, d["p"], c["steel"], pins * (1.05 + .36 * mass))
    # Joints take the bass. The two knees snap upward on low attacks.
    knee = .07 + .35 * (1 - np.exp(-4 * d["kick"]))
    bend = np.abs(u - np.where(right & bool(flip), 1 - knee, knee))
    expose(rgb, d["p"], c["ray"], (bend < .081) * np.exp(-1.9*d["kick"]) * drive * strength)
    joint = d["cross"] & (u < .5)
    expose(rgb, d["p"], c["joint"], joint * (.18 + mass * .85) * front * drive)

    a, top, side = d["axis"], d["top"], d["side"]
    r = np.abs(a)
    # Bass bellows on the two lower long sides. A hammer splits the front footboard.
    bellows = (np.abs(a - .38) < .09 + .33 * mass) & side & ~top
    foot = (np.abs(r - min(.89, 1.7*d["kick"])) < .245) & ~side & ~top & d["near"]
    expose(rgb, d["bars"], c["film"], (bellows * (.34 + mass*.62) +
           foot * (.24 + e.thump)) * drive * np.where(d["near"], 1., .42))
    clavicle = np.abs(r - (.91 - 1.45*d["snap"])) < .245
    expose(rgb, d["bars"], c["bone"], top * d["near"] * clavicle * (1 - .52 * hit) * np.exp(-2.35*d["snap"]) * (.29+.54*drive))
    # Upper side tick marks are cut from the off-beat hat.
    off = max(0., 1 - 4 * abs(f.audio.beat - .52))
    tick = np.abs(4*a - np.rint(4*a)) < .12
    expose(rgb, d["bars"], c["ray"], tick * side * top * e.air * (1.65*off))
    rgb *= glow * s.light * (.25 + .75*open_up) * (1. + .18*first - .12*hit)

    # A pitch-selected vertebra and a widening bite at the front of the jaw.
    note = np.abs(u - d["pitch"])
    hot = np.where(right == bool(d["n"] % 2), 1., .55 + .4*split)
    power = max(hit, h.level*.81) * glow * s.hero_light
    expose(rgb, d["p"], c["bone"], front * hot * (note < .064+.045*hit) * power * 1.3)
    teeth = (np.abs(a*5 - np.rint(a*5)) < .31) & (r < .26 + .7*d["pitch"])
    expose(rgb, d["bars"], c["bone"], top * ~side * d["near"] * teeth *
           (.16 * glow * s.hero_light + power))

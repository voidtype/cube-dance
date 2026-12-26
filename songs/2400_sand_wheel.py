"""A little fish makes a perfect circle. On a bed of pale sand one bright dot ploughs round the front of the frame and a
ridged wheel fans open behind it, spoke after spoke, cream on shadow, the bank climbing the posts ridge by ridge.
The drop lifts the whole wheel off the seabed, stands it upright to face the crowd and spins it in electric coral.
Kicks swell every spoke, claps turn them cream, the bass lights deep water at the back, and the tune sends the fish
darting against the turn. Later wheels split into two that turn against each other, wind into a spiral, or tumble."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Problems (Whenuknow Extended Mix) (feat. Olan)", "artist": "Mat Zo", "bpm": 128.0, "seconds": 301}
SWATCHES = {"cream": "#ffe2b0", "coral": "#ff1636", "peach": "#ff4a26", "deep": "#00617a", "fish": "#f4fff8"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    # once round the front face, 0 to 1: down the left post, along the floor, up the right one and back
    x, y = at.x, at.y
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / big, y / big
    per = np.where(u <= -0.999, (1 - v) / 2, np.where(v <= -0.999, 1 + (u + 1) / 2,
                   np.where(u >= 0.999, 2 + (v + 1) / 2, 3 + (1 - u) / 2))) / 4
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "per": per.astype(np.float32), "xyz": cube.xyz.astype(np.float32),
            "front": np.flatnonzero(at.z > 0.7), "dim": np.where(at.z > 0.7, 1.0, 0.55).astype(np.float32),
            "tilt": 0.0, "spin": 0.0, "twist": 0.0, "roll": 0.0, "split": 0.0, "spokes": 8, "fish": 0.0, "dart": 0.0,
            "fan": 0.15, "clap": 0.0, "clapped": 9.0, "kick": 0.0, "coral": 0.0, "flow": 0.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st.update(tilt=0.0, twist=0.0, split=0.0, roll=0.0, coral=0.0, fan=0.15, kick=0.0, clap=0.0, dart=0.0)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    ease = lambda now, to, slow: float(now + (to - now) * (1 - math.exp(-beats / slow)))
    hush = float(np.clip((s.togo - 0.6) / 14, 0, 1)) if s.togo < 90 else 1.0
    up = storm > 0.5 and drive > 0.3
    scene = s.scene % 4 if up else 0

    if ear.beat:
        st["kick"] = 1.0
    st["kick"] *= math.exp(-beats / 0.32)
    st["clapped"] += beats
    if ear.snap and st["clapped"] > 1.6:
        st["clapped"], st["clap"] = 0.0, 1.0
    st["clap"] *= math.exp(-beats / 0.4)
    if h.note:
        st["dart"] = 1.0
    st["dart"] *= math.exp(-beats / 0.45)
    kick = st["kick"] * drive

    # --- lying on the seabed, half raised on the groove, bolt upright in the chorus ---
    st["tilt"] = ease(st["tilt"], 1.0 if up else 0.42 if drive > 0.5 else 0.0, 0.4 if s.since < 6 else 2.5)
    st["coral"] = ease(st["coral"], 1.0 if up else 0.0, 0.2 if up else 3.0)
    st["split"] = ease(st["split"], 1.0 if scene == 1 else 0.0, 0.5)
    st["twist"] = ease(st["twist"], (0.0, 0.0, 1.6, 0.5)[scene], 1.0)
    st["roll"] = st["roll"] + way * beats * 0.125 if scene == 3 else ease(st["roll"], round(st["roll"]), 1.0)
    if s.drop or not up:
        st["spokes"] = 10 if s.drops % 2 else 6
    if up:
        fan = 1.0
    elif s.togo < 90 and s.togo < 16:
        fan = 0.2 + 0.8 * hush
    else:
        fan = 0.30 + 0.70 * (ear.beats % 32) / 28 if drive > 0.4 else 0.35 + 0.45 * h.held
    st["fan"] = ease(st["fan"], min(fan, 1.0), 0.15 if up else 0.6)
    st["spin"] += way * beats * (0.030 + 0.045 * storm + 0.05 * kick) * TAU / 2 * (1 if up else 0.5)
    st["flow"] += way * beats * (0.10 + 0.25 * storm + 0.5 * kick)

    p = turned(st["xyz"], yaw=0.0 if scene != 3 else st["roll"] * TAU / 2, pitch=st["tilt"] * np.pi / 2) / 1.3
    ang = np.arctan2(p[:, 2], p[:, 0])
    r, deep = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    n = st["spokes"]
    back = np.where(deep < 0, 1.0, 0.0)
    spin = st["spin"] * (1 - 2 * back * st["split"])
    turn = n * (ang + spin) / TAU + st["twist"] * (deep + 1.6 * r)
    ridge = 0.0
    if st["coral"] < 0.5:  # in the sand each ridge is half a step on from the last. Standing up, the spokes run clean through.
        ridge = np.floor(1.9 * r + 1.9 * deep * (1 - st["coral"]) - st["flow"]).astype(int) % 2
    saw = np.abs((turn + 0.5 * ridge) % 1.0 - 0.5) * 2  # 0 in the middle of a spoke
    duty = (0.25 + 0.06 * st["coral"] + 0.16 * kick + 0.05 * ear.rumble) * (0.22 + 0.78 * hush) * (0.75 + 0.25 * storm)
    spoke = np.clip((duty - saw) * 9 + 0.5, 0, 1)
    # the wheel fans open from the side the crowd is on, and the bank climbs as it does
    open_ = 1.0
    if st["tilt"] < 0.7:
        toward = np.abs((ang - np.pi / 2 + np.pi) % TAU - np.pi) / np.pi
        open_ = np.clip((st["fan"] * 1.02 - toward) * 30, 0, 1)
    flat = 1 - st["coral"]
    if flat > 0.02:
        bank = np.clip((-0.72 + 1.5 * st["fan"] * (0.45 + 0.55 * drive) - at.y) * 14, 0, 1)
        open_ = open_ * (1 - flat * (1 - bank))
    wheel = spoke * open_ * st["dim"] * alive

    which = (np.floor(turn + 0.5 * ridge + 0.5).astype(int) % 2).astype(np.float32)
    warm = c["coral"] + (c["peach"] - c["coral"]) * (which * 0.8)[:, None]
    if s.drops >= 3:
        warm = c["coral"] + (c["cream"] * 0.8 - c["coral"]) * which[:, None]
    mix = st["coral"] * (1 - 0.6 * st["clap"])
    tone = c["cream"] * 0.72 * (1 - mix) + warm * mix
    rgb += tone * (wheel * (0.66 + 0.40 * kick + 0.15 * storm))[:, None]
    # deep water: the bass fills the shadow between the spokes, from the back
    water = np.clip((ear.rumble * 0.6 - 1.0 - at.z) * 8, 0, 1) * (1 - spoke) * hush
    rgb += c["deep"] * (water * (0.10 + 0.40 * ear.rumble) * alive * (0.4 + 0.6 * drive))[:, None]
    rgb *= s.light

    # --- the fish, always at the front ---
    st["fish"] = (st["fish"] + way * beats * (0.045 + 0.16 * st["dart"] + 0.02 * storm)) % 1.0
    idx = st["front"]
    per = st["per"][idx]
    long = float(0.03 + 0.015 * h.level if up else 0.13 + 0.08 * h.level)
    for k in range(2 if up or drive > 0.5 else 1):
        head = st["fish"] if k == 0 else (1 - st["fish"] + 0.75) % 1.0
        gone = (head - per if k == 0 else per - head) % 1.0
        wake = np.clip(1 - gone / long, 0, 1) * 0.5
        dot = np.clip((0.018 + 0.010 * st["dart"] - np.minimum(gone, 1 - gone)) * 90, 0, 1)
        rgb[idx] *= (1 - 0.85 * np.clip(3 * wake + dot, 0, 1))[:, None]
        rgb[idx] += (c["fish"] * (dot * 1.1)[:, None] + c["cream"] * wake[:, None]) * (alive * s.hero_light * (1 - 0.35 * k))

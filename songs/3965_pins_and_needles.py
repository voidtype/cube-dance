"""An arm that's been slept on. The front left post is the arm: dead grey, not a flicker, while a slow plum
pulse goes round the rest of the frame. Then a prickle, one hot speck by the wrist, then five, then a fizzing
crowd climbing past the elbow, always worst just behind the front line, and over the shoulder onto the top edge.

The drop is trying to use it. The bass is the muscle: it fills the arm with solid magenta, higher as the
sound opens. Every kick jerks it awake, every snare slaps the floor edge and the slap runs along the front and
sprays needles up the other posts. Every eight bars it's worse: slaps, then the good arm hitting back,
then herds of needles marching up all four posts, then the whole front shaking in blocks.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "3340766_Must Be The Feeling_(Kill The Noise Remix)", "artist": "", "bpm": 140.0, "seconds": 265}
SWATCHES = {"plum": "#5a0a5e", "dead": "#8a8f96", "nerve": "#ff0a78", "pin": "#fff2f8", "bruise": "#5b18ff"}


def setup(cube):
    g = Place(cube)
    left, front = g.x < -0.74, g.z > 0.74
    upright = np.abs(g.x) > 0.74
    # How far from the hand, in edges, going along the frame: up the arm, or along the floor
    hand = np.array([-1.3, -1.3, 1.3], np.float32)
    far = np.abs(cube.xyz - hand).sum(axis=1) / 2.6
    # Needles are blunt dashes a few lights long, each with a number of its own
    pin = np.empty(cube.n, np.float32)
    for part in cube.runs:
        size = part.stop - part.start
        pin[part] = np.repeat(cube.rng.random(size // 4 + 1), 4)[:size]
    post = upright & (np.abs(g.z) > 0.74)
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": g, "far": far.astype(np.float32), "pin": pin,
        "arm": (left & front).astype(np.float32), "good": (~left & upright & front).astype(np.float32),
        "front": front.astype(np.float32), "post": post.astype(np.float32),
        "rest": (~(left & front)).astype(np.float32), "flat": (front & ~upright).astype(np.float32),
        "bend": np.abs(cube.xyz - np.array([1.3, -1.3, 1.3], np.float32)).sum(axis=1).astype(np.float32) / 2.6,
        "climb": 0.0, "tick": 0, "clock": 0.0, "slap": 9.0, "jerk": 0.0, "pulse": 0.0, "side": 0,
        "flesh": 0.0, "hits": 0, "march": 0.0, "burst": 0.0, "twitch": 0.0,
    }


def band(d, half):
    """1 inside a hard-sided stretch."""
    return np.clip(4 - 4 * np.abs(d) / half, 0, 1)


def render(f, rgb):
    S, c = f.state, f.colour
    h, g = S["hero"], S["at"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        S.update(climb=0.0, slap=9.0, jerk=0.0, flesh=0.0, burst=0.0, twitch=0.0)
    awake = float(np.clip(1.6 * s.drive - 0.25, 0, 1))      # the drums are in and the arm is being used
    awake *= min(1.0, max(0.0, (s.opened - 16) / 4))        # nobody wakes at once
    # Before the drums are back, one good thump still makes it twitch
    S["twitch"] *= math.exp(-beats / 1.5)
    if awake < 0.5 and s.opened > 16 and ear.kick and ear.rumble > 0.5 or s.drop:
        S["twitch"] = 1.0
    awake = max(awake, S["twitch"])
    asleep = 1 - awake
    if s.togo < 4:                                         # hold still before it goes
        awake *= s.togo / 4
    scene = s.scene % 4

    S["pulse"] += beats / 4
    S["march"] += beats / 2
    S["slap"] += beats
    S["jerk"] *= math.exp(-beats / 0.4)
    S["burst"] *= math.exp(-beats / 3.0)
    S["clock"] += beats * 4
    if S["clock"] >= 1:                                    # the needles move on every quarter beat
        S["clock"] %= 1.0
        S["tick"] += 1
    if s.drop:
        S["burst"], S["slap"], S["jerk"], S["side"] = 1.0, 0.0, 1.0, 0
    if ear.kick:
        S["jerk"] = 1.0
        S["hits"] += 1
    if ear.snap and S["slap"] > 0.7:
        S["slap"] = 0.0
        S["side"] = S["side"] ^ 1 if scene == 1 else 0
    # The prickle creeps up while it sleeps, and quicker with the hats
    S["climb"] = min(2.3, S["climb"] + beats * (0.02 + 0.05 * ear.air) * asleep * (alive > 0.3))
    if awake > 0.8:
        S["climb"] = max(0.25, S["climb"] - beats * 0.05)
    S["flesh"] += (float(h.level) - S["flesh"]) * (1 - math.exp(-f.dt / 0.03))

    far, up = S["far"], g.up
    fizz = (S["pin"] + S["tick"] * 0.61803) % 1.0           # a fresh set of needles every quarter beat

    # --- the body it hangs from: a slow plum pulse, two beats of blood going round -------------------------
    round_ = (g.around - S["pulse"] / 2 + 0.12 * g.y) % 0.5
    blood = np.where(round_ < 0.2, 0.42, 0.10) * S["rest"]
    plum = blood * (0.4 + 0.6 * asleep - 0.45 * min(1.0, s.calm / 16))   # it goes numb
    dead = S["arm"] * (0.24 * asleep)

    # --- asleep: the prickle -----------------------------------------------------------------------------
    pins = nerve = np.zeros_like(plum)
    if asleep > 0.02:
        line = S["climb"]
        behind = line - far
        worst = np.where(behind > 0, 0.05 + 0.5 * np.exp(-np.maximum(behind, 0) / 0.22), 0)
        many = worst * (0.35 + 0.65 * ear.air) * min(1.0, 0.25 + 1.2 * line) * S["front"]
        pins = (fizz < many) * np.float32(asleep)
        nerve = band(behind - 0.05, 0.07) * S["front"] * (0.5 * asleep)

    # --- awake: the muscle -------------------------------------------------------------------------------
    if awake > 0.02:
        # The bass fills the arm from the hand up, and past the shoulder along the top when it opens wide
        reach = (0.25 + 0.55 * S["flesh"] + 0.9 * float(h.pitch)) * (0.35 + 0.65 * S["flesh"])
        jump = 0.16 * S["jerk"]                             # a kick jolts it off the ground
        limb, other = S["arm"], S["good"]
        meat = (up < reach + jump) * (up > jump * 0.8) * limb
        over = S["flat"] * (up > 0.5) * (far - 1.0 < reach - 0.75)
        if scene == 1 or scene == 3:                        # the good arm pulls the other way, from the top
            meat = meat + (up > 1 - reach) * other
            over = over * 0
        ridges = 0.55 + 0.45 * ((up * 7 - S["march"] * 4) % 1.0 < 0.6)
        muscle = (meat * ridges + over) * (0.55 + 0.45 * S["flesh"])
        nerve = nerve + muscle * awake
        pins = pins + S["jerk"] * awake * 0.85 * limb * band(up - (reach + jump), 0.07)

        # The slap: out from the hand along the floor, then up the other posts as needles
        path = S["bend"] if S["side"] else far
        t = 2.4 * S["slap"]
        if t < 4:
            front_ = band(path - t, 0.24) * (up < 0.2) * max(0.0, 1 - 0.3 * t)
            hit = (path < 0.32) * max(0.0, 1 - 1.7 * S["slap"])
            pins = pins + (front_ + hit) * awake
            spray = (path < t) * (path > t - 1.2) * (up > 0.12) * S["post"] * (1 - 0.6 * limb)
            pins = pins + spray * (fizz < 0.42) * awake * max(0.0, 1 - 0.22 * t)
        bruise = np.zeros_like(plum)
        if scene == 2:                                      # herds of needles marching up every post
            herd = (up * 1.5 - S["march"] + 0.25 * (g.x > 0)) % 1.0
            nerve = nerve + S["post"] * (herd > 0.72) * (0.6 * awake)
            pins = pins + S["post"] * (herd > 0.4) * (fizz < 0.9 * (herd - 0.4)) * awake
        elif scene == 3:                                    # shaking: blocks of the whole front, left and right
            shift = 0.5 * (S["tick"] // 2 % 2)
            shake = ((g.x * 2.5 + shift) % 1.0 < 0.5) * S["flat"]
            nerve = nerve + shake * (0.65 * awake * (0.4 + 0.6 * S["flesh"]))
        else:                                               # a bruise under the skin of the top and floor edges
            bruise = S["flat"] * band((up > 0.5) * 1.0 - (S["hits"] % 2), 0.4) * (0.35 + 0.55 * S["jerk"])
        bruise = bruise + (1 - S["front"]) * (((far * 3 - S["march"] * 2) % 1.0) < 0.3) * (0.25 + 0.6 * ear.rumble)
        bruise = bruise * awake
        if S["burst"] > 0.05:                               # the first bars after the drop fizz everywhere
            pins = pins + (fizz < 0.3 * S["burst"]) * awake
    else:
        bruise = np.zeros_like(plum)

    light, last = alive * s.light, alive * s.hero_light
    layers = np.stack((plum, dead, bruise, nerve, np.minimum(pins, 1.2)), 1).astype(np.float32)
    rgb += layers @ np.stack((c["plum"] * light, c["dead"] * light, c["bruise"] * light,
                              c["nerve"] * last, c["pin"] * last)).astype(np.float32)

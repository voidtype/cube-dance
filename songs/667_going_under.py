"""Going under. Hard green blocks live on the frame, and one flat sour line sinks through them from the
ceiling to the floor, wriggling with the acid. Whatever it passes goes dead, and the blocks below run away
from it, a step for every squelch. When it swells the line is thrown back up to the lid. When the record jumps up a gear the line falls out through the floor and
comes straight back in at the top, white and screaming: now it plunges every two bars, jerked down by each
kick, first level, then tipped over, then torn in two halves that fall in turn.
"""
from collections import deque

import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "01 Lower State Of Consciousness (Original Munich Version)", "artist": "", "bpm": 120.85, "seconds": 344}
SWATCHES = {"sour": "#a8ff00", "murk": "#007a35", "scream": "#f6ffe4", "deep": "#003a2c"}


def setup(cube):
    at = Place(cube)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = flat.argmin(axis=1)
    upright = axis == 1
    along = np.where(axis == 0, at.x, at.z)
    flow = np.where(upright, (1 - at.y) * 3.0, 6 + (1 - np.abs(along)) * 3.0)  # down a post, then in to the middle
    return {
        "hero": Hero("stab", 180, 1900), "score": Score(fade=False), "at": at,
        "flow": flow.astype(np.float32),
        "near": np.where(at.z > 0.8, 1.0, 0.50).astype(np.float32),
        "floor": (at.y < -0.85),
        "sunk": 0.0, "base": 1.1, "falls": 0, "march": 0.0, "marching": 0.0, "phase": 0.0,
        "fast": 0.0, "slow": 0.0, "peak": 1e-3, "ref": 0.0, "mid": 0.0, "heard": 0.0, "age": 0.0,
        "quick": 0.0, "bar": 0.0, "held": 0.0, "lifted": 99.0, "struck": 9.0, "past": deque(), "flash": 9.0, "surge": 0.0,
        "lid": (at.y > 0.85) & (at.z > 0.8),
        "wild": 0.0, "wilder": False, "since": 99.0, "out": 0.0, "drops": 0,
    }


def gear(f, s, st, beats):
    """The record has no breakdowns to speak of, only gears. Hear it change up, on the hit that does it.

    ``quick`` is the last eighth of a second and ``bar`` about half a beat. They are held against the
    quietest and the loudest of the last eight beats, so a jump shows on its first kick.
    """
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    dt = f.dt
    if dt <= 0:
        return min(1.0, st["mid"] / st["peak"])
    st["age"] += dt
    for name, slow in (("quick", 0.12), ("bar", 0.30), ("fast", 0.33), ("mid", 2.0), ("slow", 5.0)):
        slow = min(slow, 0.05 + 0.5 * st["age"])  # a plain average until it has heard enough
        st[name] += (loud - st[name]) * (1 - np.exp(-dt / slow))
    st["peak"] = max(st["mid"], st["peak"] * np.exp(-dt / 400), 1e-3)
    st["since"] += beats
    st["heard"] += beats
    st["lifted"] += beats
    st["struck"] = 0.0 if s.ear.beat or s.ear.kick else st["struck"] + dt
    st["past"].append((st["heard"], st["quick"], st["bar"]))
    while st["past"][0][0] < st["heard"] - 8.3:
        st["past"].popleft()
    before = [p for p in st["past"] if p[0] < st["heard"] - 0.30]
    jump = rise = False
    if before and st["heard"] > 8:
        top, low = max(p[1] for p in before), min(p[2] for p in before)
        jump = (st["quick"] > 1.4 * max(low, 0.4 * st["slow"]) and st["quick"] > 1.12 * top
                and st["quick"] > 1.15 * st["slow"] and st["struck"] < 0.15)
        rise = st["bar"] > 1.3 * low > 0.06 and st["bar"] > 1.13 * st["slow"]
    st["held"] = st["held"] + beats if st["fast"] > 1.3 * st["slow"] else 0.0  # or it climbed there
    if (s.drop and st["since"] > 8) or st["heard"] > 16 and st["since"] > 24 and (jump or st["held"] > 2):
        st.update(since=0.0, wilder=True, ref=st["fast"], sunk=0.0, falls=0, out=1.0, base=1.0, flash=0.0, surge=1.0)
        st["drops"] += 1
    elif rise and not st["wilder"] and st["heard"] > 16 and st["since"] > 24 and st["lifted"] > 32:
        # only a lift: the line is thrown back to the top, white, but it doesn't run wild
        st.update(lifted=0.0, sunk=0.0, out=0.6, base=1.0, flash=0.0, surge=1.0)
    if st["wilder"]:
        st["ref"] = max(st["ref"], st["fast"])
        if 1 < st["since"] < 8 and st["bar"] < 0.55 * st["ref"]:
            st["wilder"], st["since"] = False, 23.0  # one loud hit and nothing behind it
        elif st["since"] > 12 and st["mid"] < 0.68 * st["ref"]:
            st["wilder"], st["sunk"] = False, 0.25
    goal = float(st["wilder"])
    st["wild"] += (goal - st["wild"]) * (1 - np.exp(-dt / (0.02 if goal else 0.5)))
    st["flash"] += beats
    st["surge"] *= np.exp(-beats / 8)
    return min(1.0, st["mid"] / st["peak"])


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    if f.discontinuity:
        st["past"].clear()
        st.update(quick=0.0, bar=0.0, held=0.0, lifted=99.0, flash=9.0, surge=0.0, fast=0.0, slow=0.0, mid=0.0, heard=0.0, age=0.0, wilder=False, wild=0.0, since=99.0, out=0.0, sunk=0.0)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    weight = gear(f, s, st, beats)
    wild, alive = max(st["wild"], 0.8 * st["surge"]), min(1.0, 5 * f.energy)
    way = 0 if f.freeze else 1

    # The line sinks: eight bars to go under, two when it screams
    st["sunk"] += way * beats / (8.0 if st["wilder"] else 32.0)
    if st["sunk"] >= 1:
        st["sunk"] -= 1
        st["falls"] += 1
        st["base"] = 1.1  # out through the floor, in at the top
    sunk = st["sunk"]
    if st["wilder"]:  # jerked down a notch by each beat
        notch = sunk * 8
        sunk = (np.floor(notch) + min(1.0, 2.5 * (notch % 1))) / 8
    goal = 1.02 - 1.95 * sunk
    st["base"] += (goal - st["base"]) * (1 - np.exp(-f.dt / 0.06))
    st["phase"] += way * f.dt * (0.15 + 0.7 * h.level + 0.5 * wild)
    st["out"] *= np.exp(-beats / 1.6)

    # The acid bends it. Open squelches make it taller and tighter
    ripple = 4 + 4 * round(1 + 1.4 * h.pitch)
    bend = np.sin(TAU * (ripple / 4 * at.around + st["phase"]))
    line = st["base"] + (0.05 + (0.16 + 0.12 * wild) * h.level) * bend
    if wild > 0.3:
        act = (st["falls"] // 4 + st["drops"] - 1) % 3
        if act == 1:
            line = line + 0.55 * at.x * (1 if st["falls"] % 2 else -1)
        elif act == 2:  # torn: the right half is half a fall behind
            other = 1.02 - 1.95 * ((sunk + 0.5) % 1)
            line = np.where(at.x > 0, line - st["base"] + other, line)
    under = line - at.y  # above nought is still alive
    living = np.clip(under * 14, 0, 1)

    # Blocks that run from it, a step a note
    if h.note or ear.beat:
        st["march"] += way
    st["marching"] += (st["march"] - st["marching"]) * (1 - np.exp(-f.dt / 0.035))
    lane = (st["flow"] - st["marching"] * 0.5) % 2.0
    block = np.clip((0.84 - lane) * 12, 0, 1) * np.clip(lane * 12, 0, 1)
    hit = ear.thump
    power = 0.40 + 0.60 * weight**2
    body = c["murk"] + (c["sour"] - c["murk"]) * (min(1.0, 0.15 + 0.5 * hit + 0.4 * wild))
    rgb += body * (block * living * st["near"] * (0.48 + 0.40 * hit + 0.25 * wild) * power)[:, None]
    rgb += c["deep"] * (living * st["near"] * (0.28 + 0.12 * ear.rumble) * power)[:, None]
    # The kick shoves the floor, so there's always something left down there to drown
    rgb += c["sour"] * (st["floor"] * st["near"] * hit * 0.45 * power)[:, None]

    # The line, last and brightest, with the light it drags down behind it
    tone = c["sour"] + (c["scream"] - c["sour"]) * wild
    thick = 0.075 + 0.05 * h.level + 0.10 * ear.crack + 0.12 * wild
    edge = np.clip((thick - np.abs(under)) * 16, 0, 1)
    glare = np.clip(1 - under / (0.35 + 0.35 * wild), 0, 1) * living
    rgb *= (1 - 0.9 * edge)[:, None]
    rgb += tone * ((edge * (0.75 + 0.45 * h.level) + glare**1.5 * (0.18 + 0.45 * h.level) * (0.7 + 0.5 * wild)) * st["near"] ** 0.5)[:, None]
    # Where it went out through the floor
    if st["out"] > 0.02:
        rgb += c["scream"] * (st["floor"] * st["near"] * st["out"])[:, None]
    # A change of gear hits the lid: the top front rail and both its corners, white for a beat
    if st["flash"] < 2:
        lid = float(np.clip(2 - st["flash"], 0, 1))
        rgb *= (1 - lid * st["lid"])[:, None]
        rgb += c["scream"] * (lid * st["lid"])[:, None]
    rgb *= alive

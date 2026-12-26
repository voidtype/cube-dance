"""A railway station clock, and the front of the cube is its white face.

The red paddle hand sweeps round smoothly, stops dead at the top and waits a breath too long.
Only then does the black minute bar jump, with a clunk, and it takes a white stroke off the dial with it.
The waits get longer every time, until the front is dark but for the red hand and one dim minute.
The drop never lets go on time: all twelve bars slam on at once as solid white blocks, the hand runs
backwards a whole post or rail at a time, every kick knocks the ring of bars on a notch, every snare fattens them and the bass pushes
amber down the four rails behind the dial. Every eight bars the clock breaks another way:
a hand running backwards, two hands like scissors, minutes eaten one by one, then a dial torn in half.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Clock Ticks", "artist": "Dub Phizix", "bpm": 170, "seconds": 345}
SWATCHES = {"dial": "#dfe9ff", "hand": "#ff1208", "lamp": "#ff8a1a"}


def setup(cube):
    at = Place(cube)
    # Round the dial, clockwise from the top as the crowd sees it, 0 to 1
    phi = (np.arctan2(at.x, at.y) / (2 * np.pi) % 1.0).astype(np.float32)
    front = at.z > 0.78
    back = at.z < -0.78
    return {"hero": Hero("drums"), "score": Score(fade=False), "phi": phi, "front": front, "back": back,
            "rail": ~front & ~back, "deep": ((1 - at.z) / 2).astype(np.float32),
            "side": np.where(at.x >= 0, 1.0, -1.0).astype(np.float32),
            "hand": 0.0, "wait": 0.0, "longer": 2.0, "minute": 0, "clunk": 0.0, "live": 0.0, "beats": 0.0,
            "since": 99.0, "rest": 99.0, "notch": 0.0, "goal": 0.0, "fat": 0.0, "push": 1.2, "knock": 0.0, "bass": 0.0, "run": 0.0,
            "heavy": 0.0, "most": 0.36, "gone": 0, "left": 12.0, "dropped": False, "turn": 0.0, "to": 0.0}


def weigh(f, st):
    """How heavy the low end is, against the heaviest heard. The sleepy intro is a fifth of the drop."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return st["score"].drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["heavy"] += (now - st["heavy"]) * (1 - np.exp(-f.dt / (0.12 if now > st["heavy"] else 0.6)))
    st["most"] = max(0.36, st["heavy"], st["most"] * np.exp(-f.dt / 300))
    return st["heavy"] / st["most"]


def away(a, b):
    """How far apart two places on the dial are, in turns."""
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def block(gap, half, soft=0.006):
    return np.clip((half - gap) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, dt = s.ear, f.dt
    if f.discontinuity:
        st.update(hand=0.0, wait=0.0, longer=2.0, gone=0, left=12.0, dropped=False, clunk=0.0, live=0.0, beats=0.0, since=99.0, rest=99.0)
    span = s.span / 2 if s.span > 0.5 else s.span  # it's often heard at half speed
    step = dt / span
    alive = min(1.0, 4 * f.energy)
    phi, front, back, rail, deep = st["phi"], st["front"], st["back"], st["rail"], st["deep"]

    weight = weigh(f, st)
    loud = weight > (0.33 if st["rest"] < 0.01 else 0.5)
    if loud and st["rest"] > 12:
        st["since"], st["beats"] = 0.0, 0.0
        st["gone"], st["longer"], st["dropped"] = 0, 2.0, True
        st["turn"] = st["to"] = 0.0
    st["rest"] = 0.0 if loud else st["rest"] + step
    # Strokes still on the dial. Before the drop each jump takes one, in a breakdown they go every five beats
    keep = 12 - (min(11, st["rest"] // 5) if st["dropped"] else st["gone"])
    st["left"] += (max(1, keep) - st["left"]) * (1 - np.exp(-step / 0.5))
    st["since"] += step
    st["live"] += (loud - st["live"]) * (1 - np.exp(-step / (0.12 if loud else 1.5)))
    live = st["live"]
    if loud:
        st["beats"] += step

    st["clunk"] *= np.exp(-step / 0.9)
    st["fat"] = 1.0 if ear.snap else st["fat"] * np.exp(-step / 0.7)
    st["knock"] = 1.0 if ear.kick else st["knock"] * np.exp(-step / 0.8)
    st["push"] = 0.0 if ear.kick else min(1.2, st["push"] + step / 1.3)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-step / 0.25))

    # --- on time: the hand sweeps, stops, waits, and the minute jumps ------------------
    if live < 0.98:
        quiet = 1 - live
        if st["wait"] <= 0:
            st["hand"] += step / 14
            if st["hand"] >= 1.0:
                st["hand"], st["wait"] = 0.0, st["longer"]
                st["longer"] = min(8.0, st["longer"] + 1.0)
        else:
            st["wait"] -= step
            # The jump waits for something to be heard, but not for ever
            if st["wait"] <= 0 and not (ear.beat or ear.kick or ear.snap) and st["wait"] > -2:
                st["wait"] = 1e-4 if st["wait"] > -step else st["wait"]
            if st["wait"] <= 0:
                st["minute"] = (st["minute"] + 1) % 12
                st["clunk"] = 1.0
                st["gone"] = min(11, st["gone"] + 1)
        held = st["wait"] > 0
        bar = block(away(phi, st["minute"] / 12), 0.055)
        quarter = block(np.abs((phi * 12 + 0.5) % 1.0 - 0.5) / 12, 0.024)
        # They go out one by one from the hour before the minute bar, and the last one is dim
        left = st["left"]
        nth = np.floor((phi * 12 + 0.5 - st["minute"] - 1) % 12)
        there = np.clip(left - nth, 0, 1)
        dial = there * quarter * ((0.22 + 0.30 * min(1.0, (left - 1) / 5)) * (0.55 if held else 1.0) + 0.6 * st["clunk"])
        rgb += c["dial"] * (dial * (1 - bar) * front * quiet * alive)[:, None]
        # The minute bar's shadow is thrown back through the cube as it lands
        rgb += c["lamp"] * (bar * ~front * (0.2 + 0.8 * st["clunk"]) * (0.3 + 0.7 * left / 12) * quiet * alive)[:, None]
        # Minutes already lost stay lit in amber on the far side, and thud with the kick
        lost = (np.floor((st["minute"] - phi * 12 - 0.5) % 12) < st["gone"]) * block(np.abs(phi * 12 % 1.0 - 0.5), 0.3, 0.06)
        rgb += c["lamp"] * (lost * back * (0.16 + 0.35 * st["knock"]) * (0.4 + 0.6 * left / 12) * quiet * alive)[:, None]
        paddle = block(away(phi, st["hand"]), 0.052)
        tail = np.clip(1 - ((st["hand"] - phi) % 1.0) / 0.22, 0, 1) ** 2 * (not held)
        keep = 1 - paddle * front
        rgb *= keep[:, None]
        rgb += c["hand"] * ((paddle * (1.0 * front + 0.55 * rail + 0.3 * back) + 0.35 * tail * front) * quiet * alive)[:, None]

    if live < 0.01:
        return

    # --- never on time: the drop ------------------------------------------------------
    scene = int(st["beats"] // 32) % 4
    if ear.kick:
        st["goal"] += 0.5 if scene != 2 else 1.0
    st["notch"] += (st["goal"] - st["notch"]) * (1 - np.exp(-step / 0.13))
    st["run"] += step / (4.0 if scene != 3 else 2.0) + (0.04 if ear.kick else 0.0)
    way = st["side"] if scene == 3 else 1.0  # the torn dial: its halves slide past each other
    place = (phi * 12 - way * st["notch"]) % 1.0
    burst = np.exp(-st["since"] / 6)
    width = min(0.43, 0.24 + 0.17 * st["fat"] + 0.20 * burst)
    bars = block(np.abs(place - 0.5), width, 0.06)
    if scene == 2:  # minutes eaten one at a time, the wrong way round
        full = 1 - (st["beats"] / 8) % 1.0
        there = np.floor(phi * 12) / 12 < full
        bars = np.maximum(bars * 0.25, block(np.abs(phi * 12 % 1.0 - 0.5), 0.34, 0.06)) * there
    rgb += c["dial"] * (bars * front * (0.70 + 0.30 * st["knock"] + 0.3 * burst) * live)[:, None]
    # The same bars land on the back a moment later, in amber, and shoot through at the drop
    shot = np.clip((st["since"] * 1.4 - deep) * 8, 0, 1) * np.exp(-st["since"] / 2.5)
    rgb += c["lamp"] * (bars * back * 0.75 * st["fat"] * live)[:, None]
    rgb += c["dial"] * (bars * ~front * shot * live)[:, None]
    # Each kick sends a frame of amber back down the rails, as thick as the bass is loud
    push = block(np.abs(deep - 0.1 - 0.85 * st["push"]), 0.05 + 0.1 * st["bass"], 0.03) * rail
    rgb += c["lamp"] * (push * (0.45 + 0.55 * st["bass"]) * live)[:, None]

    # The red hand, backwards, cutting its own black gap in the dial
    back_to = -st["run"] % 1.0
    if ear.kick:  # a whole post or rail at a time, backwards
        st["to"] -= 0.25
    st["turn"] += (st["to"] - st["turn"]) * (1 - np.exp(-step / 0.15))
    if scene == 0:
        hands = [(st["turn"] % 1.0, 0.118)]
    elif scene == 1:  # scissors: they meet twice a turn
        hands = [(back_to, 0.075), (st["run"] % 1.0, 0.075)]
    elif scene == 2:
        hands = [((1 - (st["beats"] / 8) % 1.0) % 1.0, 0.085)]
    else:  # a hand with two ends
        hands = [(back_to, 0.075), ((back_to + 0.5) % 1.0, 0.075)]
    cut = np.zeros(len(phi), np.float32)
    red = np.zeros(len(phi), np.float32)
    for spot, half in hands:
        gap = away(phi, spot)
        cut = np.maximum(cut, block(gap, half + 0.035))
        red = np.maximum(red, block(gap, half))
        trail = np.clip(1 - ((phi - spot) % 1.0) / 0.2, 0, 1) if scene == 2 else 0.0
        red = np.maximum(red, 0.4 * trail)
    rgb *= (1 - cut * live)[:, None]
    rgb += c["hand"] * (red * (1.0 * front + 0.8 * rail + 0.55 * back) * live)[:, None]

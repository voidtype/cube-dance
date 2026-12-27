"""A Cossack squat dance in Moscow, done with nothing but height.

The dancer is a dark crimson mass crouched on the floor square, below knee height. On each
kick a scarlet boot shoots out along the front floor edge from the middle to one side and
round the corner, a gold cuff on its end, then the other boot goes the opposite way. The
stab lights gold folded arms just above the body. The drop is the leap: the whole band flies
to the ceiling trailing red, legs split flat along the top edges, hangs there, and lands
back in the squat. In the full parts it leaps every bar, then spins two long legs round
the floor and hops them, then splits into two dancers who take turns to jump. In a
breakdown it rises off its heels slowly, sinks again, and slides one boot at a time.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cirez D - Mokba", "artist": "", "bpm": 126, "seconds": 375}
SWATCHES = {"coat": "#8c0014", "boot": "#ff1c06", "gold": "#ff5020", "snow": "#ffe4d8"}


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    # How far along the leg a light is: out from the middle of the front, round the corner and back.
    # The back edge is a second dancer's front, so nobody behind sees an empty floor.
    leg = np.where(np.abs(z) > 0.95, np.abs(x), 1.3 + (1.15 - z))
    turn = np.arctan2(z, x) / (2 * np.pi) % 1.0
    return {"stab": Hero("stab", 300, 1400), "score": Score(), "y": np.array(cube.xyz01[:, 1], np.float32),
            "leg": leg.astype(np.float32), "right": np.where(z < -0.95, x < 0, x > 0), "turn": turn.astype(np.float32),
            "post": np.array(cube.posts), "lit": np.where(z > 0.9, 1.0, 0.6).astype(np.float32),
            "pos": 0.0, "side": 0, "boots": np.array([9.0, 9.0]), "out": np.zeros(2), "h": np.zeros(2), "lag": np.zeros(2),
            "land": 9.0, "up": False, "arms": 0.0, "clap": 0.0, "crouch": 0.0}


def leap(p):
    """Up fast, hang, down fast. 0 before and after."""
    return 1 - abs(2 * p - 1) ** 3.5 if 0 < p < 1 else 0.0


def render(f, rgb):
    st, c, y, dt = f.state, f.colour, f.state["y"], f.dt
    s = st["score"].follow(f, st["stab"])
    ear, beats, stab = s.ear, dt / s.span, st["stab"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["pos"], st["land"], st["up"] = 0.0, 9.0, False
        st["h"][:], st["lag"][:] = 0, 0

    # A smooth count of beats, pulled onto the ones that are heard. A drop is beat 0.
    st["pos"] += beats
    if s.drop:
        st["pos"] = 0.0
    elif ear.beat:
        st["pos"] += 0.6 * (round(st["pos"]) - st["pos"])
    pos = st["pos"]
    bar = pos % 4
    drive = s.drive
    full = drive > 0.55 and s.drops > 0
    hold = float(np.clip((8 - s.togo) / 7, 0, 1))
    act = (int(pos // 32) + max(0, s.drops - 1)) % 3

    # --- what the dancer does ------------------------------------------------------
    want = np.zeros(2)
    sweep = 0.0
    if s.since < 4.0:
        want[:] = leap(s.since / 4.0)
    elif hold > 0.02:
        want[:] = 0.0
    elif full and act == 0:  # two kicks and a leap, every bar
        want[:] = leap((bar - 2.0) / 2.0)
    elif full and act == 1:  # the spin, hopped on every other beat, and a leap to finish the phrase
        sweep = 1.0
        want[:] = 0.42 * leap(((pos + 0.5) % 2) / 1.0)
        if pos % 16 > 14:
            want[:], sweep = leap((pos % 16 - 14) / 2), 0.0
    elif full:  # two dancers take turns, then go together
        if pos % 16 < 12:
            want[0], want[1] = leap(bar / 2.0), leap((bar - 2) / 2.0)
        else:
            want[:] = leap((pos % 2) / 2.0)
    elif drive > 0.5:  # warming up: a low hop now and then
        want[:] = 0.5 * leap((pos % 8 - 6) / 2)
    else:  # up off the heels, slowly, and down again
        want[:] = (0.5 - 0.5 * np.cos(2 * np.pi * pos / 16)) * 0.62
    st["h"] += (want - st["h"]) * (1 - np.exp(-beats / 0.05))
    h = st["h"]
    st["lag"] += (h - st["lag"]) * (1 - np.exp(-beats / 0.30))
    high = float(h.max())
    st["land"] += beats
    if st["up"] and high < 0.12:
        st["up"], st["land"] = False, 0.0
    elif high > 0.6:
        st["up"] = True

    # --- kicks -----------------------------------------------------------------------
    st["boots"] += beats
    hit = ear.beat and drive > 0.5 or ear.kick and drive <= 0.5 and st["boots"].min() > 1.9
    if hit:
        st["side"] ^= 1
        st["boots"][st["side"]] = 0.0
    far = 2.45 if full else 1.75
    for k in range(2):
        t = st["boots"][k]
        shoot = np.clip(t / 0.12, 0, 1) * np.clip((1.05 - t) / 0.3, 0, 1) * far * (1 - hold)
        if drive <= 0.5:  # a slow slide
            shoot = max(0.0, np.sin(2 * np.pi * pos / 8 + np.pi * k)) * 1.5 * (1 - hold)
        out = max(shoot * (1 - 0.8 * sweep), 2.5 * np.clip(h[k] * 1.6 - 0.5, 0, 1))
        st["out"][k] = out

    right = st["right"]
    height = np.where(right, h[1], h[0]).astype(np.float32)
    d = y - 0.80 * height
    thick = 0.20 - 0.13 * hold
    band = (d > -0.002) & (d < thick)
    knee = (d > -0.002) & (d < thick + 0.12)
    show = st["lit"] * alive

    # The body
    rgb += c["coat"] * (band * show * (0.24 + (0.30 + 0.35 * full) * ear.thump * drive + 0.12 * ear.rumble))[:, None]
    # The red it leaves in the air
    lag = np.where(right, st["lag"][1], st["lag"][0]).astype(np.float32) * 0.80
    low, top = np.minimum(lag, 0.80 * height), np.maximum(lag, 0.80 * height)
    if high > 0.03 or st["lag"].max() > 0.03:
        rgb += c["boot"] * ((y > low) * (y < top) * ~band * show * 0.7)[:, None]

    # Boots, with a gold cuff at the end of each
    leg = st["leg"]
    out = np.where(right, st["out"][1], st["out"][0]).astype(np.float32)
    boot = knee & (leg < out)
    cuff = boot & (leg > out - 0.26)
    if high > 0.7:  # legs split flat: a gold cuff on each front corner of the ceiling
        cuff |= boot & (height > 0.7) & (leg > 0.98) & (leg < 1.6)
    power = 0.55 + 0.45 * max(drive, high)
    rgb += c["boot"] * ((boot & ~cuff) * show * power)[:, None]
    rgb += (c["gold"] * 1.0 + c["snow"] * (0.35 * high)) * (cuff * show * power * 1.1)[:, None]

    # The spin: two long legs go round, so one crosses the front every two beats
    if sweep:
        gap = np.abs((2 * (st["turn"] + pos / 4)) % 1.0 - 0.5) * 2
        blade = (y < 0.28) & (gap < 0.52)
        toe = blade & (gap > 0.40)
        rgb += c["boot"] * (blade * show)[:, None] + c["gold"] * (toe * show * 0.8)[:, None]

    # Landing: the floor shakes up the posts
    if st["land"] < 1.2:
        t = st["land"]
        shake = np.abs(y - 0.22 - 0.55 * t) < 0.05
        rgb += c["gold"] * (shake * show * (1 - t / 1.2))[:, None]
        rgb += c["boot"] * ((y < 0.14) * show * np.exp(-t / 0.25) * 0.8)[:, None]
    rgb *= s.light

    # --- the stab: folded arms, and a clap of the cuffs ---------------------------------
    if stab.note:
        st["arms"] = 1.0
    st["arms"] = max(st["arms"] * np.exp(-beats / 0.45), 0.55 * stab.level * stab.on)
    if ear.snap:
        st["clap"] = 1.0
    st["clap"] *= np.exp(-beats / 0.25)
    if st["arms"] > 0.03:
        above = d - thick - 0.13
        arms = (above > 0) & (above < 0.13) & st["post"]
        # The front pair is folded, one arm over the other
        rgb += (c["gold"] * 0.95 + c["snow"] * 0.25) * (arms * st["lit"] * st["arms"] * alive * s.hero_light)[:, None]
    if st["clap"] > 0.03 and hold < 0.5:
        hands = (np.abs(d - thick - 0.38) < 0.035) & st["post"]
        rgb += c["snow"] * (hands * st["lit"] * st["clap"] * alive * s.light)[:, None]

"""It starts in the middle: a huge trunk already hangs at forty-five degrees across the cube, stopped in
mid-fall. While the beat builds, time runs backwards. Notch by notch the tree stands itself up at the back
of the frame, then a pale wedge is cut in its foot, a chip flying off on every beat. The drop picks up the
frame it opened on: forty-five degrees, and now it goes. It hits the floor, dust jumps up the posts, and
daylight falls through the gap where it stood. Slanting shafts of sun move over the log, which rolls, is
sawn into rounds, and has green shoots come up round it. When the beat goes the trunk is pulled back up and
hangs there again among still chips, and when it comes back the tree falls the other way.
Each stab of the riff splits the wood: the trunk's edges flare and a crack runs up it. Later it lights a shaft."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "01-01 (2 - 16 - 44kHz) In Media Res", "artist": "", "bpm": 124, "seconds": 251}
SWATCHES = {"bark": "#a34a12", "wood": "#ffc878", "sky": "#9fdcff", "sun": "#ffe28a", "shoot": "#59d62c"}
KNOBS = {"bark": Knob(1.0, 0.2, 1.6), "daylight": Knob(1.0, 0, 1.5)}
PADS = {"timber": Pad("fire", "wood"), "freeze": Pad("hold", "sky")}
HALF = np.pi / 4
LAND = 1.4       # beats from the drop until it hits the floor
CUT = -0.62      # how high the wedge is cut


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    rng = cube.rng
    post = np.minimum(np.abs(x), np.abs(z)) > 0.95
    still = []                                       # chips that hang in the air while time is stopped
    for a, b, on in zip(rng.uniform(-1.3, 1.3, 16), rng.uniform(-1.2, 1.2, 16), rng.integers(0, 4, 16)):
        if on < 2:                                   # on a post
            spot = post & (np.abs(y - b) < 0.05) & (x * (1 if on else -1) > 0) & (z * a > 0)
        else:                                        # on a rail across the top or the floor
            spot = (np.abs(x - a) < 0.05) & (y * (1 if on == 2 else -1) > 0.95) & (z * b > 0.95)
        still.append(np.flatnonzero(spot))
    return {"hero": Hero("stab", 260, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "grain": rng.random(cube.n).astype(np.float32), "post": post, "still": still,
            "mode": "back", "angle": HALF, "since": 99.0, "way": 1, "held": 0, "notch": 0.0, "cut": 0.0, "crack": 9.0,
            "flare": 0.0, "place": 0.0, "chips": [], "shaft": 0, "lights": np.zeros(5), "roll": 0.0,
            "drift": 0.0, "stood": 0.0, "fall": 0}


def fell(st):
    st.update(mode="down", since=0.0, stood=0.0, fall=st["fall"] + 1)
    st["way"] = 1 if st["fall"] % 2 else -1


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    go = 0 if f.freeze else 1
    if f.discontinuity:
        st["chips"].clear()
        st.update(mode="back", angle=HALF, held=0, notch=0.0, cut=0.0, since=99.0, way=1, fall=0, crack=9.0)
    drums = s.drive > 0.45

    # --- the story -----------------------------------------------------------------
    st["since"] += beats
    if s.drop or f.pad["timber"].pressed:
        fell(st)
    elif st["mode"] == "hang" and ear.beat and drums and st["stood"] > 1.2:
        fell(st)                                     # the beat is back, so it goes again
    elif st["mode"] == "down" and (s.calm > 5 and st["since"] > 24 or f.pad["freeze"].held):
        st.update(mode="hang", stood=0.0)
        st["way"] = 1 if (st["fall"] + 1) % 2 else -1
        st["angle"] = 2 * HALF
    st["stood"] = st["stood"] + beats if drums else 0.0
    if st["mode"] == "back":                         # time runs backwards, a notch a beat
        if ear.beat and drums:
            st["held"] += 1
            if st["held"] <= 8:                      # let the first picture sink in
                pass
            elif st["notch"] < 1:
                st["notch"] = min(1.0, st["notch"] + 1 / 56)
            else:
                st["cut"] = min(1.0, st["cut"] + 1 / 40)
                st["chips"] = st["chips"][-5:] + [[0.0, int(f.cube.rng.integers(4)), float(f.cube.rng.uniform(0.7, 1.2))]]
        goal = HALF * (1 - st["notch"])
        st["angle"] += (goal - st["angle"]) * (1 - np.exp(-beats / 0.10))
        angle = st["angle"]
    elif st["mode"] == "hang":                       # pulled back up, and stopped
        st["angle"] += (HALF - st["angle"]) * (1 - np.exp(-beats / 2.5))
        angle = st["angle"]
    else:
        t = st["since"]
        angle = HALF * (1 + min(1.0, t / LAND) ** 2.2)
        if t > LAND:
            angle -= 0.10 * abs(np.sin(4.5 * (t - LAND))) * np.exp(-(t - LAND) / 0.5)
        st["angle"] = angle
    st["crack"] += beats * 3.2
    st["flare"] *= np.exp(-beats / 0.5)
    st["lights"] *= np.exp(-beats / 0.9)
    down = st["mode"] == "down" and st["since"] > LAND
    if h.note:
        st["crack"], st["flare"], st["place"] = 0.0, 1.0, (st["place"] + 0.37) % 1.0
        st["shaft"] = (st["shaft"] + 2) % 5
        st["lights"][st["shaft"]] = 1.0
    shake = 0.012 * np.sin(40 * st["crack"]) * st["flare"] * (not down)

    # --- the trunk: a beam across the whole cube, hinged at the foot -----------------
    w = z * st["way"]
    dz, dy = w + 1.02, y + 1.3
    ca, sa = np.cos(angle + shake), np.sin(angle + shake)
    side, up = dz * ca - dy * sa, dz * sa + dy * ca
    thick = 0.50 - 0.035 * up
    body = np.clip((thick - np.abs(side)) / 0.02, 0, 1) * (up > -0.35) * (up < 3.6)
    if st["mode"] == "down" and st["since"] > 8:     # sunk into the floor, where it lies
        body = body * (y < -0.95)
    st["roll"] += beats * go * (0.10 if down else 0.0)
    groove = (x * 1.7 + side * 2.3 + 0.16 * np.sin(5 * up) + st["roll"]) % 1.0 < 0.70
    flaky = (st["grain"] < 0.9)
    falling = st["mode"] == "down" and st["since"] < LAND + 0.3
    if falling:                                      # the instant it goes, the whole thing shows
        groove = np.maximum(groove, 0.75)
    power = (1.35 if falling else 0.78) * k["bark"] * (0.75 + 0.35 * ear.thump * s.drive)
    after = down and st["since"] > 8
    if after:
        groove = groove * ((x * 1.7 + side * 2.3 + 0.16 * np.sin(5 * up) + st["roll"]) % 1.0 < 0.42)
    scene = s.scene % 3 if after else -1
    if after:
        power *= 0.55
        if scene == 1:                               # sawn into rounds that jump in turn
            part = np.floor((up + 0.4) / 0.42).astype(int)
            power = power * np.where((part + ear.beats) % 2 == 0, 1.5, 0.25)
    rgb += c["bark"] * (body * groove * flaky * power * alive)[:, None]

    # The wedge, cut in the side it will fall to
    if st["cut"] > 0 and st["mode"] == "back":
        deep = 0.42 + 0.44 * st["cut"]
        gash = np.clip((side - (thick - deep)) / 0.02, 0, 1) * (np.abs(y - CUT) < 0.10 + 0.26 * st["cut"] * np.clip((side + thick) / 0.9, 0, 1))
        gash = gash * body
        rgb *= (1 - gash)[:, None]
        rgb += c["wood"] * (gash * (0.55 + 0.45 * ear.thump) * alive)[:, None]
    for chip in st["chips"]:                         # chips fly off along the floor and away
        chip[0] += beats * go
        a, b = (1.16, 1.16) if chip[1] % 2 else (-1.16, 1.16)
        far = -0.6 + 2.0 * chip[0]
        high = CUT + chip[2] * 1.9 * chip[0] - 2.3 * chip[0] ** 2
        spot = (np.abs(x - a) < 0.25) * (np.abs(w - far) < 0.11) * (np.abs(y - max(high, -1.15)) < 0.20)
        rgb += c["wood"] * (spot * 1.1 * alive)[:, None]
    st["chips"] = [p for p in st["chips"] if p[0] < 1.4]

    # --- landing: dust, then daylight -------------------------------------------------
    if st["mode"] == "down" and st["since"] > LAND:
        t = st["since"] - LAND
        if t < 3.5:
            front = -1.0 + 1.5 * (1 - np.exp(-t / 0.5)) - 0.12 * t
            dust = (y < front) * (y > front - 0.75) * (st["grain"] < 0.55) * (1 - t / 3.5)
            rgb += c["wood"] * (dust * 0.8 * alive)[:, None]
        if t < 9:                                    # it pours down where the tree was
            gap = np.clip((0.44 - np.abs(w + 1.02)) / 0.02, 0, 1)
            lower = 1.4 - 3.4 * min(1.0, t / 0.8)
            upper = 1.4 - 2.8 * np.clip((t - 4) / 4, 0, 1)
            pour = gap * (y > lower) * (y < upper) * (y > -0.95)
            rgb += (c["sky"] * 0.8 + c["sun"] * 0.2) * (pour * 0.95 * k["daylight"] * alive)[:, None]
        # Shafts of sun, slanting the way the tree fell
        st["drift"] += beats * go * 0.012
        lean = 0.62 + 0.10 * np.sin(6.283 * st["drift"])
        across = w * np.cos(lean) + (y - 1.3) * np.sin(lean) + 0.30 * x * (scene == 2)
        come = np.clip((t - 1.0) / 2, 0, 1)
        for i in range(5):
            at = -1.75 + 0.62 * i + 0.25 * np.sin(6.283 * (st["drift"] * 2 + 0.2 * i))
            glow = st["lights"][i]
            beam = np.clip((0.10 + 0.08 * glow - np.abs(across - at)) / 0.02, 0, 1) * (y > -0.9)
            shade = c["sun"] * glow + c["sky"] * (1 - glow)
            rgb += shade * (beam * (0.30 + 0.9 * glow) * come * k["daylight"] * alive * s.hero_light)[:, None]
        if scene == 2:                               # green shoots, up the posts a bit each beat
            tall = -0.95 + 1.5 * np.clip((s.since % 32) / 28, 0, 1)
            rgb += c["shoot"] * (st["post"] * (y > -0.95) * (y < tall) * ((x * 7 + z * 11) % 1 < 0.3) * 0.75 * alive)[:, None]
            rgb += c["shoot"] * (st["post"] * (np.abs(y - tall) < 0.05) * 1.1 * alive)[:, None]

    # --- stopped in the air: chips that hang there, hardly turning ----------------------
    if st["mode"] == "hang" or st["mode"] == "back" and not drums and st["notch"] < 0.1:
        for n, spot in enumerate(st["still"]):
            rgb[spot] += c["wood"] * ((0.35 + 0.55 * (0.5 + 0.5 * np.sin(0.8 * f.t + 1.7 * n))) * alive)
    rgb *= s.light

    # --- the hero: the wood splits -------------------------------------------------------
    if not after:
        first = 1.0 if st["mode"] == "down" and st["since"] < LAND else 0.0
        rim = np.clip(1 - np.abs(np.abs(side) - thick + 0.06) / 0.07, 0, 1) * (body > 0)
        rgb += c["wood"] * (rim * (0.42 + 0.9 * max(st["flare"], 1.3 * first)) * alive * s.hero_light)[:, None]
        line = np.abs(side - 0.7 * thick * (2 * st["place"] - 1)) < 0.065
        run = np.clip((st["crack"] * 3.0 - up) * 8, 0, 1) * np.exp(-st["crack"] / 2.2)
        rgb += c["wood"] * (line * run * (body > 0) * 1.3 * alive * s.hero_light)[:, None]
    f.light("timber", c["wood"], 0.3 + 0.7 * st["flare"])

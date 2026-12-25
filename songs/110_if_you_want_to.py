"""A dimmer switch being teased. The cube's faces are the dial of a rotary dimmer: a hot pointer
runs clockwise round a square of truss from a pin at the bottom. Each sung syllable turns it up a
notch in dull tungsten amber, and just short of full it is snatched back to the pin.

Intro: one bare dial, then two on facing sides that turn opposite ways, then a cage: flat dials
top and bottom, and the post the pointer is passing burns solid, with the one across from it.
After the first chorus the dial has a lamp at each end of a beam: every syllable swells both globes until
they kiss white-hot in the middle, and they are snatched apart. After the second, only two posts are left,
with filaments that reach for each other from their ends and never touch. Then the lamps come back.
After the third, two dials on crossed shafts run down, still red.
Before a chorus the knob strains to its stop, falls back to the pin, and it goes dark.
The chorus gives. The knob goes past its stop and a hard-sided wedge is thrown open through the whole
cube, half of it white-hot; the heat drains back into the blade and leaves red, choked by each kick and let
out again. Each syllable throws a spark off the blade, round through the dark. The second time there are
two knobs on crossed shafts, and a narrow amber wedge cuts through the red, white-hot where they cross.
The third time one shaft is split down the middle, its halves wind against each other and both throw sparks.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "If You Want To - Remix", "artist": "Dimension", "bpm": 100, "seconds": 219}
SWATCHES = {"red": "#ff0010", "tungsten": "#ff6a10", "hot": "#ffd9a0", "coal": "#7a0c00"}
KNOBS = {"give": Knob(1.0, 0.4, 1.4), "tease": Knob(1.0, 0.3, 1.8)}
PADS = {"give in": Pad("hold", "red"), "snatch": Pad("fire", "tungsten")}


def setup(cube):
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    dial = []  # for each shaft: how far round clockwise from the bottom, and which end of the shaft
    for shaft, across, up in ((2, 0, 1), (0, 2, 1), (1, 0, 2)):
        turn = np.arctan2(-p[:, across], -p[:, up]) / (2 * np.pi) % 1.0
        dial.append((turn.astype(np.float32), p[:, shaft].astype(np.float32)))
    edges = [cube.route(a, b) for a, b in ((3, 7), (5, 7), (1, 3), (7, 6), (1, 5), (4, 6))]
    near = np.linalg.norm(cube.xyz[:, None] - np.asarray(cube.corner_xyz)[None], axis=2).astype(np.float32)
    foot = np.asarray(cube.corner_xyz)
    foot = np.sign(foot - foot.mean(axis=0))
    posts = [(p[:, 0] * k[0] > 0.80) & (p[:, 2] * k[2] > 0.80) for k in foot]  # the post through each corner
    turns = np.arctan2(-foot[:, 0], -foot[:, 2]) / (2 * np.pi) % 1.0  # and where the flat dial passes it
    return {"near": near, "posts": posts, "turns": turns, "shut": 0.0, "flare": 0.0, "rest": 0.0, "given": 0.0, "sparks": [9.0, 9.0, 9.0],
            "voice": Hero("voice", 300, 1200), "score": Score(), "dial": dial, "edges": edges,
            "turn": 0.0, "aim": 0.0, "snap": 0.0, "open": 0.0, "wind": 0.0, "wind_to": 0.0, "choke": 0.0,
            "pin": 0.0, "lip": 0.0, "acts": 0, "giving": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(turn=0.0, aim=0.0, snap=0.0, open=0.0, choke=0.0, acts=0, giving=False, rest=0.0, given=0.0,
                  sparks=[9.0, 9.0, 9.0], shut=0.0, flare=0.0)
    alive = min(1.0, 4 * f.energy)
    give = max(float(np.clip((s.storm - 0.55) / 0.25, 0, 1)), float(f.pad["give in"].held))
    st["rest"] = st["rest"] + beats if give < 0.5 else 0.0  # beats since the last chorus let go
    stage = 1 + (st["acts"] - 1) % 3 if st["acts"] else 0  # what the choruses so far have left behind
    calm = 1 - give if stage == 2 and st["rest"] < 31 else 0.0
    verse = (1 - give) * (1 - calm)

    # The tease: up a notch a syllable, never all the way, then snatched back
    st["snap"] = max(0.0, st["snap"] - beats)
    if h.note and st["snap"] <= 0:
        st["aim"] += 0.17 * f.knob["tease"]
        st["lip"] = 1.0
    st["lip"] *= np.exp(-beats / 0.5)
    straining = s.togo < 8  # up to the stop, then back to the pin for two dark beats
    hush = 1.0 if s.togo > 2 else 0.0
    st["shut"] = max(0.0, st["shut"] - beats)
    st["flare"] *= np.exp(-beats / 1.2)
    if f.pad["snatch"].pressed:
        st["shut"], st["flare"] = 0.9, 1.0
    if straining and st["shut"] <= 0:
        st["aim"] = max(st["aim"], 0.93 * (8 - s.togo) / 5) if hush else 0.0
    if st["aim"] > 0.9 and st["turn"] > 0.82 and not straining or f.pad["snatch"].pressed:
        st["aim"], st["snap"] = 0.0, 0.75
    st["aim"] = min(st["aim"], 0.93) * np.exp(-beats / (9.0 if h.on else 3.5))
    st["turn"] += (st["aim"] - st["turn"]) * (1 - np.exp(-beats / (0.12 if st["aim"] > st["turn"] else 0.22)))
    turn = st["turn"]
    st["pin"] = 1.0 if ear.beat else st["pin"] * np.exp(-beats / 0.3)

    # --- dials on the faces ---------------------------------------------------------------------
    power, tip_power = verse * alive, verse * alive * s.hero_light * (0.45 + 0.55 * max(h.level, st["lip"]))
    lamps = stage == 1 or stage == 2
    if verse > 0.01 and not lamps:
        scene = int(st["rest"] // 32) % 4
        if stage == 0:
            dials = (((0, 1),), ((1, 1), (1, -1)), ((2, 1), (2, -1)), ((0, -1), (1, -1)))[scene]
        else:  # running down: two crossed, then one
            dials = [(1, 1), (0, 1)] if st["rest"] < 32 else [(0, 1)]
        warm = c["tungsten"] if stage == 0 else c["red"]
        for shaft, end in dials:
            u, along = st["dial"][shaft]
            u = u if end > 0 or shaft == 2 else 1 - u  # the cage turns as one
            face = along * end > 0.80
            far = 0.07 + 0.86 * turn
            trail = face & (u > 0.07) & (u < far) & (u * 24 % 1.0 < 0.55)  # notches already passed
            tip = face * np.clip(2.5 - np.abs(u - far) / 0.018, 0, 1)
            pin = face & (np.abs(u - 0.5 - 0.5 * np.sign(u - 0.5)) < 0.055)
            rgb += trail[:, None] * warm * ((0.40 + 0.50 * turn) * power * hush)
            rgb += pin[:, None] * c["coal"] * ((0.25 + 1.2 * st["pin"]) * power)
            rgb += tip[:, None] * c["hot"] * tip_power
        if stage == 0 and scene == 2:
            u = 0.07 + 0.86 * turn
            post = np.any([on for on, at in zip(st["posts"], st["turns"])
                           if min(abs(at - u), abs(abs(at - u) - 0.5)) < 0.125], axis=0)
            rgb[post] = c["tungsten"] * ((0.65 + 0.35 * max(h.level, st["lip"])) * power * hush)

    # --- a lamp at each end of a beam: they swell with the voice until they kiss -----------------
    if verse > 0.01 and lamps:
        pairs = ((3, 7), (1, 5), (7, 5), (3, 2)) if stage == 1 else ((7, 0), (5, 2), (3, 4), (1, 6))
        one, two = pairs[int(st["rest"] // 16) % 4]
        reach = 0.32 + 1.22 * turn
        a, b = st["near"][:, one], st["near"][:, two]
        if stage == 2:  # across the whole cube, so they need more to meet
            reach *= 1.25
            for k in (one, two):  # each on its own stand, a solid post
                rgb[st["posts"][k]] += c["tungsten"] * ((0.50 + 0.40 * max(h.level, st["lip"])) * power * hush)
        both = (a < reach) & (b < reach)
        near = np.minimum(a, b)
        globe = near < reach
        rings = globe & ((reach - near) * 3.2 % 1.0 < 0.5)  # shells that ride out with the glass
        rgb += rings[:, None] * c["tungsten"] * ((0.35 + 0.50 * turn) * power * hush)
        rgb += both[:, None] * c["hot"] * (0.9 * power * hush)
        glass = np.clip(2.0 - np.abs(near - reach) / 0.045, 0, 1)
        rgb += glass[:, None] * c["hot"] * tip_power

    # --- the filament gap ---------------------------------------------------------------------
    if calm > 0.01:
        ago = st["rest"]
        n = int(ago // 16)
        pull = float(np.clip(1 - s.togo / 16, 0, 1))
        for j in range(2):  # one post, and a second one answers
            where, along = st["edges"][(n + 3 * j) % 6]
            breath = 0.5 - 0.5 * np.cos(ago * np.pi / 4 + 2 * j)  # with no voice it still breathes
            reach = 0.12 + (0.33 + 0.04 * pull) * max(turn if j == 0 else 0.9 - turn, 0.45 * breath)
            end = np.minimum(along, 1 - along)
            wire = end < reach
            lip = np.clip(1.6 - np.abs(end - reach) / 0.022, 0, 1)
            low = calm * alive * s.hero_light
            rgb[where] += (wire & (end > reach - 0.10))[:, None] * c["red"] * (0.5 * low)
            rgb[where] += wire[:, None] * c["tungsten"] * ((0.30 + 0.45 * turn * turn) * low)
            rgb[where] += lip[:, None] * c["hot"] * ((0.35 + 0.65 * h.level) * low)

    # --- snatched by hand: a white slice of the cube runs back to the pin -------------------------
    if st["shut"] > 0 and give < 0.99:
        slice_ = np.abs(st["dial"][0][0] - 0.04 - st["shut"]) < 0.05
        rgb *= 0.3 + 0.7 * give
        rgb[slice_] = c["hot"] * (1 - give)

    # --- it gives -------------------------------------------------------------------------------
    if give > 0.6 and not st["giving"]:  # each chorus has its own machine, even one with no big drop
        st["giving"], st["acts"], st["given"] = True, st["acts"] + 1, 0.0
    elif give < 0.1:
        st["giving"] = False
    st["given"] += beats
    if s.drop:  # thrown wide open at once
        st["open"], st["choke"], st["wind_to"], st["given"] = 1.0, 0.0, st["wind"], 0.0
    elif ear.beat and st["given"] > 0.6:
        st["choke"] = 1.0
        st["wind_to"] += 0.125
    st["choke"] *= np.exp(-beats / 0.32)
    st["wind"] += (st["wind_to"] - st["wind"]) * (1 - np.exp(-beats / 0.16))
    st["open"] += (1.0 - st["open"]) * (1 - np.exp(-beats / 0.45)) if give > 0.05 else -st["open"]
    if st["shut"] > 0:  # slammed almost closed, then thrown open white-hot again
        st["open"] *= np.exp(-beats / 0.06)
    st["sparks"] = [v + 0.30 * beats for v in st["sparks"]]  # part of a turn since it left the blade
    if h.note and give > 0.5 and min(st["sparks"]) > 0.10:
        st["sparks"] = [0.0] + st["sparks"][:2]
    if give > 0.01:
        given, wind = st["given"], st["wind"]
        act, half = (max(st["acts"], 1) - 1) % 3, int(given // 16)
        width = st["open"] * (0.70 if given < 1 else 0.60) * (1 - 0.55 * st["choke"])
        heat = 0.55 * max(0.0, 1 - given / (3.2 if act == 1 else 2.5), st["flare"])  # how much of the wedge is still white-hot
        power = give * alive * f.knob["give"]
        red, hot = c["red"] * (power * (0.75 + 0.25 * h.level)), c["hot"] * (power * (0.65 + 0.35 * h.level))

        def blade(k, by, wide):
            """The open wedge, and what burns white: the blade, the heat behind it, the sparks ahead."""
            v = (st["dial"][k][0] - by) % 1.0
            lit = v < wide
            burn = np.clip(2.0 - np.abs(v - wide) / 0.012, 0, 1)
            if heat > 0:
                burn = np.maximum(burn, lit & (v > wide * (1 - heat)))
            for gone in st["sparks"]:
                if wide + gone < 0.97:
                    burn = np.maximum(burn, np.abs(v - wide - gone) < 0.016)
            return lit, burn

        if act == 0:
            lit, burn = blade((0, 1)[half % 2], wind, width)
            rgb += lit[:, None] * red
        elif act == 1:
            a, la = blade((0, 2)[half % 2], wind, 0.88 * width)
            b, lb = blade(1, -wind, 0.30 * width)
            rgb += (a & ~b)[:, None] * red
            rgb += (b & ~a)[:, None] * c["tungsten"] * (0.8 * power)
            burn = np.maximum(a & b, np.maximum(la, lb))
        else:
            shaft = (2, 0, 1)[half % 3]
            near = st["dial"][shaft][1] > 0
            wide = width * (1.25 if given < 1 else 0.96)
            a, la = blade(shaft, wind, wide)
            b, lb = blade(shaft, 0.5 - wind, wide)
            rgb += np.where(near, a, b)[:, None] * red
            burn = np.where(near, la, lb)
        rgb *= 1 - burn[:, None]
        rgb += burn[:, None] * hot
    rgb *= max(s.light, s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)

"""A lab burner finding its flame. It starts as a floppy yellow tongue on one front post, sooty at the tip, that lolls
over along the top and flops to the other post when something snaps. The collar at its foot is a ring of dashes round the
floor that turns one click on every kick, and each click pulls the flame in: yellow, then hazy violet, then blue.

When the weight lands the gas is right. A blue cone roars up both sides of the front at once and its two edges meet at the
middle of the top; every kick throws it back up there. The snare sends a second, sharper cone, almost white, up through
the first, and the soot drops out as black flakes. Every eight bars the jet changes: two sides firing in turn, a flame
wrung into a twist, or a burner held upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "bunn", "artist": "", "bpm": 173.99, "seconds": 133}
SWATCHES = {"tongue": "#ff9d14", "soot": "#e02a00", "haze": "#8a2cff", "gas": "#0f55ff", "core": "#d4f4ff"}


def setup(cube):
    g = Place(cube)
    side, top, low = np.abs(g.x) > .8, g.y > .8, g.y < -.8
    ax = np.minimum(np.abs(g.x), 1)
    # How far the gas has come: from the middle of the floor out, up both posts, and in to the middle of the top
    way = np.where(side, 1 + 2 * g.up, np.where(top, 4 - ax, ax)).astype(np.float32)
    # The lazy tongue's way: up one post and over along the top. One for each front post
    loll = [np.where(g.x * k > .8, g.up, np.where(top, 1 + (1 - k * g.x) / 2, 9.0)).astype(np.float32) for k in (-1, 1)]
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": g, "way": way, "loll": loll, "low": low, "side": side,
            "depth": np.where(g.z > .8, 1.0, .5).astype(np.float32),
            # the cone is flat on the front, with a fainter one behind. The rails between them stay dark
            "face": np.where(g.z > .8, 1.0, np.where(g.z < -.8, .4, 0.0)).astype(np.float32), "flick": 0.0, "roar": 0.0, "fall": 0.0,
            "tight": 0.0, "click": 0.0, "to": 0, "edge": 1.5, "lean": 0.0, "leans": 0, "cones": [], "jet": np.zeros(2),
            "land": 999.0, "lands": 0, "rest": 99.0, "was": True}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cones"] = []
        st.update(tight=0.0, land=999.0, lands=0, rest=99.0, was=True)
        st["jet"][:] = 0
    alive = min(1.0, 3 * f.energy)

    # --- the weight landing: back after a rest, or the deck says the chorus is here
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    st["land"] += beats
    heavy = s.drive > .6 and ear.rumble > .4
    came = heavy and st["rest"] > 10 and (ear.beat or ear.kick) and s.opened > 24
    came = (came or chorus and not st["was"] or s.drop) and st["land"] > 20 and f.energy > .1
    st["was"] = chorus
    st["rest"] = 0.0 if heavy or came else st["rest"] + beats
    if came:
        st["land"], st["tight"], st["edge"], st["cones"] = 0.0, 1.0, 0.0, [0.0]
        st["lands"] += 1
    land = st["land"]
    work = max(s.drive, .75 * np.clip((24 - land) / 4, 0, 1))
    light = 1.0 if land < 4 else s.light
    scenes = ("cone", "sides", "wrung", "upside") if st["lands"] % 2 else ("upside", "wrung", "sides", "cone")
    scene = scenes[int(land // 32) % 4] if st["lands"] else "cone"

    # --- the collar: a click on every kick, and each one cleans the flame up
    if ear.kick:
        st["to"] += 1
        st["jet"][0 if scene == "sides" else slice(None)] = 1.0
        st["tight"] = min(1.0, st["tight"] + work / 40)
    if ear.snap:
        st["leans"] += 1
        st["cones"] = st["cones"][-2:] + [0.0]
        if scene == "sides":
            st["jet"][1] = 1.0
    if work < .4:
        st["tight"] = max(.1, st["tight"] - beats / 24)
    st["click"] += (st["to"] - st["click"]) * (1 - np.exp(-beats / .08))
    st["jet"] *= np.exp(-beats / .55)
    tight = st["tight"]
    st["flick"] += beats * .9
    st["roar"] += beats * (.8 + 1.4 * work + .8 * h.level)
    dim = alive * st["depth"]
    face = alive * st["face"]
    dash = ((g.around * 12 + st["click"] / 2) % 1.0) < .5
    ring = c["haze"] * (1 - tight) + c["gas"] * tight
    rgb += ring * (dash * st["low"] * dim * (.35 + .55 * ear.thump))[:, None]

    # --- the lazy flame: long, yellow, sooty, and it can't stand up
    lazy = np.clip(1.3 - 1.5 * tight, 0, 1) if st["lands"] == 0 or work < .5 else 0.0
    if land < 16:
        lazy = 0.0
    if lazy > .01:
        st["lean"] += ((st["leans"] // 2 % 2) - st["lean"]) * (1 - np.exp(-beats / .5))
        wag = .22 * np.sin(1.3 * st["flick"]) + .12 * np.sin(2.9 * st["flick"] + 1)
        for k, much in ((0, 1 - st["lean"]), (1, st["lean"])):
            q = st["loll"][k]
            tip = (.45 + .75 * h.level + .35 * work + wag) * (.35 + .65 * much)
            rough = .10 * np.sin(17 * q - 5 * st["flick"] + 6 * g.lane)
            body = np.clip((tip + rough - q) * 14, 0, 1)
            heat = np.clip((tip - q) / .55, 0, 1)[:, None]
            tone = c["soot"] * (1 - heat) + c["tongue"] * heat
            rgb += tone * (body * lazy * dim * (.35 + .65 * much) * (.6 + .4 * h.level))[:, None]
            speck = (g.grain > .82) * (q > tip) * (q < tip + .5)  # soot coming off the tip
            rgb += c["soot"] * (speck * lazy * dim * .5)[:, None]

    # --- the gas: a cone up both sides, thrown to the top by the kick
    gas = np.clip((tight - .25) * 2, 0, 1) * (.30 + .70 * work)
    way = 4 - st["way"] if scene == "upside" else st["way"]
    if gas > .01:
        slam = float(np.clip((6 - land) / 3, 0, 1))
        rise = 1 - np.exp(-beats / .10)
        half = np.where(g.x < 0, st["jet"][0], st["jet"][1])
        reach = 1.3 + .3 * work + 1.2 * slam + (2.3 if scene != "sides" else 2.7) * half * work + .3 * h.level
        if land < 1.2:
            reach = np.minimum(reach, 3.8 * land + .4)  # it leaps on the drop
        st["edge"] += (float(np.max(reach)) - st["edge"]) * rise
        gap = reach - way
        if scene == "wrung":
            line = (g.up * 1.5 + g.around * 2 - st["roar"] * .35) % 1.0
            stripe = np.where(line < .30 + .14 * h.level, 1.0, .02).astype(np.float32)
        else:
            stripe = np.where((way * 1.6 - st["roar"]) % 1.0 < .34 + .20 * h.level, 1.0, .02).astype(np.float32)
        full = np.clip(gap * 10, 0, 1)
        tint = c["haze"] * (1 - tight) + c["gas"] * tight
        rgb += tint * (full * stripe * gas * face * (.75 + .6 * h.level))[:, None]
        lip = np.clip(1 - np.abs(gap - .12) / .20, 0, 1)
        rgb += c["core"] * (lip * gas * face * (.30 + .60 * ear.thump))[:, None]

    # --- the soot that falls out of it
    st["fall"] += beats * .55
    if land < 32:
        flake = (g.up * 1.6 + st["fall"] + 3 * g.lane) % 1.0
        amount = .24 * np.clip((32 - land) / 12, 0, 1)
        rgb *= np.where((flake < amount) & g.post, .03, 1.0)[:, None]
        rgb += c["soot"] * ((np.abs(flake - amount) < .03) * g.post * dim * .7 * (amount > .03))[:, None]
    rgb *= light

    # --- the sharp cone inside, on the snare, last so it cuts through
    cones, blade = [], np.zeros(g.n, np.float32)
    for age in st["cones"]:
        age += beats
        if age < 1.4:
            cones.append(age)
            behind = age * 3.6 - way
            np.maximum(blade, (behind > 0) * np.clip(1.15 - behind / (.35 + .45 * work), 0, 1) * min(1.0, 2 * (1.4 - age)), out=blade)
    st["cones"] = cones
    if cones:
        blade *= face * light * (.25 + .75 * work) * min(1.0, tight * 1.6)
        rgb *= (1 - .8 * blade)[:, None]
        rgb += c["core"] * blade[:, None]

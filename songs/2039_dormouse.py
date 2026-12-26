"""A dormouse asleep for the winter. One round nest of dead leaves in the middle of one floor edge, frost
creeping out of the top corners in silence, and deep in the leaves an amber heart that goes lub-dub, waits
far too long, and goes again. The voice glows out through the gaps between the leaves. At the drop the nest
bursts, the frost runs off and the ball uncurls a long tail and scampers: up a post, along a rail, a dart on
each beat, stopping to sniff every fourth, with a heart pattering inside it. Shoots come up wherever it
has been. From the second drop on they blossom, and two dormice come out of the nest and go separate ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heartbeat", "artist": "CLAPTONE", "bpm": 120, "seconds": 329}
SWATCHES = {"amber": "#ff8a08", "cream": "#ffe2a8", "leaf": "#8a3208", "frost": "#a8d4ff", "shoot": "#5cc818", "petal": "#ff6fa0"}
# corners each dormouse visits, over and over, starting in the nest's edge (4 to 5)
RUNS = ((4, 5, 7, 6, 2, 3, 1, 5, 7, 3, 2, 0, 4, 6, 7, 5, 1, 0, 4), (5, 4, 6, 2, 0, 1, 3, 7, 6, 4, 0, 2, 3, 7, 5, 1, 5))



def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    nest = (cube.corner_xyz[4] + cube.corner_xyz[5]) / 2
    gap = np.linalg.norm(p - nest, axis=1).astype(np.float32)
    g = at.grain.astype(np.float32)
    leaf = np.sin(p[:, 2] * 21 + p[:, 1] * 17 + p[:, 0] * 13) + .5 * np.sin(p[:, 2] * 47 + 2)
    top = p[:, 1] > .75
    # frost feathers: they reach out of the top corners along each strip, some much further
    arm = (at.gaps.min(axis=1) * 2).astype(np.float32)
    far = (.25 + .85 * at.lane ** 1.5).astype(np.float32)
    legs = []
    for run in RUNS:
        legs.append([cube.route(a, b) for a, b in zip(run, run[1:])])
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "gap": gap, "grain": g, "top": top,
            "leaf": (leaf > .1).astype(np.float32), "arm": arm / far, "hang": ((.95 - p[:, 1]) / 1.5).astype(np.float32),
            "post": at.post, "legs": legs, "green": np.zeros(cube.n, np.float32), "lane": at.lane.astype(np.float32),
            "head": np.zeros(2), "goal": np.zeros(2), "ice": .55, "lub": 9.0, "wait": 5.0, "burst": 99.0, "awake": 0.0,
            "glow": 0.0, "darts": 0, "dart": 9.0, "sharp": (g > .45).astype(np.float32)}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, dt / q.span
    if f.discontinuity:
        s["green"][:] = 0
        s["head"][:] = s["goal"][:] = .5
        s["ice"] = .55
    alive = min(1.0, 4 * f.energy)
    if q.drop:
        s["burst"], s["darts"], s["awake"] = 0.0, 0, 1.0
        s["green"][:] = 0
        s["head"][:] = s["goal"][:] = .5
    s["burst"] = min(99.0, s["burst"] + beats)
    up = 1.0 if q.drops and q.drive > .45 or s["burst"] < 24 else 0.0
    s["awake"] += (up - s["awake"]) * (1 - np.exp(-beats / (.5 if up else 2.5)))
    awake = s["awake"]
    asleep = 1 - awake
    s["glow"] += (h.level * h.shine - s["glow"]) * (1 - np.exp(-dt / .1))
    gap = s["gap"]

    # --- the frost: out of the top corners while it sleeps, gone when it wakes
    s["ice"] += (beats / 70 if asleep > .5 else -beats / 2.2)
    s["ice"] = float(np.clip(s["ice"], 0, 1.0))
    if s["ice"] > .01:
        line = (s["arm"] < s["ice"]) * s["top"]
        tip = np.clip(1 - np.abs(s["arm"] - s["ice"]) * 9, 0, 1) * s["top"]
        rgb += c["frost"] * ((line * (.10 + .20 * s["sharp"]) + tip * .55) * (.55 + .45 * alive))[:, None]
    if s["burst"] < 5:   # melt water runs down the posts
        run = s["hang"] - s["burst"] * (.35 + .5 * s["lane"])
        rgb += c["frost"] * (s["post"] * (np.abs(run + .1) < .05) * (1 - s["burst"] / 5) * .8)[:, None]

    # --- the nest
    s["lub"] += beats
    s["wait"] -= beats
    gone = float(np.clip(s["burst"] * 3, 0, 1)) if awake > .5 else 0.0
    rustle = .7 + .3 * np.sin(9 * gap + 5 * np.exp(-s["lub"] * 2))
    shell = np.clip((.82 - gap) * 14, 0, 1)
    if s["wait"] <= 0 and (alive > .3 or f.energy < .02):
        s["lub"] = 0.0
        s["wait"] = 8.0 if q.togo > 34 else 4.0 if q.togo > 17 else 2.0 if q.togo > 9 else 1.0
    lub = np.exp(-s["lub"] * 4.5) + .75 * np.exp(-abs(s["lub"] - .5) * 9) * (s["lub"] > .42)
    body = 1 - .72 * gone
    rgb += c["leaf"] * (shell * s["leaf"] * rustle * (.40 + .5 * lub * asleep) * body)[:, None]
    if s["burst"] < 3:   # leaves thrown out along the floor and up the posts
        t = s["burst"]
        puff = np.clip(1 - np.abs(gap - .5 - 1.25 * t * (.6 + .8 * s["lane"])) * 3.0, 0, 1) * (s["grain"] > .3)
        rgb += c["leaf"] * (puff * (1 - t / 3) * 2.2)[:, None] + c["amber"] * (puff * (1 - t / 3) * 1.0)[:, None]

    # --- spring: shoots where it has been
    s["green"] *= np.exp(-beats / (8 if awake > .5 else 4))
    if s["green"].max() > .02:
        grow = s["green"]
        bud = (s["grain"] < .16 + .5 * grow)
        rgb += c["shoot"] * (bud * np.minimum(grow * 1.6, 1) * (.30 + .35 * ear.thump))[:, None]
        if q.drops >= 2:
            flower = (np.sin(s["arm"] * 7 + s["lane"] * 40) > .82) * grow
            rgb += c["petal"] * (flower * (.45 + .8 * ear.crack))[:, None]
    rgb *= q.light

    # --- asleep: the heart, and the voice showing through the leaves
    if asleep > .02:
        a = asleep * q.hero_light
        core = np.clip((.17 + .30 * lub - gap) * 16, 0, 1)
        rgb += c["amber"] * (core * (.35 + .9 * lub) * a)[:, None] + c["cream"] * (core * lub ** 2 * .7 * a)[:, None]
        between = shell * (1 - s["leaf"]) * np.clip(1.25 - gap / (.35 + .6 * s["glow"]), 0, 1)
        rgb += c["amber"] * (between * s["glow"] * 1.1 * a)[:, None]

    # --- awake: a dart a beat, a stop to sniff on every fourth
    if awake > .02:
        s["dart"] += beats
        if ear.beat and s["burst"] > .5:
            s["darts"] += 1
            s["dart"] = 0.0
            if s["darts"] % 4 and up:
                far = (.42, .62, .85)[s["darts"] % 4 - 1]
                s["goal"] += far * np.array([1.0, 1.1])
        s["head"] += (s["goal"] - s["head"]) * (1 - np.exp(-beats / .17))
        patter = .6 + .4 * np.cos(2 * np.pi * 2 * s["dart"])     # two heartbeats to a beat
        sniff = .06 * np.sin(2 * np.pi * 2 * s["dart"]) * (s["darts"] % 4 == 0)
        tail = 1.35 + .35 * s["glow"]
        for k in range(2 if q.drops >= 2 else 1):
            legs, head = s["legs"][k], s["head"][k] + sniff
            for n in range(max(0, int(head - tail - .3)), int(head) + 1):
                idx, along = legs[n % len(legs)]
                back = head - (n + along)       # edges behind its nose
                fat = np.clip(back * 40, 0, 1) * np.clip((.38 - back) * 22, 0, 1)
                thin = (back > .38) * np.clip((tail - back) * 5, 0, 1)
                wag = .5 + .5 * np.sin(back * 26 - 2 * np.pi * s["dart"])
                rgb[idx] *= (1 - .9 * np.maximum(fat, thin * .5))[:, None]
                glow = fat * (.95 + .35 * s["glow"]) + thin * (.16 + .5 * wag * (1 - back / (tail + .4)))
                rgb[idx] += c["amber"] * (glow * awake)[:, None]
                heart = np.clip((.07 + .05 * patter - np.abs(back - .19)) * 24, 0, 1)
                rgb[idx] += c["cream"] * (heart * patter * 1.1 * awake)[:, None]
                np.maximum.at(s["green"], idx, ((back > .2) & (back < .6)).astype(np.float32))

"""A lawn sprinkler nobody's playing under. One thin cobalt jet ticks round from a floor corner in
stiff jerks over parched blond grass, its drops running down behind it, then rattles back to the start.
The voice lifts the jet up the far side of the frame. At the drop the hose kinks (black), then stands up
as a solid blue post and throws heavy blobs over the top of the cube, and the lawn goes green where each
one bursts. Every eight bars the loose hose thrashes instead. The second drop has a hose in the opposite
corner too, and by the end the grass has grown. In a breakdown the lawn dries out and it ticks again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Summertime Blues (feat. Nathan Nicholson)", "artist": "Chris Lake/Sammy Virji/Nathan Nicholson",
        "bpm": 130, "seconds": 251}
SWATCHES = {"cobalt": "#0a3cff", "spray": "#6fc4ff", "straw": "#c98a2e", "green": "#18d02a", "brass": "#ffd070"}
TICKS = 14  # jerks in one sweep, half a beat each, and the way back takes a beat


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    at.lane, at.grain = at.lane.astype(np.float32), at.grain.astype(np.float32)
    s = {"hero": Hero("voice", 260, 1000), "bass": Hero("bass"), "score": Score(), "at": at, "p": p}
    s["heads"] = []
    half = float(cube.corner_xyz[:, 0].max())
    for sx, sz in ((-1, 1), (1, -1)):
        x, z = p[:, 0] * -sx + half, p[:, 2] * -sz + half   # distance out from this corner, both ways
        s["heads"].append({"x": np.maximum(x, 0), "z": np.maximum(z, 0), "d": np.hypot(x, z),
                           "at": np.array([sx * half, sz * half], np.float32),
                           "post": (np.abs(x) < .28) & (np.abs(z) < .28)})
    s["half"], s["h"] = half, p[:, 1] - p[:, 1].min()
    g = s["at"].grain
    s["floor"] = (s["h"] < .22).astype(np.float32)
    s["blade"] = .16 + 1.15 * g ** 1.7          # how tall this blade can grow, metres
    s["tuft"] = (np.sin(p[:, 0] * 9 + 1) + np.sin(p[:, 2] * 8.3 + 2) + g > .55).astype(np.float32)
    s["wet"] = np.zeros(cube.n, np.float32)
    s["fan"] = np.zeros(cube.n, np.float32)
    s["seen"] = np.arange(cube.n) % 5 < 3
    s.update(clock=0.0, half_beat=0, aim=0.0, blobs=[], bursts=[], tick=0.0, lift=0.0, kink=9.0, whip=0.0, n=0)
    return s


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h, a = s["hero"], s["at"]
    q = s["score"].follow(f, h)
    ear, span = q.ear, q.span
    s["bass"].hear(f.audio, ear, dt, span)
    beats = dt / span
    if f.discontinuity:
        s["blobs"].clear(), s["bursts"].clear()
        s["wet"][:] = s["fan"][:] = 0
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    if ear.beat:
        s["clock"] = round(s["clock"])
    jerk = int(s["clock"] * 2 + 1e-6) != s["half_beat"]
    s["half_beat"] = int(s["clock"] * 2 + 1e-6)
    s["lift"] += (h.level * h.shine - s["lift"]) * (1 - np.exp(-dt / .12))
    storm = q.storm if q.drops else 0.0
    open_ = storm > .5
    if q.drop:
        s["kink"], s["n"] = 0.0, 0
        s["fan"] *= 0
    s["kink"] += beats

    # --- the lawn: blond stubble, green where it has been watered
    s["wet"] *= np.exp(-beats / (90 if open_ else 26))
    wet, up = s["wet"], s["h"]
    dry = s["floor"] * s["tuft"] * (.20 + .10 * ear.thump)
    rgb += c["straw"] * (dry * (1 - wet) * alive * (1 - .3 * open_))[:, None]
    grown = np.clip((s["blade"] * wet * (1.0 + .5 * (q.drops > 1)) - up) * 14, 0, 1)
    rgb += c["green"] * (grown * np.clip(wet * 2, 0, 1) * (.42 + .45 * ear.thump) * alive)[:, None]

    # --- the ticking jet
    s["tick"] *= np.exp(-beats / .22)
    s["fan"] *= np.exp(-beats / .9)
    head = s["heads"][0]
    cyc = s["half_beat"] % (TICKS + 2)
    if cyc < TICKS:
        goal = cyc / (TICKS - 1)
        s["aim"] += (goal - s["aim"]) * (1 - np.exp(-dt / .018))
    else:
        s["aim"] = max(0.0, 1 - (s["clock"] * 2 % (TICKS + 2) - TICKS) / 1.7)   # rattle back
        s["aim"] = np.ceil(s["aim"] * 9) / 9
    if jerk and cyc < TICKS:
        s["tick"] = 1.0
    calm = 1 - np.clip(storm * 1.6, 0, 1)
    if calm > .01:
        ang = s["aim"] * np.pi / 2
        off = np.abs(head["x"] * np.sin(ang) - head["z"] * np.cos(ang))
        ahead = head["x"] * np.cos(ang) + head["z"] * np.sin(ang)
        reach = .22 + (.35 + 1.9 * s["lift"]) * np.clip(ahead / 2.6, 0, 1)   # it climbs as it flies out
        jet = np.clip((.19 - off) * 16, 0, 1) * (up < reach) * (ahead > .1)
        np.maximum(s["fan"], jet, out=s["fan"])
        # drops hang behind it and slide down
        fall = (up * 3.4 + s["clock"] * 2.2 + a.lane * 3) % 1.0
        rgb += c["cobalt"] * (s["fan"] * (fall < .42) * .75 * calm * alive * q.light)[:, None]
    # --- bass in the intro: a kick knocks the tap
    tap = head["d"] < .34
    rgb += c["brass"] * ((tap & (up < .34)) * (.25 + .75 * s["tick"]) * alive * calm)[:, None]

    # --- the freed hose
    rgb *= q.light
    if storm > .05:
        two = q.drops >= 2
        thrash = q.scene % 2 == 1
        gate = float(np.clip((s["kink"] - .06) * 9, 0, 1)) * storm
        for i, hd in enumerate(s["heads"][:2 if two else 1]):
            if thrash:   # a rigid jet from the tap, flung to a new aim by each beat
                k = int(s["clock"]) + 5 * i
                w = s["clock"] % 1.0
                w = 1 - (1 - w) ** 4
                turn = [((j * 7) % 11 / 10 * np.pi / 2, ((j * 5) % 7) / 6 * .85) for j in (k - 1, k)]
                yaw = turn[0][0] + (turn[1][0] - turn[0][0]) * w
                tilt = turn[0][1] + (turn[1][1] - turn[0][1]) * w
                ahead = hd["x"] * np.cos(yaw) + hd["z"] * np.sin(yaw)
                off = np.hypot(hd["x"] * np.sin(yaw) - hd["z"] * np.cos(yaw), (up - .1 - ahead * tilt) * .8)
                jet = np.clip((.22 + .09 * ahead - off) * 12, 0, 1)
                side = np.abs(hd["x"] * np.sin(yaw) - hd["z"] * np.cos(yaw))
                rain = (side < .3) * (up < ahead * tilt) * ((up * 2.6 + s["clock"] * 2.5 + a.lane) % 1 < .35)
                rgb += (c["cobalt"] * (1.1 * gate * np.maximum(jet, .7 * rain))[:, None])
                rgb += c["spray"] * (jet ** 3 * gate * .7)[:, None]
                s["wet"] += np.clip(jet + rain, 0, 1) * s["floor"] * beats * .5
            else:
                tall = np.clip(s["kink"] * 2.2, 0, 1) * 2.9
                throb = .5 + .5 * np.sin(2 * np.pi * (up * 1.1 - s["clock"] * 2))
                col = hd["post"] * (up < tall)
                rgb += c["cobalt"] * (col * gate * (.65 + .5 * s["bass"].level))[:, None]
                # it mushrooms at the top and spills out along both top rails
                spill = (up > 2.25) * np.clip((1.15 * min(1.0, s["kink"]) - hd["d"]) * 9, 0, 1)
                lump = (hd["d"] * 1.7 - s["clock"] * 2) % 1.0 < .5 + .3 * s["bass"].level
                rgb += c["cobalt"] * (spill * lump * gate * 1.1)[:, None]
                rgb += c["spray"] * (col * gate * throb ** 4 * .9)[:, None]
        # blobs over the top, two a beat. They land on corners first, then anywhere on the floor's edge
        if jerk and not thrash and s["kink"] > .2 and storm > .5:
            for i, hd in enumerate(s["heads"][:2 if two else 1]):
                spots = ((1, 0), (0, 1), (1, 1), (.5, 1), (1, .5), (.5, 0), (1, .25), (0, .5))
                u, v = spots[(s["n"] * 3 + i) % 8]
                go = -hd["at"] * 2 * np.array([u, v], np.float32)
                s["blobs"].append([0.0, hd["at"].copy(), go, .42 + .14 * (s["n"] % 3 == 0)])
            s["n"] += 1
    left = []
    p = s["p"]
    for b in s["blobs"]:
        b[0] += beats / 2.0        # two beats in the air
        t = b[0]
        if t >= 1:
            s["bursts"].append([0.0, b[1] + b[2]])
            continue
        left.append(b)
        x, z = b[1] + b[2] * min(1.0, t * 1.25)
        y = s["half"] * 2 * (1 + 1.25 * t - 2.25 * t * t)
        dy = up - y
        gap = np.sqrt((p[:, 0] - x) ** 2 + (p[:, 2] - z) ** 2 + (dy * np.where(dy > 0, .33, 1.0)) ** 2)
        ball = np.clip((b[3] + .06 - gap) * 12, 0, 1)
        rgb += c["cobalt"] * (ball * 1.2 * q.light)[:, None] + c["spray"] * (np.clip((b[3] * .55 - gap) * 12, 0, 1) * q.light)[:, None]
    s["blobs"] = left[-10:]
    keep = []
    for b in s["bursts"]:
        b[0] += beats
        gap = np.hypot(p[:, 0] - b[1][0], p[:, 2] - b[1][1])
        s["wet"] += np.clip(1 - gap / .85, 0, 1) * beats * (b[0] < .6) * (up < 1.4)
        ring = np.clip(1 - np.abs(gap - 1.2 * b[0]) / .2, 0, 1) * (up < .26 + .8 * (1 - b[0]))
        rgb += c["spray"] * (ring * max(0, 1 - b[0]) * q.light)[:, None]
        if b[0] < 1:
            keep.append(b)
    s["bursts"] = keep
    np.clip(s["wet"], 0, 1, out=s["wet"])

    # --- the voice and the tick: the jet itself, last and brightest
    if calm > .01:
        bright = (.55 + .45 * s["tick"] + .5 * s["lift"]) * calm * alive * q.hero_light
        rgb += c["cobalt"] * (jet * bright)[:, None] + c["spray"] * (jet * (s["tick"] * .5 + s["lift"] * .6) * calm * alive * q.hero_light)[:, None]

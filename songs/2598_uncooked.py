"""A blue needle tries to cook a porcelain egg. Its pitch moves the point
of contact. Cherry blisters open into black bubbles in the biscuit coating,
and the heat escapes behind in violet curls. A kick buckles the shell.
The first roar splits the jet around the egg and reveals a steady raw yolk.
On the second roar opposing flames suspend it upside down."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Starlite", "artist": "KOAN Sound, Asa", "bpm": 170, "seconds": 339}
SWATCHES = {"porcelain": "#ffede2", "crust": "#da8954", "jet": "#233dff",
            "tip": "#adf1ff", "cherry": "#ff0346", "heat": "#851ff4", "yolk": "#ffb500"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    face = np.concatenate((cube.paths[1], cube.paths[3],
                           np.flatnonzero((cube.posts | cube.corners) & (z > 0))))
    # One burner on each side. The gas first strikes the post, then divides
    # along the top and bottom rails. Distance grows away from the ignition.
    side = np.concatenate(cube.paths[8:])
    p = np.flatnonzero(cube.posts & (z < 0))
    x, y, z = x[face], y[face], z[face]
    a = np.arctan2(y, x)
    return dict(score=Score(), flute=Hero("lead", 285, 690), bass=Hero("bass", 56, 215),
                face=face, x=x, y=y, z=z, a=a, post=cube.posts[face],
                rail=cube.rails[face], side=side, depth=1 - cube.xyz01[side, 2],
                bank=cube.xyz[side, 0] > 0, above=cube.xyz[side, 1] > 0,
                back=p, back_y=cube.xyz[p, 1] / 1.3, back_x=cube.xyz[p, 0] > 0,
                clock=0., kick=8., snap=8., note=8., contact=0., pitch=.5,
                pressure=0., blisters=[], count=0, valve=1, drift=0., second=False)


def paint(rgb, indices, tone, weight):
    on = np.flatnonzero(weight > .003)
    if on.size:
        ids, amount = indices[on], weight[on]
        for k in range(3):
            rgb[ids, k] += tone[k] * amount


def render(f, rgb):
    t, c = f.state, f.colour
    h, b = t["flute"], t["bass"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    b.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        t.update(clock=0., kick=8., snap=8., note=8., contact=0., pitch=.5,
                 pressure=0., blisters=[], count=0, valve=1, drift=0., second=False)
    t["clock"] += dt
    t["kick"] = 0. if e.kick or s.drop else t["kick"] + dt
    t["snap"] = 0. if e.snap else t["snap"] + dt
    t["note"] += dt
    if s.drop:
        # A DJ can cue directly into the double chorus.
        past = f.track.phrases if f.track and f.track.elapsed is not None else ()
        t["second"] = s.drops >= 2 or any(p.kind == "chorus" and p.end <= f.track.elapsed for p in past)
        t.update(count=0, valve=-1 if t["second"] else 1, blisters=[])
    if e.beat:
        t["count"] += 1
        if t["count"] % 16 == 0:
            t["valve"] *= -1
    if h.note:
        t["pitch"], t["note"] = h.pitch, 0.
        t["blisters"] = t["blisters"][-4:] + [(t["clock"], 1.2 * (h.pitch - .5), t["valve"])]
    t["contact"] += (1.22 * (t["pitch"] - .5) - t["contact"]) * (1 - np.exp(-dt * 9))
    t["pressure"] += (b.level - t["pressure"]) * (1 - np.exp(-dt * 6))
    pressure = .57 * t["pressure"] + .43 * e.rumble
    t["drift"] += dt * (.19 + .57 * pressure)
    beat, clock = t["count"], t["clock"]
    alive = min(1., f.energy * 4)
    first = min(1., max(0., (14 - s.since) / 6))
    split = max(first, s.storm if s.drops else 0.)
    drive = max(first, s.drive)
    hush = s.drops == 0 and s.opened < 24
    if f.track and f.track.phrase:
        hush = f.track.phrase.kind in ("intro", "outro")
    if hush:
        drive *= .30
    valve = t["valve"]
    double = t["second"] and (split > .55 or (beat // 8) % 3 == 1)
    kick = max(0., 1 - t["kick"] * 1.32)
    snap = max(0., 1 - t["snap"] * 1.08)
    attack = np.exp(-t["note"] * 3.4)
    y0 = t["contact"] * (1 - .65 * split)
    face, x, y, a = t["face"], t["x"], t["y"], t["a"]
    # The egg narrows towards the crown. Pressure swells its belly,
    # the kick squashes it flat, then the rim recoils past its rest shape.
    squash = kick * (.12 + .12 * drive) * np.cos(t["kick"] * 6.)
    reverse = -1 if t["second"] and (s.scene % 2 == 0) else 1
    sway = .09 * np.sin(clock * .45) + .11 * h.shine * valve
    xx = (x - sway) * (1.15 + .14 * y * reverse - squash)
    yy = (y + .07 * reverse) * (.96 + squash)
    shell = np.sqrt(xx * xx + yy * yy)
    dist = shell - (.88 + .19 * pressure + .036 * np.sin(3 * a + t["drift"]))
    pore = np.cos(19 * a + 1.9 * np.sin(4 * a - clock * .67) + t["drift"] + 4 * t["z"])
    burnt = pore > (.71 - .53 * pressure)
    if hush:
        burnt |= (y > .15) & (valve * x < .45)
    crust = (abs(dist) < .069 + .048 * drive) & ~burnt
    chalk = (abs(dist + .044) < .042) & ~burnt
    paint(rgb, face, c["crust"], crust * (.32 + .28 * drive))
    paint(rgb, face, c["porcelain"], chalk * (.44 + .26 * h.shine))
    # A red pinprick swells, blackens and floats clear of the hot spot.
    for born, height, side in t["blisters"][-3:]:
        life = clock - born
        if life > 2.3:
            continue
        radius = .055 + .16 * life
        d = abs(y - height - .38 * life) + abs(x - side) * .59
        rgb[face[d < radius]] *= .055
        paint(rgb, face, c["cherry"], (abs(d - radius) < .067) * max(0., 1 - .49 * life))
    # Snare fractures run away in both directions on the curved shell.
    front = 1 - valve * x + abs(y - y0)
    crack = abs(front - .20 - t["snap"] * 3.1)
    paint(rgb, face, c["cherry"], (crack < .22) * snap * (.23 + .75 * drive))
    # Bass bends the exhaust into the depth of the cube. A snare strips
    # a violet crescent off the hot side and carries it to a back post.
    depth = t["depth"]
    hot = (t["bank"] == (valve > 0)) | double
    curl = .32 + .28 * np.sin(t["drift"] * 2.3 + 3.14 * t["above"]) + .23 * pressure
    exhaust = abs(depth - curl) < .062 + .115 * pressure + .074 * first
    spit = abs(depth - 1.18 * t["snap"]) < .19
    paint(rgb, t["side"], c["heat"], (exhaust * hot * (.27 + .57 * drive) + spit * snap * .75))
    echo = abs(t["back_y"] - .61 * np.sin(clock * .69)) < .11 + .26 * pressure
    paint(rgb, t["back"], c["heat"], echo * (t["back_x"] == (valve > 0)) * drive * .43)
    # A kick fans the gas out from the contact point. The two wings go
    # around the corners, the leading edge judders with the high band.
    dy = abs(y - y0)
    run = dy + (1 - (abs(x) if double else x * valve)) - .13
    reach = .26 + .28 * h.level + .73 * kick * drive + 1.32 * split
    flame = reach - run + (.05 + .06 * e.air) * np.sin(a * 15 - clock * 5.4 + t["z"] * 9)
    slit = abs(np.sin(7 * a + t["drift"] * 2)) > .48
    if double:
        # Two moving breaks expose the shell between the tips of the wings.
        slit &= abs(y - .54 * np.sin(clock * 1.4 + x)) > .23
        slit &= ~t["rail"] | (abs(x) > .25 + .18 * np.sin(clock * 1.9))
    fire = np.clip(flame * 8, 0, 1) * (slit | (dy < .26))
    rgb[face[fire > .4]] *= .26
    paint(rgb, face, c["jet"], fire * (.71 + .28 * drive))
    paint(rgb, face, c["tip"], (abs(flame) < .095) * (.35 + .54 * kick))
    shade = min(1., .19 + .101 * max(0., s.togo))
    rgb *= alive * s.light * shade * (1 - .18 * h.level)
    # The cold core cuts through the crust cleanly, untouched by the fire.
    centre = (.08 + .18 * pressure) * np.sin(t["drift"] * .76)
    yolk = abs(x - centre) + .86 * abs(y + reverse * .92)
    if s.drops:
        radius = .16 + .15 * pressure + .15 * split
        opening = yolk < radius + .09
        rgb[face[opening]] *= .03
        paint(rgb, face, c["yolk"], (yolk < radius) * (.48 + .48 * drive) * alive * s.light * shade)
    jet = t["post"] & ((x * valve > 0) | double)
    needle = np.clip((.115 + .11 * h.level + .145 * attack - dy) * 19, 0, 1)
    paint(rgb, face, c["tip"], jet * needle * alive * s.hero_light * (.61 + .52 * h.level))

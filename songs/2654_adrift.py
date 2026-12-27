"""A lost bath toy. A lemon body, a black nick and a little orange bill bob
across the bottle-green sea. The high tune makes it duck and resurface.
The snare tears open a grey corrugated box and the shipment tumbles out in
clumps, righting itself in the current. On the return two flotillas collide
under the DJ and the little one swims upstream through the wreckage."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Adrift", "artist": "Grifta", "bpm": 170.0, "seconds": 333}
SWATCHES = {"bottle": "#008459", "sea": "#00e79b", "lemon": "#ffe304",
            "bill": "#ff4803", "zinc": "#7897ad", "foam": "#baffed", "chick": "#fff69b"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # A continuous distance along the U seen from the floor, and a second
    # channel behind. The top door and the two side rails have their own jobs.
    side = (abs(x) > .75) & (abs(z) > .74)
    path = np.flatnonzero((side | ((y < -.76) & (abs(z) > .74))))
    bow = (x + np.sign(x) * (1 + y))[path]
    sky = np.flatnonzero((y > .75) & (z > -.79))
    water = np.flatnonzero((y < -.74) | side)
    surf = abs(x[water]) + 1 + y[water] + .82 * (1 - z[water])
    return dict(score=Score(), song=Hero("lead", 335, 1040), g=g, path=path,
                bow=bow, far=z[path] < 0, depth=z[path], lane=g.lane[path].astype(np.float32),
                sky=sky, seam=(x[sky] + np.sign(x[sky]) * (1 - z[sky])),
                ribs=np.cos(21 * x[sky] + 16 * z[sky]) > -.04,
                skyface=z[sky] > .73, water=water, surf=surf, level=y[water], port=x[water],
                swell=3.7 * x[water] + 2.3 * z[water] + .3 * g.lane[water].astype(np.float32),
                coast=z[water] > -.2, chop=g.lane[water].astype(np.float32),
                tick=0, time=0., kick=9., snap=9., tide=0., flock=0., hop=9., pitch=.25,
                lead=-.4, aim=-.4, sign=1, sub=0., tilt=0., roll=0.)


def ink(rgb, idx, tone, amount):
    lit = np.flatnonzero(amount > .005)
    if lit.size:
        val = amount[lit]
        row = idx[lit]
        for k in range(3):
            rgb[row, k] += tone[k] * val


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["song"]
    s = st["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(tick=0, time=0., kick=9., snap=9., tide=0., flock=0., hop=9.,
                  pitch=.25, lead=-.4, aim=-.4, sign=1, sub=0., tilt=0., roll=0.)
    if s.drop:
        st.update(flock=0., tick=0, time=0.)
    elif e.beat:
        st["tick"] += 1
    st["time"] += b
    n, t = st["tick"], st["time"]
    odd, turn, act = n // 8 % 2, n // 16 % 2, s.scene % 5
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + b
    st["snap"] = 0. if e.snap or s.drop else st["snap"] + b
    st["hop"] += b
    if h.note:
        st["hop"], st["pitch"] = 0., h.pitch
        st["sign"] *= -1
        st["aim"] = (h.pitch - .38) * 1.72 + .41 * st["sign"]
    st["lead"] += (st["aim"] - st["lead"]) * (1 - np.exp(-b * 6))
    st["sub"] += (e.rumble - st["sub"]) * (1 - np.exp(-b * 7))
    bass = st["sub"]
    live = min(1., .08 + 4.4 * f.energy)
    spill = s.since < 10
    full = max(s.drive, s.storm)
    swarm = max(s.storm, .87 * s.drive) if s.drops else 0.
    second = s.drops >= 2
    hold = min(1., .14 + .107 * max(s.togo, 0.)) if not spill else 1.
    light = live * hold * (.98 if spill else .81 if s.drops else .62)
    st["tide"] += b * (.27 + .35 * full + .43 * bass)
    st["tilt"] += ((1 if turn else -1) - st["tilt"]) * (1 - np.exp(-b / 2))
    tide, tilt = st["tide"], st["tilt"]
    stomp = max(0., 1 - st["kick"] / .78)

    # Bottle green breakers. The bass lifts the waterline bodily. Kicks
    # send a foamy bow wave out past it and up the two front stanchions.
    w, x, y, u = st["water"], st["port"], st["level"], st["surf"]
    rise = -.44 + bass * .77 + .26 * np.sin(tide + st["swell"]) + tilt * x * .19
    if act == 2:
        rise += .2 * np.sin(tide * 2 + abs(x))
    depth = rise - y
    near = .47 + .53 * st["coast"]
    line = np.clip(1.6 - abs(depth) * 6, 0, 1)
    sea = (depth > .23) & (np.sin(7 * u + 4 * st["chop"] - tide + x * tilt) > .12)
    ink(rgb, w, c["bottle"], sea * light * near * (.69 + .37 * full))
    ink(rgb, w, c["sea"], line * light * near * (.65 + .39 * bass))
    if st["kick"] < 1.35:
        bow = u + x * .24 * tilt - st["kick"] * 2.78
        curl = np.clip((.39 - abs(bow)) * 8, 0, 1) * near * light * (.24 + .62 * full)
        ink(rgb, w, c["sea"], curl)
        ink(rgb, w, c["foam"], curl * (abs(bow - .21) < .08) * .68)

    # A steel door on a top corner. Claps shear it into sliding ribbed
    # panels. The hat catches the latch between them.
    r, seam, a = st["sky"], st["seam"], st["snap"]
    side = (-1 if odd else 1) * (1 if not second else -1)
    hinge = abs(seam - side * .95)
    if second or act == 3:
        hinge = abs(abs(seam) - .95)
    crack = min(1., a * 1.7)
    panel = (hinge < .53 + .29 * full) & (hinge > .23 * (1 - crack))
    plate = (.31 + .69 * st["ribs"]) * panel * (.33 + .45 * full)
    ink(rgb, r, c["zinc"], plate * light)
    if a < 1.:
        slash = np.clip((.33 - abs(hinge - a * 1.94)) * 9, 0, 1)
        ink(rgb, r, c["foam"], slash * light * (.24 + .71 * full) * (1 - .68 * a))
    ratchet = min(1., 3 * e.air) * max(0., 1 - abs(f.audio.beat - .5) * 5)
    ink(rgb, r, c["bill"], (abs(seam + side * .35) < .15) * ratchet * light)
    if spill:
        ink(rgb, r, c["lemon"], (hinge < .66) * (~st["ribs"]) * light * .87)

    # Individual toys do not stretch as they move. A few travel together,
    # followed by a long hole in the stream. Some are upended in the fall.
    p, v, back = st["path"], st["bow"], st["far"]
    front = ~back
    if swarm > .22:
        st["flock"] += b * ((.26, .38, .25, .41, .32)[act] + .22 * bass + .24 * stomp)
        flow = st["flock"]
        if spill or second and act % 2 == 0:
            route = 3 - abs(v) if not turn else abs(v)
        elif act == 1:
            route = abs(v) + .38 * np.sin(tide + v * 1.3)
        else:
            route = v * (1 if turn else -1)
        wobble = .057 * np.sin(tide * 2 + 4 * v + 3 * st["lane"])
        phase = (route - flow + .34 * back + wobble) * (1.20 if spill else 1.)
        slot = np.floor(phase / .88)
        local = phase - slot * .88
        bunch = ((slot + odd) % 4 != 2) | spill
        if not spill and act == 4:
            bunch &= (abs(v) < 1.75) | (v * side > 0)
        if not spill and act == 2:
            bunch &= (v * side < 0) | (abs(v) < 1.2)
        size = .27 + .075 * bass + .05 * spill
        if spill and not second:
            # The first box opens on the right and only then across the sill.
            bunch &= (v > 0) | (s.since > 2.3)
        power = bunch * (.36 + .64 * front) * light * swarm
        duck = (local < size) & (local > .035)
        bill = (local > size + .055) & (local < size + .17)
        ink(rgb, p, c["lemon"], duck * power * .74)
        ink(rgb, p, c["bill"], bill * power * .95)
    rgb *= s.light * (1 - .22 * h.level)

    # One misfit faces against the drift. A black wake cuts through the
    # other toys, leaving the bill and its much larger body legible.
    hop = min(1., st["hop"] / 1.27)
    jump = 4 * hop * (1 - hop)
    centre = st["lead"] + .34 * np.sin(.47 * tide) + jump * st["sign"] * (.35 + .66 * st["pitch"])
    if act == 3 or (s.calm > 7 and s.drops):
        centre = (1.48 + .49 * np.sin(tide) + .52 * jump) * st["sign"]
    gap = (v - centre) * (1 if turn else -1)
    if odd and s.drops and (full > .55 or h.on):
        gap = (abs(v) - abs(centre) - .38) * side
    wake = front & (abs(gap) < .50)
    rgb[p[wake]] *= .12
    glow = live * (.36 + .64 * hold) * s.hero_light * (.61 + .41 * h.level + .21 * jump)
    if s.calm > 12 and not h.on:
        glow *= .35
    ink(rgb, p, c["lemon"], front * (abs(gap + .09) < .26) * glow)
    ink(rgb, p, c["chick"], front * (abs(gap - .11) < .056) * glow * (.4 + .6 * jump))
    ink(rgb, p, c["bill"], front * (abs(gap - .326) < .095) * glow)

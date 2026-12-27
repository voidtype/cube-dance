"""Be No Rain. Sung notes gather a silver lining on the roof and release long
pewter streaks that evaporate a little lower each verse. The bass cracks open
apricot earth and the snare blows the cloud apart. At the drops the kick lifts
the sky, first in one piece, then crosswise, finally in two tiers of light."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Be No Rain", "artist": "High Contrast", "bpm": 173, "seconds": 221}
SWATCHES = {"rain": "#738bca", "silver": "#dcf4ff", "earth": "#f04525",
            "apricot": "#ff9950", "cloud": "#393479", "sun": "#ffe4ab"}


def setup(cube):
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    post = np.flatnonzero(cube.posts)
    roof = np.flatnonzero(~cube.posts & (y > 0) & (z > -.45))
    floor = np.flatnonzero(~cube.posts & (y < 0) & (z > -.42)
                           & (~cube.corners | cube.diagonals))
    # Across the eaves and down each side. On the floor the ground is
    # divided into plates with unequal gaps and staggered ends.
    line = x + np.sign(x) * np.maximum(0, .76 - z)
    faults = line + .047 * np.sin(17 * line) + .13 * lane
    return dict(score=Score(), hero=Hero("voice", 335, 760),
                post=post, height=(y[post] + .77) / 1.54, side=np.sign(x[post]),
                front=z[post] > 0, lane=lane[post], roof=roof, sky=line[roof],
                cloud=lane[roof], sky_z=z[roof], floor=floor, line=line[floor],
                upper=cube.corners[roof], lower=cube.corners[floor],
                lace=cube.diagonals[roof], cracks=cube.diagonals[floor],
                earth=z[floor], fault=np.abs(np.sin(faults[floor]*6.3)),
                note=0, pitch=.45, wind=0., kick=5., snap=5., drops=[], lift=0.)


def ink(rgb, ix, a, ca, b, cb, d, cd):
    for k in range(3):
        rgb[ix, k] += a * ca[k] + b * cb[k] + d * cd[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(note=0, pitch=.45, wind=0., kick=5., snap=5., drops=[], lift=0.)
    st["wind"] += db * (.21 + .24 * e.air)
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + db
    st["snap"] = 0. if e.snap else st["snap"] + db
    wind, kick, snap = st["wind"], st["kick"], st["snap"]
    lift = min(1., max(0., (12 - s.since) / 4))
    heat = max(lift, s.drive)
    st["lift"] += (max(lift, s.storm * heat) - st["lift"]) * (1 - np.exp(-db / .45))
    hot = st["lift"]
    act, swing, shade = s.scene % 4, e.beats // 8 % 2, e.beats // 16 % 2
    light = (.32 + .68 * min(1., 3*f.energy)) * s.light * min(1., .28 + s.togo / 10)
    voice = (.45 + .55 * min(1., 3*f.energy)) * s.hero_light
    if h.note:
        st["pitch"] = h.pitch
        st["note"] += 1
    if h.note or (e.beat and (heat > .55 or e.beats % 2 == 0)):
        st["drops"] = st["drops"][-3:] + [[0., 1 if st["note"] % 2 else -1,
                                            .37 + .38 * h.pitch, float(h.note)]]
    # The brightest edge of the cloud jumps to the pitch of each syllable.
    x, z, lane = st["sky"], st["sky_z"], st["cloud"]
    here = (st["pitch"] - .38) * 1.65 + .14 * np.sin(wind)
    if shade:
        here = -here
    distance = np.abs(x - here + .14 * (lane - .5))
    if act == 2:
        distance = np.abs(np.abs(x) - .24 - abs(here))
    lip = np.clip((.16 + .27*h.level - distance) * 14, 0, 1)
    lip *= (z > .16) * (1 - .6 * lane)
    cloud = np.clip((.38 + .09*heat - np.abs(x + .65*np.sin(.6*wind) + .3*lane))*9, 0, 1)
    cloud *= (z > .12) & ~st["upper"]
    lip *= ~st["upper"] | st["lace"]
    # Snare pushes the two halves of the roof apart, exposing the corners.
    gust = np.clip((.4 - np.abs(np.abs(x) - .17 - 1.85*snap))*8, 0, 1)
    gust *= .16 + heat * .36
    gust *= ~st["upper"] | ((x > 0) == (st["note"] % 2))
    rim = np.clip((.43 - np.abs(np.abs(x) - 1.04))*9, 0, 1) * (z > .45)
    glow = hot * rim * (.35 + .47 * e.air) * st["lace"]
    ink(rgb, st["roof"], light * (cloud * .53 + gust), c["rain"],
        voice * lip * (.26 + .99*h.level), c["silver"], light * glow, c["sun"])

    # Earth opens out from the centre with the sub. Small pieces buckle
    # as the drum rolls into them, well before the rain can get there.
    x, z = st["line"], st["earth"]
    dry = (st["fault"] > (.78 - .21*e.rumble)) & ~st["lower"]
    reach = .56 + .67*e.rumble + .47*heat
    earth = dry * (np.abs(x + .23*np.sin(wind)) < reach) * (z > -.28)
    fault = np.clip((.41 - np.abs(np.abs(x) - (1.2 if swing else .1) -
                                    (-1 if swing else 1) * kick * 1.6))*10, 0, 1)
    fault *= (np.abs(x) < 1.35)
    sun = (z > .58) * st["cracks"] * (.16 + .72*hot)
    ink(rgb, st["floor"], light * earth * (.32 + .64*e.rumble), c["earth"],
        light * fault * (.29 + .47*heat), c["apricot"], light * sun, c["earth"])

    # Streaks are individual, skewed by wind, with long tails and sharp tips.
    y, lane, side, front = st["height"], st["lane"], st["side"], st["front"]
    floor = max(.09, .47 - .085 * min(s.opened // 32, 5) - .16 * s.drops)
    rain = np.zeros_like(y)
    tip = np.zeros_like(y)
    for drop in st["drops"]:
        drop[0] += db
        age, bank, speed, sung = drop
        at = 1.04 - age * speed * (.81 + .44*lane) - .12 * side * np.sin(wind)
        tail = y - at
        fall = np.clip(1 - tail / (.33 + .32*sung), 0, 1) * np.clip(1 + tail*36, 0, 1)
        weight = np.clip((y - floor)*7, 0, 1) * ((side == bank) | (lane < .31 + .28*heat))
        weight *= (front | ((hot > .5) & (side == bank))) * (1 - .34 * hot)
        np.maximum(rain, fall * weight, out=rain)
        np.maximum(tip, (np.abs(tail) < .055) * weight * sung, out=tip)
    st["drops"] = [d for d in st["drops"] if d[0] < 4.5]
    # Apricot thermals catch the falling streaks. The first gust holds the
    # collision high for a bar, then kicks redraw its path up the posts.
    lag = (.25 * (side > 0) if s.drops == 2 else .08*lane)
    if act == 1 or act == 3:
        lag = lag + .19 * (side == (1 if swing else -1))
    crest = .08 + (kick - lag) * (1.12 + .22*heat)
    rise = np.clip((.18 + .10*hot - np.abs(y - crest))*10, 0, 1)
    if s.drops >= 3 or act == 3:
        rise = np.maximum(rise, np.clip((.13 - np.abs(y - crest + .49))*12, 0, 1))
    if s.since < 8:
        tide = .09 + .85 * ((s.since - lag) * .5 % 1)
        rise = np.maximum(rise, np.clip((.29 - np.abs(y - tide))*8, 0, 1))
    rise *= (front | ((hot > .55) & ((side > 0) == swing))) * (.08 + .53*heat)
    rain *= np.where(front, 1., .53)
    ink(rgb, st["post"], light * rain, c["rain"], light * rise, c["apricot"],
        voice * tip + light * rain * rise, c["silver"])

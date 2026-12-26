"""Two tears bend round the front from opposite sides. Each sung phrase tugs their
bright tips closer, pulling longer tails of blue and pink behind them. In the break
only a pair of fine arcs and the last syllable remain. At the chorus they quiver a
hair apart, then recoil out through the corners. The next time they meet at the
floor, with a second pair coming the other way in the glass behind them."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Cry for You - Darren Styles Remix", "artist": "September/Darren Styles", "bpm": 144.0, "seconds": 326}
SWATCHES = {"tear": "#009dff", "sweet": "#ff126d", "ice": "#91ebff", "sugar": "#ffb5d1",
            "depth": "#3130f8", "jam": "#b30871"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unfold each half of a face from twelve to six. Across the truss the
    # slightly different radii of the strips bow the leading edge of the tear.
    rail = (np.abs(z) < np.minimum(abs(x), abs(y))) & ~g.corner
    arc = np.arctan2(np.abs(x), y) * (2 / np.pi)
    bow = 0.07 * (np.maximum(abs(x), abs(y)) - .92) / .08
    faces = []
    for sign in (-1, 1):
        for far in (False, True):
            i = np.flatnonzero((x * sign > 0) & ~rail & ((z < 0) == far))
            faces.append((i, arc[i], bow[i], sign, far))
    ribs = np.flatnonzero(rail)
    return dict(score=Score(), hero=Hero("voice", 360, 1040), faces=faces, ribs=ribs,
                back=(1-z[ribs])*.5, high=y[ribs] > 0, right=x[ribs] > 0,
                kick=5., clap=5., clock=0., pull=0., count=0, low=0., hat=0., air=0.)


def ink(rgb, idx, strength, colour):
    for j in range(3):
        rgb[idx, j] += strength * colour[j]


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(kick=5., clap=5., clock=0., pull=0., count=0, low=0., hat=0., air=0.,
                 hero=Hero("voice", 360, 1040))
    h = t["hero"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    live = min(1., f.energy * 3.3)
    t["clock"] += dt
    if s.drop:
        t["clock"] = 0.
        t["count"] = 0
    t["kick"] = 0. if e.kick or s.drop else t["kick"] + dt
    t["clap"] = 0. if e.snap or s.drop else t["clap"] + dt
    t["hat"] = max(t["hat"] * np.exp(-dt/.17), min(1., 8 * (e.air - t["air"])))
    t["air"] = e.air
    t["low"] += (e.rumble - t["low"]) * (1-np.exp(-dt/.15))
    if h.note:
        t["count"] += 1
        t["pull"] = 1.
    t["pull"] *= np.exp(-dt/.41)
    phrase = int(t["clock"] // 8)
    mirror = (s.drops % 2 == 0) ^ bool((phrase // 2) % 2)
    flip = (phrase + s.drops // 2) % 2
    open_up = max(0., min(1., (10 - s.since) / 2))
    go = max(s.drive, open_up)
    bass = t["low"] * go
    tension = min(1., max(0., s.togo / 8))
    gain = live * (.28 + .72 * tension) * (1 + .21 * open_up)
    # Approach slowly, turn sharply. Successive approaches cost another
    # fraction of the space between the tips.
    period = (8., 4., 4., 2.)[(phrase // 4) % 4] if go > .45 else 8.
    cycle = (t["clock"] / period) % 1.
    reach = .5 - .5 * np.cos(2*np.pi*cycle)
    gap = .30 - .22 * min(1., (t["count"] % 16) / 15)
    u = gap + (1.18-gap)*(1-reach) - .21*t["pull"] - .14*h.level
    u = max(.036, u)
    if s.since < 1.25:
        u = .022 + .012*np.sin(16*s.since)
    elif s.since < 3.25:
        u = .022 + 1.45*np.sin(np.pi*(s.since-1.25)/4)**2
    elif s.since < 4:
        u = 1.47 + (u-1.47)*(s.since-3.25)/.75

    # Kick pours out along the lower returns, snare reels in the upper ones.
    d = t["back"]
    beat = np.clip(1.25 - t["kick"]*1.4, 0, 1)
    snap = np.clip(1.15 - t["clap"]*1.35, 0, 1)
    span = .09 + .19*bass + .09*open_up
    floor = (np.abs(d - (.13 + .97*t["kick"])) < span) * (.22+.59*beat)
    roof = (np.abs(d - (.89 - 1.14*t["clap"])) < span) * (.21+.60*snap)
    ribs = np.where(t["high"], roof, floor)
    surge = (d < .07 + .12*bass + .13*open_up) * (.22 + .26*bass)
    for side, shade in ((False, "tear"), (True, "sweet")):
        ink(rgb, t["ribs"], (ribs + surge)*(t["right"] == (side ^ flip))*go, c[shade])
    ink(rgb, t["ribs"], (np.abs(d-.70)<.10)*t["high"]*t["hat"]*go, c["ice"])
    rgb *= s.light * gain

    for i, arc, bow, sign, far in t["faces"]:
        pink = (sign > 0) ^ flip
        invert = mirror ^ (far and (s.drops >= 2 or phrase % 2 == 1))
        a = 2-arc if invert else arc
        # Two reflections separate at the bend. The rear tips answer a beat late.
        tip = u if not far else .27 + .80*(.5-.5*np.cos(2*np.pi*(cycle-1/period)))
        offset = (.07 + .13*h.pitch)*sign if phrase % 2 and s.since > 4 else 0.
        trail = a - max(.024, tip + offset) + bow * min(1., tip*3)
        length = (.32 + .16*go + .25*bass + .29*open_up + .13*h.level) * (.59 if far else 1.)
        strength = (.20+.23*go if far else .93) * gain
        body = np.clip((length-trail)*14, 0, 1) * (trail > .09)
        body *= np.clip(1.12 - .82*trail/length, .22, 1)
        cut = np.abs(trail - length*(.50+.19*np.sin(3*cycle+sign))) < .042
        body *= ~cut
        ink(rgb, i, body * strength * s.light * (1-.24*h.level), c["sweet" if pink else "tear"])
        # A heel on the other end springs away from each kick and snap.
        age = t["kick"] if not invert else t["clap"]
        heel = np.abs(2-a - (.10 + 1.4*age)) < (.09+.095*bass+.06*open_up)
        if not far:
            ink(rgb, i, heel * strength * go * s.light * max(0.,1.05-age), c["jam" if pink else "depth"])
        eye = np.clip(((.115+.078*h.level+.045*t["pull"]+.038*open_up)*(.58 if far else 1.)-trail)*28,0,1)*(trail>=0)
        ink(rgb, i, eye * strength * (.48+.43*h.level+.24*t["pull"]+.09*open_up) * s.hero_light,
            c["sugar" if pink else "ice"])

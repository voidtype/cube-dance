"""A violet hip scarf with a great acid buckle. Each note shoves the buckle to a new
corner, tugging a diagonal fold through the depth of the cube. Bass throws one hip up, kicks stamp the opposite
heel and claps flick both ends of the scarf. The drops open into scissors, a handstand,
a double belt and a final mirrored shimmy. Just the swinging belt remains in the break."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Baby Shake It", "artist": "Macon", "bpm": 151, "seconds": 190}
SWATCHES = {"sash": "#8300ff", "acid": "#baff00", "heel": "#fe0582", "coin": "#dcffce"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T
    # Unfold the upper and lower halves of the front into two long ribbons.
    rail = cube.rails & (np.abs(x) < 1.001) & (np.abs(z) > .99)
    face = np.flatnonzero((g.post | rail) & (z > 0))
    leg = np.flatnonzero(g.post)
    side = np.flatnonzero(cube.rails & ~rail)
    corner = np.flatnonzero(g.corner)
    u = np.where(g.post[face], np.sign(x[face]) * (2.24 - np.abs(y[face])), x[face])
    fabric = np.flatnonzero(~g.corner)
    return dict(cloth=(fabric, g.x[fabric], g.y[fabric], g.z[fabric]), score=Score(), hook=Hero("lead", 330, 650),
                belt=(face, u, y[face] > 0), legs=(leg, y[leg], np.sign(x[leg]), z[leg] > 0),
                fringe=(side, z[side], np.sign(x[side]), y[side] > 0),
                corners=(corner, np.sign(x[corner]), y[corner] > 0, z[corner] > 0, cube.diagonals[corner]),
                start=0, shake=1, want=.45, pos=0., lag=0., strength=0.,
                hip=0., foot=1, age=9., snap=9., step=0., phase=0.)


def draw(rgb, pixels, colour, amount):
    k = np.flatnonzero(amount > .012)
    if k.size:
        value, select = amount[k].astype(np.float32), pixels[k]
        for i in range(3):
            rgb[select, i] += value * colour[i]


def render(f, rgb):
    t, c = f.state, f.colour
    h = t["hook"]
    s = t["score"].follow(f, h)
    a, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        t.update(start=0, shake=1, want=.45, pos=0., lag=0., strength=0., hip=0.,
                 foot=1, age=9., snap=9., step=0., phase=0.)
    if s.drop:
        t.update(start=a.beats, foot=-1, shake=-1)
    n = a.beats - t["start"]
    turn, cross, style = n // 8 % 2, n // 16 % 2, n // 32 % 3
    # Count distinct choruses so a cue straight to the last section still gets the duet.
    count = s.drops
    phrase = f.track.phrase if f.track else None
    if phrase and getattr(f.track, "phrases", ()):
        last, count = "", 0
        for section in f.track.phrases:
            count += int(section.kind == "chorus" and last != "chorus")
            last = section.kind
            if section == phrase:
                break
    inverted = count == 2 or (count >= 4 and cross)
    twin = count >= 3 or (count > 0 and style == 2)
    bloom = min(1., max(0., (12 - s.since) / 4))
    go = max(s.drive, bloom)
    quiet = phrase and phrase.kind in ("up", "down")
    sparse = quiet or count == 0
    if quiet:
        go *= .34
    elif count == 0:
        go *= .81
    t["phase"] += dt
    t["age"] += dt
    if a.kick or s.drop:
        t["foot"] *= -1
        t["age"] = 0.
    t["snap"] = 0. if a.snap else t["snap"] + dt
    kick = np.exp(-3.1 * t["age"])
    clap = np.exp(-3.9 * t["snap"])
    # The sub pulls the hip across after the stamp. A loose chain takes longer to catch up.
    t["hip"] += (a.rumble * (1 - .89 * kick) - t["hip"]) * (1 - np.exp(-dt * 12))
    t["step"] += (t["foot"] - t["step"]) * (1 - np.exp(-dt * 7))
    hip = t["step"] * t["hip"] * go
    if h.note:
        t["shake"] *= -1
        t["want"] = t["shake"] * (.15 + .66 * h.pitch) * (1 - 2 * turn)
    t["strength"] = 1. if h.note else t["strength"] * np.exp(-dt * 2.5)
    t["pos"] += (t["want"] - t["pos"]) * (1 - np.exp(-dt * 16))
    t["lag"] += (t["pos"] - t["lag"]) * (1 - np.exp(-dt * 4))
    sway = .32 * hip + .25 * np.sin(t["phase"] * 1.57) * (1 - go)
    if style == 1:
        sway *= -1
    hat = max(0., 1 - 5.5 * abs(f.audio.beat - .53)) * min(1., 2.6 * a.air)
    lead = max(t["strength"], h.level)
    alive = min(1., 3.5 * f.energy)
    pull = min(1., max(.23, s.togo / 8))

    # Alternating heel and raised knee. On a cross step they pass each other in midair.
    i, y, sign, front = t["legs"]
    v = -y if inverted else y
    planted = sign == t["foot"]
    ankle = -.53 - .36 * sign * t["step"] + .28 * t["hip"]
    if cross:
        ankle = ankle + sign * .38 * (1 - kick)
    gap = np.abs(v - ankle)
    force = go * np.where(front, 1., .49) * (front | (planted & (bloom > .5)))
    draw(rgb, i, c["heel"], (gap < .14 + .23 * kick + .12 * bloom) * force * (.66 + .38 * kick))
    draw(rgb, i, c["acid"], (np.abs(gap - .26) < .055) * planted * force * (.35 + .64 * kick))
    knee = .25 + .48 * hip * sign
    draw(rgb, i, c["sash"], (np.abs(v - knee) < .14 + .18 * t["hip"]) * force * (.52 + .38 * t["hip"]))

    # Underside of the heel, then a clap on the other half of the frame.
    i, u, top = t["belt"]
    upper = top != inverted
    feet = u * t["foot"] if not turn else np.abs(u)
    heel = np.abs(feet - (.93 - .89 * min(1., t["age"] * 1.6)))
    draw(rgb, i, c["heel"], ~upper * (heel < .24 + .23 * kick) * go * (.52 + .51 * kick))
    slit = np.abs(np.abs(u) - (.28 + min(1.7, 2.8 * t["snap"])))
    draw(rgb, i, c["coin"], (slit < .31) * upper * clap * go)
    # Pull one long piece of cloth diagonally around the truss. The back
    # follows the front a little late and snaps high on the clap.
    j, x, y, z = t["cloth"]
    high = 1 if not inverted else -1
    knot = 1 if t["pos"] >= 0 else -1
    centre = high * (.48 + .21 * bloom + .24 * t["lag"] * x)
    slope = (.32 + .23 * lead) * (1 if not cross else -1)
    bend = .5 * (1 - z)
    flutter = .24 * np.sin(t["phase"] * 2.5 - bend * 3.6)
    line = centre + x * (.39 * hip + slope * t["pos"]) + bend * (flutter + .55 * clap - .49) + sway
    width = .21 + .18 * go + .09 * bloom
    gap = np.abs(y - line)
    # A second fold in the returning chorus, separated by black.
    if twin and go > .5:
        gap = np.minimum(gap, np.abs(y + .95 * line + .28 * x))
    cloth = np.clip((width - gap) * 15, 0, 1)
    shade = np.clip(.73 + .21 * z + .18 * lead - .34 * gap, .2, 1.)
    draw(rgb, j, c["sash"], cloth * shade)
    draw(rgb, j, c["coin"], (np.abs(gap - width + .075) < .045) * (.24 + .62 * hat) * go)

    # The buckle holds the front rail to one corner. Notes pull fabric
    # taut in from that corner before the trailing edge catches up.
    u0 = 1.13 * knot
    d = np.abs(u - u0)
    fasten = upper & (d < .78 + .82 * go + .46 * abs(t["lag"]))
    draw(rgb, i, c["sash"], fasten * (.48 + .37 * go))
    tongue = np.abs(d - (.18 + (1 - lead) * .58)) < .11
    draw(rgb, i, c["coin"], tongue * fasten * (.25 + .74 * lead))
    # One tassel snaps away into depth, lighting the far return last.
    j, zz, sign, top = t["fringe"]
    fall = (.12 + .35 * t["hip"] + .40 * clap + .13 * bloom)
    tail = (sign == knot) & (top != inverted) & (zz > 1.1 - 2.25 * fall)
    draw(rgb, j, c["sash"], tail * go * (.57 + .29 * clap))
    draw(rgb, j, c["coin"], (zz < 1.29 - 2.25 * fall) * tail * go * (.24 + .66 * hat))
    rgb *= alive * s.light * pull * (1 - .17 * lead) * (.88 + .3 * bloom)

    j, side, top, front, diagonal = t["corners"]
    one = (side == knot) & (top != inverted) & front
    light = alive * s.hero_light * (.18 + .82 * pull)
    draw(rgb, j, c["acid"], one * ~diagonal * light * (.53 + .49 * lead))
    draw(rgb, j, c["coin"], one * diagonal * light * t["strength"])

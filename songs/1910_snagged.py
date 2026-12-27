"""A nail behind the left shoulder catches a plum thread. Follow it along
the top to the striped cuff walking away, two steps forward and one slip
back. Fox's syllables tug a pearl through the stitches towards the nail.
The first hard pull gathers a whole sleeve across the lintel. On the return
another catches from below, the two cuffs straining in opposite directions.
In the break the knit runs out and the thread still hasn't broken."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wont Let Me Go (feat. Lenzman & Fox)", "artist": "Tokyo Prose", "bpm": 174.01, "seconds": 293}
SWATCHES = {"wool": "#980e88", "plum": "#e12894", "silk": "#ff884f",
            "pearl": "#ffe3c0", "rib": "#5325bd"}
KNOBS = {"stretch": Knob(1, .45, 1.45), "pleats": Knob(1, .55, 1.55)}
PADS = {"tug": Pad("fire", "pearl"), "snag": Pad("toggle", "plum")}


def setup(cube):
    # One continuous measure around the front, clockwise from the nail side.
    x, y, z = (cube.xyz / 1.3).T
    front = np.flatnonzero((z > .7) & (cube.posts | cube.corners | (np.abs(x) < np.abs(z))))
    a, b = x[front], y[front]
    u = np.where(np.abs(a) > np.abs(b), np.where(a > 0, 3-b, 7+b),
                 np.where(b > 0, 1+a, 5-a)) * .5
    depth = np.flatnonzero(cube.rails & (np.abs(z) < np.abs(x)))
    return dict(score=Score(), voice=Hero("voice", 285, 745), front=front, u=u.astype(np.float32),
                out=(z[front] > .93), depth=depth, d=(1-z[depth])*.5,
                high=y[depth] > 0, left=x[depth] < 0,
                pin=np.flatnonzero(cube.corners & (z<0) & (x<0) & (y>0) & ~cube.diagonals),
                seam=np.flatnonzero(cube.posts & (z<0) & (x<0) & (y>.05) & (x<-.93)),
                clock=0., step=0, foot=9., yank=9., cuff=1., slack=0., bass=0.,
                knots=[], hand=0, start=0, chorus=0)


def dye(rgb, where, colour, light):
    j = np.flatnonzero(light > .01)
    rgb[where[j]] += colour * light[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(clock=0., step=0, foot=9., yank=9., cuff=1., slack=0., bass=0.,
                 knots=[], hand=0, start=0, voice=Hero("voice", 285, 745))
    h = v["voice"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    v["clock"] += db
    t = v["clock"]
    if s.drop:
        v.update(start=e.beats, step=0, foot=0., yank=0.)
        v["chorus"] = s.drops
        if f.track and f.track.phrase:
            v["chorus"] = sum(p.kind == "chorus" and (not m or f.track.phrases[m-1].kind != "chorus")
                              for m,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.16*s.span)
    n = e.beats-v["start"]
    if e.kick:
        v["step"] += 1
        v["foot"] = 0.
    else:
        v["foot"] += db
    if e.snap or f.pad["tug"].pressed:
        v["yank"] = 0.
    else:
        v["yank"] += db
    k, j = v["foot"], v["yank"]
    pull = np.exp(-j/.46)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-db/.18))
    low = min(1., v["bass"])
    wide = max(0., min(1., (11-s.since)/3))
    go = max(s.drive, wide)
    if not s.drops and s.opened < 44:
        go *= .33+.67*s.opened/44
    double = (v["chorus"] >= 2 and (s.scene%3 == 0 or wide) and (go>.55)) or f.pad["snag"].active
    # The hand advances in irregular steps. A backbeat yanks it back,
    # and after eight steps the loose length has to be taken up again.
    stride = (0., .25, .5, .38, .66, .87, .73, 1.)[v["step"]%8]
    if n//16%2:
        stride = 1-stride
    target = 1.04 + (.32+.3*np.sin(t*.4))*(1-go) + go*(.38+1.57*stride)
    if s.togo < 12:
        target = 1.15 + .15*s.togo
    if wide:
        target = 1. + min(1., s.since/3)**2*(1.72+.37*np.sin(t*1.57))
    v["cuff"] += (target-v["cuff"])*(1-np.exp(-db/(.16 if wide else .32)))
    v["slack"] += (pull-v["slack"])*(1-np.exp(-db/.12))
    end = np.clip(v["cuff"]-.45*v["slack"]*f.knob["stretch"], .69, 3.51)
    if h.note or f.pad["tug"].pressed:
        v["hand"] += 1
        v["knots"] = v["knots"][-3:]+[[0., end, .72+.69*h.pitch, v["hand"]]]
    u, i, d = v["u"], v["front"], v["d"]
    # From the nail to the front shoulder. Bass displaces alternating
    # rows of yarn. The far end of the thread never leaves its pin.
    rgb[v["pin"]] += c["silk"]*(.39+.4*low)
    rgb[v["seam"]] += c["wool"]*.66
    dye(rgb, v["depth"], c["plum"], (v["high"] & v["left"] & (f.cube.xyz[v["depth"],1]>1.2))*(.42+.39*low))
    wave = np.sin(18*u-5*t+3*low)
    yarn = (u < end-.5-.56*go)*np.where(v["out"], .34+.23*low, .44*(wave>1.05-.28*low))
    dye(rgb, i, c["plum"], yarn)
    # The sleeve is rib knit. The raised stitches bunch tightly behind
    # the cuff and the purl stitches show on the inside of each fold.
    for side in range(2 if double else 1):
        path = u if not side else (4-u)%4
        wrist = end if not side else 1.05+.84*(1-stride)+.28*pull
        gap = wrist-path
        length = .48+.49*go+.19*low+.31*wide
        gather = 1+.47*wide+.38*pull+.18*np.sin(.78*t)
        phase = (gap*(3.4 if s.scene%2 else 4.3)*gather + .067*wave*low)*f.knob["pleats"]
        rib = np.cos(6.283*phase)
        fabric = (gap > .14) & (gap < length)
        dye(rgb, i, c["rib"] if not side else c["wool"], fabric*(.42+.37*go)*(rib < -.93)*v['out'])
        dye(rgb, i, c["silk"] if wide else c["plum"], fabric*(rib>.47)*(.58+.36*go))
        band = (np.abs(gap)<.085) | (np.abs(gap-.177)<.025)
        rgb[i[band]] = c["silk"]*(.63+.34*h.level)
        rgb[i[np.abs(gap)<.036]] = c["pearl"]*(.69+.31*h.level)
    # Feet plant on the floor, then spring up the posts. The snare
    # takes the crease over both shoulders and down the side seams.
    dist = np.abs(u-2.5)
    if k < 1.4:
        heel = np.clip((.161+.047*low-np.abs(dist-1.21*k))*18,0,1)
        dye(rgb, i, c["rib"], heel*go*1.1)
        dye(rgb, i, c["silk"], heel*go*(dist < 1.21*k-.13))
    ridge = np.abs(d-min(1.,j*.96)) < .17
    ribbing = np.cos(d*20-4*t+3*low) > .91-.14*low
    dye(rgb,v["depth"],c["wool"], ribbing*(.05+.85*go)*(v['high'] | (n//8%2 == 1))*(d<.64)*(.58+.52*low))
    dye(rgb,v["depth"],c["silk"], ridge*v["high"]*go*max(0.,1.25-j))
    crease = np.abs(np.abs(u-.5)-j*.94)
    dye(rgb,i,c["silk"], (crease<.109)*max(0.,1.2-j)*(.26+.7*go))
    if wide:
        # First pull packs the entire top, then the folds slip apart.
        fold = np.cos(6.283*(u*(8-3*min(1.,s.since/6))-s.since*.54))
        dye(rgb,i,c["plum"], (u<1.1)*wide*(fold>.64)*.69)
        dye(rgb,v["depth"],c["plum"], wide*(~ribbing)*(.64+.25*low)*(d<.44))
    rgb *= s.light*(.26+.74*np.clip(s.togo/8,0,1))*(1-.24*h.shine)
    # A pearl thrown back along the yarn for each syllable.
    for knot in v["knots"]:
        age, origin, speed, hand = knot
        knot[0] += db
        at = origin-age*speed
        along = (4-u)%4 if double and hand%2 else u
        delta = along-at
        head = np.clip((.105-np.abs(delta))*26,0,1)
        tail = np.clip(1-delta/.32,0,1)*(delta>.11)
        dye(rgb,i,c["pearl"],(head+.24*tail)*s.hero_light)
        if at < .15:
            dye(rgb,v["depth"],c["pearl"],(np.abs(d+at)<.12)*v["high"]*v["left"]*s.hero_light)
    v["knots"] = [a for a in v["knots"] if a[0]*a[2] < a[1]+1.14]
    rgb *= min(1., .21+3*f.energy)

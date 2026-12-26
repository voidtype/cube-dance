"""Lying Low. The bottom of the cube is a barrow, breathing once a bar.
Each picked note cuts out a spadeful of turf. Underneath, the king opens two
bronze eyes on the front rail and follows the tune with his pupils. The kick
breaks the earth outwards, the snare throws chips off the cut, and the bass
works the lids. The turf grows back over him in the break. On waking again he
wears a crown of three teeth between the eyes. Even that stays below the knee."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lying Low", "artist": "Metronomy", "bpm": 122.11, "seconds": 236}
SWATCHES = {"moss": "#69ba18", "loam": "#198c34", "bud": "#d1ed57",
            "bronze": "#e46b16", "coin": "#ffc249", "flint": "#ffefae"}


def setup(cube):
    x, y, z = cube.xyz.T
    ground = np.flatnonzero(y < -.73)
    # Keep the face on its own two long strips, one lid above the other.
    face = cube.rails[ground] & (z[ground] > .96)
    soil, lids = ground[~face], ground[face]
    X, Z, H = x[soil], z[soil], y[soil]+1.30
    # Distance round the earthwork from the centre of the front sill.
    ridge = abs(X) + 1.30 - Z
    ridge = np.where(Z < -1., 5.2-abs(X), ridge).astype(np.float32)
    return dict(score=Score(), tune=Hero("lead", 350, 755), soil=soil, front=Z>0.,
                d=ridge, h=H, right=X>0., cut=cube.diagonals[soil],
                knobs=cube.corners[soil], lids=lids, x=x[lids], top=y[lids]>-1.15,
                roots=np.sin(13*X+7*Z+11*H)*.047 + np.sin(27*Z-18*X)*.025,
                time=0., kick=9., chip=9., pick=9., start=0, gaze=0., side=0, notch=0)


def band(d, r):
    return np.clip(55*(r-abs(d))+.5, 0, 1)


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["tune"]
    s = w["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(time=0., kick=9., chip=9., pick=9., start=0, gaze=0., side=0, notch=0)
    if s.drop:
        w["start"] = e.beats
    w["time"] += dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["chip"] = 0. if e.snap else w["chip"]+dt
    w["pick"] += dt
    if h.note:
        w["side"] = 1-w["side"]
        w["pick"] = 0.
        w["gaze"] = np.clip((h.pitch-.43)*.44, -.14, .14)
        w["notch"] = (w["notch"] + 1 + int(3*h.pitch)) % 6
    t, k, a, p = w["time"], w["kick"], w["chip"], w["pick"]
    block = (e.beats-w["start"])//8
    second = s.drops >= 2
    fresh = max(0., min(1., 13.-s.since))
    drive = max(fresh, s.drive)
    air = min(1., 3.8*f.energy)
    bass = min(1., .72*e.rumble + .51*f.audio.bass)
    wake = max(fresh, min(1., 1.32*s.storm) * drive) if s.drops else 0.
    before = .2+.8*min(1., max(0., s.togo)/8.) if s.since>16 else 1.
    breath = .5 - .5*np.cos(np.pi*.5*t)
    thrust = max(0., 1.-k*1.4)
    # A domed bank of turf. One flank bucks up to the kick. Lichen and
    # exposed roots are coherent along the cuts, never random points.
    d, y, front, right = w["d"], w["h"], w["front"], w["right"]
    bank = .185 + .13*breath + .12*drive + .055*bass + .055*fresh
    bank = bank + w["roots"] - .024*d + .095*thrust*drive
    bank += .04*np.sin(4.4*d - t*1.57 + right*3.14)
    flank = (right == bool(w["side"]))
    if block%2:
        flank = ~flank
    nick = 1.06 + .107*w["notch"]
    bite = band(d - nick - .42*p,.135)*flank*max(0.,1.-p/.88)
    bed = np.clip((bank-y)*24+.5,0,1) * (1-.93*bite)
    leaf = (.61+.31*bass+.16*breath) * (.97+.03*front)
    grass = bed * leaf * (.92+.08*w["cut"])
    shade = np.clip((bank-y)*5, 0, 1)
    colour = c["moss"] + (c["loam"]-c["moss"])*shade[:,None]
    light = colour * grass[:,None]
    # Tufts left standing on the two shoulders. A low note pushes the
    # roots sideways across each corner, a high one prises them apart.
    rake = np.sin(d*18 + 8*y + w["roots"]*5 + 3.5*bass + .8*t)
    slits = (rake > .48) & (y < bank+.07) & w["knobs"]
    light += (slits*(.12+.22*drive+.11*thrust))[:,None]*c["moss"]
    if wake > .01:
        # Once awake he turns towards one speaker, then the other.
        brow = band(y - .33 - .15*bass + .085*flank,.068) * front
        light += (brow*wake*(.45+.4*flank))[:,None]*c["coin"]
    # Roots threading the two flanks at ground level. Groups of three
    # emerge from each buried corner, closing up as the low end grows.
    root = band(((d-.25*breath)*1.44)%1-.5, .22+.18*bass)
    runners = ((y < .105) | (w["cut"] & ~front)) * (1-front*.65)
    light += (runners * (.28+.24*root+.14*drive))[:,None]*c["loam"]
    # Kick opens faults along the two sides, or pulls them back to the
    # front. The roots turn to bronze as the fault passes.
    inward = (block//2 + int(second)) % 2 and not fresh
    shock = band(d - (3.8-3.2*k if inward else 1.12+3.3*k), .36+.14*bass)
    surge = shock * max(0., 1.-.79*k)*drive * (y < bank+.15)
    light += surge[:,None] * (c["bronze"] if wake>.4 else c["moss"])
    # The crossed lacing below the eyes splits open. A loose slab rides
    # the snare up the bottom of a post and settles back into the hill.
    joint = w["cut"] & (front | second)
    split = joint * wake * (.38+.51*bass) * (abs(d-1.3) < .08+.31*bass+.14*fresh)
    light *= (1.-.85*split)[:,None]
    light += split[:,None]*c["bronze"]
    hang = min(1., a/1.1)
    flight = .12 + 1.66*hang*(1.-hang)
    shards = band(y-flight,.085) * (front | flank) * (w["knobs"] | (y>.30))
    light += (shards * (1-hang**2) * drive * .81)[:,None]*c["bud"]
    chip = band(d-nick-.42*p-.13,.085)*flank*max(0.,1.-p/.68)
    light += (chip * (y < bank+.11) * (.63+.53*h.level))[:,None] * c["flint"]
    if second or s.scene%3 == 2:
        # Unearth a tessellated border on alternate bars.
        stones = band((d*2.6 - .23*t)%1.-.5,.2) * (y < .12) * wake
        light += stones[:,None] * c["bronze"] * .65
    gain = air*before*s.light
    rgb[w["soil"]] += light * float(gain*(.88+.12*fresh))

    # A hummock on the sill, then two separate sockets with real black
    # pupils. The upper lid shuts on the backbeat while the lower stays put.
    x, top = w["x"], w["top"]
    r = abs(x)
    slope = .24 + .51*breath + .23*bass
    turf = np.where(top, band(x,slope), band(x,slope+.24))
    # First a slit, then a jaw with the middle bitten out of the upper line.
    if block%2:
        turf *= 1. - band(x,.08+.24*(1.-breath))*top
    lid = turf[:,None] * (c["moss"] if not s.drops else c["loam"]) * (.52+.41*bass)
    opening = .18 + .145*bass + .05*fresh
    stare = .48 if block%4 < 2 else .36+.28*bass
    blink = max(0., 1.-abs(a-.14)*5.) * (1.-fresh)
    socket = band(r-stare,opening) * (1.-blink*top)
    aim = w["gaze"] if block%2==0 else -w["gaze"]
    pupil = r-stare-np.sign(x)*aim
    if s.scene%3 == 1:
        # Each eye winks separately. The other keeps looking.
        socket *= 1.-.94*((x>0) == bool(w["side"]))*top*max(0.,1.-2.8*p)
    iris = socket * (1.-band(pupil,.052+.04*e.thump))
    eye = iris[:,None]*c["bronze"] * (.74+.21*bass)
    edge = band(abs(pupil)-.116,.043)*iris
    eye += edge[:,None]*c["coin"]*.61
    lid *= (1.-wake)
    lid += eye * wake
    if second:
        teeth = (band(x,.037) + band(r-.145,.031)*(~top)) * wake
        lid += teeth[:,None]*c["coin"]*.94
    # A moving glint in both eyes. Before they open it is the edge of
    # the spade, cutting one side of the moss on every lead attack.
    bright = max(0.,1.-p*1.42)
    glint = band(pupil-.114,.055) * top * socket
    blade = band(x - (1 if w["side"] else -1)*(.19+.128*w["notch"]),.102)
    glint = glint*wake + blade*(1.-wake)
    lid += (band(r-.08-k*1.4,.19) * thrust * drive * (1.-wake*socket))[:,None]*c["bud"]*.63
    rgb[w["lids"]] += lid * float(gain)
    rgb[w["lids"]] += (glint*(.22+.91*bright+.25*h.level))[:,None]*c["flint"]*float(air*s.hero_light)

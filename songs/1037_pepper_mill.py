"""A pepper mill with two fluted ivory collars. The kick jerks the foot round, the
snare wrenches the lid back and the low squelch catches a big red peppercorn between
the screws. With the drums out, black chips fall slowly down exposed ivory shafts.
The sneeze blows the cracked pepper across the front. Next time it splits at the
centre and flies both ways, knocking the lid and foot out of alignment."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Pepper", "artist": "OPIUO", "bpm": 109.0, "seconds": 270}
SWATCHES = {"ivory": "#ffe5b2", "oak": "#ca5819", "pepper": "#ff2606", "dust": "#fff8da"}
KNOBS = {"grind": Knob(1, .45, 1.7), "grain": Knob(1, .5, 1.5)}
PADS = {"sneeze": Pad("fire", "dust"), "jam": Pad("hold", "pepper")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    m = np.maximum(abs(x), abs(z))
    u, v = x/m, z/m
    rim = np.where(v >= abs(u), u, np.where(u >= abs(v), 2-v, np.where(-v >= abs(u), 4-u, 6+v)))
    collars = []
    for side in (1, -1):
        i = np.flatnonzero(~cube.posts & (side*y > 0))
        collars.append((i, rim[i], z[i], cube.diagonals[i], (side*y[i] > .94)))
    j = np.flatnonzero(cube.posts)
    grit = cube.rng.uniform(size=64).astype(np.float32)
    return dict(score=Score(), hero=Hero("bass", 54, 240), collars=collars,
                shafts=(j, x[j], y[j], z[j], rim[j]), grit=grit,
                clock=0., lid=0., foot=0., turn=0., fall=0., bite=9., pitch=.3,
                kick=9., clap=9., puff=99., side=1, start=0, twist=0.)


def paint(rgb, i, colour, power):
    k = np.flatnonzero(power > .01)
    rgb[i[k]] += colour * power[k, None]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("bass", 54, 240), bite=9., kick=9., clap=9., puff=99.,
                 lid=0., foot=0., start=0, twist=0.)
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        w.update(start=e.beats, lid=0., foot=0., turn=0., twist=0.)
    n = e.beats-w["start"]
    flip = (-1 if n//8 % 2 else 1) * (-1 if f.reverse else 1)
    phrase = f.track.phrase if f.track else None
    resting = phrase and phrase.name in ("Intro", "Outro", "Verse 2", "Verse 3", "Bridge")
    double = s.drops >= 2 or bool(phrase and s.drop and sum(
        p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
        for j,p in enumerate(f.track.phrases) if p.time <= phrase.time) >= 2)
    if s.drop:
        w["double"] = double
    double = w.get("double", False)
    cut = (s.scene + double) % 3
    if s.drop or f.pad["sneeze"].pressed:
        w["puff"] = 0.
    else:
        w["puff"] += b
    burst = min(1., max(0., (10-w["puff"])/2))
    go = max(s.drive*(.48 if resting else 1.), burst)
    w["clock"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["clap"] = 0. if e.snap else w["clap"]+b
    w["bite"] += b
    if h.note or s.drop or f.pad["jam"].pressed:
        w.update(bite=0., pitch=h.pitch, side=-w["side"])
        w["twist"] += flip*(.13+.27*h.pitch)
    if e.kick:
        w["twist"] += flip*.37
    if e.snap:
        w["twist"] += flip*.24
    jam = f.pad["jam"].held
    speed = 0. if jam or f.freeze else f.knob["grind"]
    w["turn"] += (w["twist"]-w["turn"])*(1-np.exp(-b*speed*9))
    w["fall"] += b*speed*(.24+go*(.45+.88*e.rumble))
    w["lid"] += b*speed*flip*(.055+.13*go+.84*e.crack)
    w["foot"] += b*speed*flip*(.035+.2*go+.96*e.thump)
    grip = max(float(jam), np.exp(-w["bite"]/.46), .63*h.level)
    grain = f.knob["grain"]
    slow = .12*np.sin(w["clock"]*.49)
    # The flutes lean across the four rods. A hard backbeat lifts the top
    # collar clear of the screw. A kick drives the lower teeth into it.
    for top, (i, r, z, lace, outer) in enumerate(w["collars"]):
        age = w["kick"] if top else w["clap"]
        hit = max(0., 1-age*1.65)
        shift = (w["foot"] if top else -w["lid"]) + (1 if top else -1)*w["turn"]
        teeth = (2., 1.5, 1.)[cut] if n//16 % 2 else (1., 1.5, 2.)[cut]
        u = (r+shift)*teeth+.14*outer
        d = abs(u-np.rint(u))
        depth = np.where(z>.65, 1., np.where(z<-.32,.04+.26*burst,.61))
        width = .085+.051*go+.037*hit+.036*burst
        on = (d<width) & ((z>0) | (burst>.1)) & (~lace | (hit>.3))
        power = depth*(.45+.24*go+.37*hit+.24*burst)
        paint(rgb,i,c["oak"], on*power)
        paint(rgb,i,c["ivory"], (d<width*.48)*on*power*(.56+.32*hit))
        if age < .69:
            edge = abs(abs(r-2*np.rint(r/2)) - (1.02-1.55*age if top else age*1.6))
            paint(rgb,i,c["pepper"] if top else c["dust"], (edge<.165)*depth*(1-age)*(.28+.58*go))
        if burst:
            # A ragged packet moves through the rails, wider each time it spits.
            t = w["puff"] % 2
            travel = abs(r) if double else 1+r*(1 if int(w["puff"]/2)%2 == 0 else -1)
            behind = t*1.85-travel+.32
            chips = w["grit"][np.floor((behind+.18*outer)*11/grain).astype(int)%64]
            spray = (behind>0)&(behind<1.19)&(chips>.23)&(z>-.25)
            paint(rgb,i,c["dust"], spray*burst*(1-.56*behind))
            paint(rgb,i,c["pepper"], lace*(z>0)*burst*(.56+.4*hit))

    i,x,y,z,r = w["shafts"]
    front = z>0
    depth = np.where(front, 1., .38*go*((abs(x)>.94) & (z<-.94)))
    # Opposing threads, then two interleaved half threads. The dark gaps
    # are chunks of pepper, falling at two different speeds.
    slope = 1 if n//16 % 2 else np.sign(x)
    screw = y*(1.45+.4*cut) + slope*(.91*r+w["turn"]+slow)
    d = abs(screw-np.rint(screw))
    grit = (y + w["fall"]*(1+.16*(abs(x)>.94)))*6/grain
    fleck = w["grit"][np.floor(grit).astype(int)%64]
    bare = ((s.calm>3) or bool(resting)) & front & (abs(x)>.94)
    ridges = (d<.13+.072*e.rumble+.072*burst) | bare
    shaft = ridges*(fleck>.33)*depth*(.28+.17*go+.24*e.rumble+.21*burst)
    paint(rgb,i,c["ivory"],shaft)
    paint(rgb,i,c["oak"],(d<.08)*depth*(.46+.46*go))
    if burst:
        # The sneeze strips the shafts and leaves the black flakes outlined.
        paint(rgb,i,c["dust"],front*(fleck<.23)*burst*(.62+.32*e.thump))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # A split red peppercorn. Its halves shoot apart then clamp on the next growl.
    height = -.39+.87*w["pitch"]+slow
    split = min(.41, .65*w["bite"]**2) if not jam else .04
    gap = abs(abs(y-height*np.sign(x)*w["side"])-split)
    ball = front & ((x*w["side"]>0) | (go>.46) | jam)
    size = .108+.096*grip+.054*burst
    mark = ball & (gap<size+.05)
    rgb[i[mark]] *= .09
    paint(rgb,i,c["pepper"],ball*(gap<size)*(.53+.7*grip)*s.hero_light)
    paint(rgb,i,c["dust"],ball*(gap<.056)*grip*s.hero_light)
    rgb *= min(1., .12+3.6*f.energy)

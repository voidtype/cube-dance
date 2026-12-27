"""A candle trapped under a glass. The singer stretches the wick up the nearest post
as the lip comes down. The flame starves from butter to orange to violet. On the drop
the fire goes out and the glass strikes the floor. Kicks pinch its white rim shut,
the bass rolls fog up the sides and a breath leaves a curl of silver in the smoke.
The next time the vacuum lifts a second rim all the way to the ceiling."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Suffocation", "artist": "White Ring", "bpm": 120.0, "seconds": 223}
SWATCHES = {"wax": "#ffad23", "fire": "#ff4805", "fume": "#7920fc", "glass": "#d2e1ff",
            "bruise": "#4716a0", "ash": "#ac8dff"}
KNOBS = {"draught": Knob(1, .25, 2.2), "rim": Knob(1, .4, 1.45)}
PADS = {"snuff": Pad("fire", "glass"), "relight": Pad("hold", "wax")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = np.abs(x) > np.abs(z)
    post = np.flatnonzero(cube.posts)
    ledges = [np.flatnonzero(~cube.posts & (y*sign>0)) for sign in (-1,1)]
    outer = np.maximum(abs(x),abs(z))>.91
    u = abs(np.where(side,z,x))
    depth = np.clip(.64+.48*z,.25,1)
    rails = [(i,u[i],depth[i],~cube.diagonals[i],outer[i],z[i],cube.corners[i]) for i in ledges]
    walls = (post,cube.xyz01[post,1],x[post],z[post],depth[post],(np.abs(x[post])+np.abs(z[post])>1.86))
    return dict(rails=rails, walls=walls, score=Score(), hero=Hero("voice", 415, 710), flow=0., strike=99., kick=9., crack=9.,
                breath=9., pitch=.45, side=1, smoke=0., start=0, count=0, bass=0.)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",415,710), strike=99., kick=9., crack=9., breath=9.,
                 smoke=0., start=0, count=0, flow=0., bass=0., side=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["snuff"].pressed:
        v.update(strike=0., start=e.beats, smoke=1.)
        if s.drop:
            v["count"] = s.drops
            if f.track and getattr(f.track,"phrases",None):
                v["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
    else:
        v["strike"] += dt
    age = v["strike"]
    n = e.beats-v["start"]
    flip, split, scene = n//8%2, n//16%2, n//32%3
    double = v["count"]>=2
    impact = min(1.,max(0.,(12-age)/3))
    go = max(impact,s.drive)
    sealed = age<16 or (s.drops and s.calm<5 and s.togo>24 and s.storm>.52)
    if f.pad["relight"].held:
        v["smoke"] = 0.
    else:
        v["smoke"] += (float(bool(sealed))-v["smoke"])*(1-np.exp(-dt/1.5))
    smoke = v["smoke"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["crack"] = 0. if e.snap else v["crack"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.22))
    v["flow"] += dt*f.knob["draught"]*(.08+.23*go+.27*v["bass"])
    v["breath"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["breath"]>.28):
        v.update(breath=0., pitch=h.pitch, side=-v["side"])
    voice = max(h.level,.98*np.exp(-v["breath"]/.42))
    pressure = np.exp(-v["kick"]/.38)
    fall = min(1.,max(0.,1-s.togo/17))
    rim = .94*(1-fall)**1.8*(1-smoke)
    shrink = min(1.,max(0.,s.togo/8))
    level = s.light*(.25+.75*shrink)*(.63+.37*go+.24*impact)
    # The lip meets the base. The recoil cuts a wedge of black out of
    # each side. On the backbeat the wedge starts at the opposite end.
    for j,(i,a,depth,outline,outer,z,corner) in enumerate(v["rails"]):
        distance = (1-rim) if j else rim
        seat = max(0.,1-6*distance)
        if j and double and age>1.45:
            seat = max(seat, smoke*min(1.,age/1.6))
        if j and scene==2 and age>2:
            seat = max(seat,smoke*.62)
        cut = a if flip==j else 1-a
        width = (.60-.36*pressure+.17*impact)*f.knob["rim"]
        clear = (cut<width) & outline & (outer | (impact>.6))
        clear &= (z>-.38) | ((impact>.5) & ~corner)
        edge = clear*seat*(.46+.26*go+.28*pressure+.17*impact)
        # Cold condensation breaks loose from the roof in two pieces.
        q = abs(a-min(1.,v["crack"]*1.72))
        clap = (q<.20)*(z>0)*outline*max(0.,1-v["crack"])*go
        if j:
            light = edge + .58*clap
            haze = (a<.08+.34*v["bass"])*(z>.78)*(go*.52+.48*smoke)
        else:
            light = edge + (a<.12+.50*pressure)*(z>0)*go*.44*(1-smoke)
            haze = (a>.90-.28*v["bass"])*(.54+.46*go)*(z>.28)*(~corner | ~outline)
        silver = light*level*(.28+.72*depth)
        tint = c["fume"] if j or smoke>.45 else c["fire"]
        hue = haze*level*depth
        for k in range(3):
            rgb[i,k] = silver*c["glass"][k] + hue*tint[k]
    # The glass is visible in section as two narrow bright cuts per post.
    i,y,x,z,depth,lane = v["walls"]
    lift = min(1.,age/1.6) if double else 0.
    lip = abs(y-rim)
    bead = (lip<.064) | ((lip>.09)&(lip<.115))
    if double:
        bead |= (abs(y-lift)<.10)&(smoke>.5)
    t = v["flow"]
    wave = (1.4+.45*scene)*y - t + .18*x + .11*z + .14*np.sin(9*y+3*t+2*x)
    if split:
        wave += .52*(x<0)
    fog = np.abs(wave-np.rint(wave))
    veil = (fog<.055+.113*v["bass"]+.04*impact)*(.26+.43*smoke+.28*go)
    up = y if flip else 1-y
    peel = (abs(up-1.42*v["crack"])<.15)*max(0.,1-v["crack"])*go
    veil *= (z>0) | ((wave>np.rint(wave)) & (go>.45))
    mist = veil*(.43+.57*depth)*level
    gleam = (bead*.78+peel*.59*(z>0))*level*(.5+.5*depth)
    # The wick. When starved it grows taller but sheds all but one row.
    front = z>0
    wick = front & ((x>0)==(s.drops%2==0))
    height = .29+.25*fall+.19*voice+.08*np.sin(4*t)+.09*pressure
    mist[wick] *= .22+.78*smoke
    gleam[wick] *= .22+.78*smoke
    body = wick & (y<height) & ((fall<.64)|lane)
    hot = min(1.,fall*2)
    dying = max(0.,fall*2-1)
    fire = (1-hot)*c["wax"] + (hot-dying)*c["fire"] + dying*c["fume"]
    bright = s.hero_light*(.42+.58*shrink)
    candle = body*(1-smoke)*bright*(.97-.63*y)
    # Each vocal attack blows a new curl into the opposite wall.
    curl = .23+.48*v["pitch"]+.24*min(1.,v["breath"])+.055*np.sin(5*t)
    gap = abs(y-curl)
    twist = (gap<.115+.08*voice) & front & ((x*v["side"]>0)| (impact>.5))
    thread = (fog<.052) & lane & front
    ghost = (twist*(.45+.49*voice)+thread*.76)*smoke
    tip = (abs(y-height)<.066)*wick*(1-smoke)*(.46+.45*voice)
    silver = (ghost+tip)*bright
    for k in range(3):
        rgb[i,k] = (silver*c["ash"][k] + candle*fire[k] + mist*c["fume"][k] +
                    gleam*c["glass"][k])
    rgb *= min(1.,.16+3*f.energy)
